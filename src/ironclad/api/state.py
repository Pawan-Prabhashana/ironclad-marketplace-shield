"""Everything a request handler needs, built once at startup."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field

import numpy as np
from redis.asyncio import Redis

from ironclad.api.security import RateLimiter
from ironclad.config import Settings
from ironclad.db.core import Database
from ironclad.demo.director import Director
from ironclad.mlops.registry import digest
from ironclad.payments.providers import Provider, available
from ironclad.search.backends import KeywordBackend, make_backend
from ironclad.search.runtime import SearchModels
from ironclad.search.service import SearchService
from ironclad.stream.bus import Bus, make_bus

log = logging.getLogger(__name__)
FEATURE_LOG = "ironclad:features"
FEATURE_LOG_SIZE = 400


@dataclass
class State:
    settings: Settings
    db: Database
    redis: Redis
    bus: Bus
    keywords: KeywordBackend
    search: SearchService
    limiter: RateLimiter
    providers: dict[str, Provider]
    director: Director
    ranker_version: int = 0
    tasks: list[asyncio.Task] = field(default_factory=list)

    @classmethod
    async def start(cls, settings: Settings) -> State:
        db = Database(settings.database_url)
        await db.open()
        redis = Redis.from_url(settings.redis_url)
        bus = make_bus(settings, redis)
        keywords = make_backend(settings, db)
        models = await asyncio.to_thread(SearchModels, settings.models_dir)
        state = cls(
            settings, db, redis, bus, keywords, SearchService(db, keywords, models),
            RateLimiter(redis), available(settings), Director(db, bus),
        )  # fmt: skip
        with contextlib.suppress(Exception):
            await state.refresh_model()
        state.tasks.append(asyncio.create_task(state._watch_models()))
        return state

    async def stop(self) -> None:
        for task in [*self.tasks, *self.director.tasks]:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.keywords.close()
        await self.bus.close()
        await self.redis.aclose()
        await self.db.close()

    async def refresh_model(self) -> bool:
        """Swap in the registry's live ranker if it changed and its file is intact."""
        async with self.db.public() as connection:
            row = await (
                await connection.execute(
                    "SELECT version, path, sha256 FROM model_versions WHERE name = 'ranker' AND stage = 'live'"
                )
            ).fetchone()
        if row is None or row["version"] == self.ranker_version:
            return False
        path = self.settings.models_dir / "registry" / row["path"]
        if await asyncio.to_thread(digest, path) != row["sha256"]:
            raise RuntimeError(f"{path} does not match its registered checksum")
        fresh = await asyncio.to_thread(SearchModels, self.settings.models_dir, path)
        self.search.models = fresh  # one reference assignment, so no request sees a half-loaded model
        self.ranker_version = row["version"]
        log.info("ranker v%s is live", self.ranker_version)
        return True

    async def _watch_models(self) -> None:
        while True:
            await asyncio.sleep(15)
            try:
                await self.refresh_model()
            except Exception:
                log.exception("kept the current ranker, because the new one could not be loaded")

    async def log_features(self, features: np.ndarray) -> None:
        """Keep a rolling sample of what the ranker sees, for drift checks."""
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.lpush(FEATURE_LOG, features.astype(np.float32).tobytes())
            pipe.ltrim(FEATURE_LOG, 0, FEATURE_LOG_SIZE - 1)
            await pipe.execute()
