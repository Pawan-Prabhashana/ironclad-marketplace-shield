"""What a visitor wants right now, kept as one decaying vector in Redis."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from redis.asyncio import Redis

HALF_LIFE = 600.0
KEEP_SECONDS = 86_400
SEEN = 60
WEIGHT = {"view": 0.3, "click": 1.0, "purchase": 1.5, "review": 0.0}


def blend(vector: np.ndarray | None, item: np.ndarray, weight: float, elapsed: float) -> np.ndarray:
    """Fade old interest by time since the last action, then add the new item."""
    if vector is None:
        return weight * item
    return vector * 0.5 ** (max(elapsed, 0.0) / HALF_LIFE) * 0.75 + weight * item


class SessionStore:
    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    async def update(self, session: str, product: str, kind: str, item: np.ndarray, now: float | None = None) -> None:
        now = time.time() if now is None else now
        key = f"session:{session}"
        stored: list[Any] = await self.redis.hmget(key, "vector", "at")
        vector = np.frombuffer(stored[0], np.float32) if stored[0] else None
        elapsed = now - float(stored[1]) if stored[1] else 0.0
        fresh = blend(vector, item, WEIGHT[kind], elapsed).astype(np.float32)
        async with self.redis.pipeline() as pipe:
            pipe.hset(key, mapping={"vector": fresh.tobytes(), "at": now})
            pipe.expire(key, KEEP_SECONDS)
            pipe.lrem(f"{key}:seen", 0, product)
            pipe.lpush(f"{key}:seen", product)
            pipe.ltrim(f"{key}:seen", 0, SEEN - 1)
            pipe.expire(f"{key}:seen", KEEP_SECONDS)
            await pipe.execute()

    async def read(self, session: str) -> tuple[np.ndarray | None, list[str]]:
        raw: Any = await self.redis.hget(f"session:{session}", "vector")
        seen: list[Any] = await self.redis.lrange(f"session:{session}:seen", 0, -1)
        if not raw:
            return None, []
        vector = np.frombuffer(raw, np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-9), [s.decode() for s in seen]
