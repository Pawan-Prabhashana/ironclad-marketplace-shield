"""Fixtures. Integration tests use a throwaway database and skip when Postgres is not running."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
import psycopg
import pytest
from psycopg import sql
from redis.asyncio import Redis

from ironclad.api.app import create_app
from ironclad.config import Settings
from ironclad.db.core import Database, migrate
from ironclad.demo.seed import seed

ROOT = Path(__file__).parent.parent
ADMIN = os.environ.get("TEST_ADMIN_URL", "postgresql://ironclad:ironclad@localhost:5432/postgres")
REDIS = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/9")


def with_database(url: str, name: str, user: str | None = None) -> str:
    parts = urlsplit(url)
    host = f"{user}@{parts.hostname}:{parts.port}" if user else parts.netloc
    return urlunsplit(parts._replace(netloc=host, path=f"/{name}"))


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Settings]:
    try:
        connection = psycopg.connect(ADMIN, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running")
    name = f"ironclad_test_{uuid4().hex[:8]}"
    connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    # The registry writes model files, so tests get their own folder that links to the real ones.
    models = tmp_path_factory.mktemp("models")
    for file in (ROOT / "models").iterdir():
        if file.is_file():
            (models / file.name).symlink_to(file)
    config = Settings(
        _env_file=None,
        database_url=with_database(ADMIN, name, "ironclad_app:ironclad_app"),
        admin_database_url=with_database(ADMIN, name),
        redis_url=REDIS,
        models_dir=models,
        demo_catalogue=ROOT / "data/demo/catalogue.parquet",
        events_topic=f"events-{name}",
        payhere_merchant_id="1211149",
        payhere_secret="payhere-test-secret",
        stripe_secret="sk_test_unused",
        stripe_webhook_secret="whsec_test",
    )
    migrate(config.admin_database_url, config.app_password.get_secret_value())
    seed(config, history=False)
    yield config
    connection.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
    connection.close()


@pytest.fixture(scope="session")
async def db(settings: Settings) -> AsyncIterator[Database]:
    database = Database(settings.database_url)
    await database.open()
    yield database
    await database.close()


@pytest.fixture
async def redis(settings: Settings) -> AsyncIterator[Redis]:
    client = Redis.from_url(settings.redis_url)
    await client.flushdb()
    yield client
    await client.aclose()


@pytest.fixture
async def client(settings: Settings, redis: Redis) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as http,
    ):
        yield http
