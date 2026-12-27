"""Connections, tenant scoping and migrations."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import resources
from uuid import UUID

import psycopg
from psycopg import AsyncConnection, sql
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

Connection = AsyncConnection[DictRow]


def make_pool(url: str, size: int = 10) -> AsyncConnectionPool[Connection]:
    return AsyncConnectionPool(url, min_size=1, max_size=size, open=False, kwargs={"row_factory": dict_row})


class Database:
    def __init__(self, url: str, size: int = 10) -> None:
        self.pool = make_pool(url, size)

    async def open(self) -> None:
        await self.pool.open(wait=True, timeout=30)

    async def close(self) -> None:
        await self.pool.close()

    @asynccontextmanager
    async def public(self) -> AsyncIterator[Connection]:
        """A transaction with no shop chosen. Shop-owned rows are invisible."""
        async with self.pool.connection() as connection, connection.transaction():
            yield connection

    @asynccontextmanager
    async def shop(self, shop_id: UUID | str) -> AsyncIterator[Connection]:
        """A transaction that can only see and change one shop's rows."""
        async with self.pool.connection() as connection, connection.transaction():
            # The third argument makes the setting local, so it cannot leak through the pool.
            await connection.execute("SELECT set_config('app.shop_id', %s, true)", (str(shop_id),))
            yield connection


def migrate(admin_url: str, app_password: str) -> list[str]:
    """Apply pending migrations in order. Safe to run from several containers at once."""
    applied = []
    files = sorted(
        (f for f in resources.files("ironclad.db.migrations").iterdir() if f.name.endswith(".sql")),
        key=lambda f: f.name,
    )
    with psycopg.connect(admin_url) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(727274)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY, at timestamptz DEFAULT now())"
        )
        done = {row[0] for row in connection.execute("SELECT name FROM schema_migrations")}
        for file in files:
            if file.name in done:
                continue
            connection.execute(file.read_text().encode())
            connection.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (file.name,))
            applied.append(file.name)
        connection.execute(sql.SQL("ALTER ROLE ironclad_app PASSWORD {}").format(sql.Literal(app_password)))
    return applied
