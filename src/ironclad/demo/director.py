"""Runs the show: honest background traffic, and attacks on request.

Everything here publishes to the same stream as real traffic. The shield is never told which
events are fake.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from uuid import uuid4

import numpy as np

from ironclad.db.core import Database
from ironclad.fraud.simulator import STYLES, Attack, attack_events
from ironclad.stream.bus import Bus
from ironclad.stream.schema import Event


def to_message(row: tuple, products: list[str], prefix: str, base: float) -> tuple[str, bytes]:
    ts, kind, account, product, rating, device, network, age, _label = row
    event = Event(
        ts=datetime.fromtimestamp(base + ts, UTC),
        type=kind,
        account=f"{prefix}-{account}",
        product=products[int(product)],
        rating=None if rating is None or np.isnan(rating) else int(rating),
        device=f"{prefix}-{device}",
        network=f"{prefix}-{network}",
        age_days=float(age),
    )
    return event.account, event.model_dump_json().encode()


class Director:
    def __init__(self, db: Database, bus: Bus) -> None:
        self.db, self.bus = db, bus
        self.tasks: set[asyncio.Task[None]] = set()

    async def _popular(self, limit: int = 400) -> list[str]:
        async with self.db.public() as connection:
            rows = await connection.execute(
                "SELECT product FROM product_stats ORDER BY trusted_demand DESC LIMIT %s", (limit,)
            )
            found = [row["product"] for row in await rows.fetchall()]
            if not found:  # statistics are rebuilt a moment after a reset
                rows = await connection.execute(
                    "SELECT id FROM products WHERE active ORDER BY md5(id) LIMIT %s", (limit,)
                )
                found = [row["id"] for row in await rows.fetchall()]
            return found

    async def attack(self, target: str, style: str, size: int, seconds: float) -> dict[str, object]:
        if style not in STYLES:
            raise ValueError(f"style must be one of {', '.join(STYLES)}")
        products = [target, *(p for p in await self._popular() if p != target)]
        weights = 1 / np.arange(20, len(products) + 20)
        weights[0] = 0  # camouflage reviews go to other products
        weights = weights / weights.sum()
        run = uuid4().hex[:8]
        plan = Attack(style, 0, size, 0.0, seconds)
        rng = np.random.default_rng()
        rows = attack_events(rng, plan, weights, 0)
        rows = sorted((r for r in rows if r[0] <= seconds + 60), key=lambda r: r[0])
        base = time.time()
        task = asyncio.create_task(self._play(rows, products, f"x{run}", base))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {"run": run, "target": target, "style": style, "accounts": size, "events": len(rows), "started": base}

    async def _play(self, rows: list[tuple], products: list[str], prefix: str, base: float) -> None:
        """Publish each event when its time comes. Older cover activity is sent at once."""
        pending: list[tuple[str, bytes]] = []
        for row in rows:
            wait = base + row[0] - time.time()
            if wait > 0.05:
                if pending:
                    await self.bus.publish(pending)
                    pending = []
                await asyncio.sleep(wait)
            pending.append(to_message(row, products, prefix, base))
        if pending:
            await self.bus.publish(pending)

    async def traffic(self, stop: asyncio.Event, per_second: float = 2.0) -> None:
        """A steady trickle of honest shoppers."""
        rng = np.random.default_rng()
        products = await self._popular(2000)
        weights = 1 / np.arange(1, len(products) + 1) ** 0.8
        weights /= weights.sum()
        while not stop.is_set():
            await asyncio.sleep(float(rng.exponential(1 / per_second)))
            account = int(rng.integers(1_000_000))
            product = int(rng.choice(len(products), p=weights))
            who = (f"h-{account}", f"home-{account}", float(rng.gamma(1.6, 150)))
            rows = [(0.0, "click", account, product, np.nan, *who, 0)]
            if rng.random() < 0.15:
                rows.append((0.0, "purchase", account, product, np.nan, *who, 0))
                if rng.random() < 0.4:
                    stars = float(np.clip(np.round(rng.normal(4.0, 0.9)), 1, 5))
                    rows.append((0.0, "review", account, product, stars, *who, 0))
            await self.bus.publish([to_message(r, products, "live", time.time()) for r in rows])

    async def reset(self, admin_url: str) -> None:
        """Forget every staged attack. Needs the owner connection, because the app cannot delete."""
        import psycopg

        for task in list(self.tasks):
            task.cancel()
        async with await psycopg.AsyncConnection.connect(admin_url) as connection:
            await connection.execute("DELETE FROM events WHERE account ~ '^x[0-9a-f]{8}-'")
            await connection.execute("DELETE FROM accounts WHERE id ~ '^x[0-9a-f]{8}-'")
            await connection.execute(
                "DELETE FROM incidents WHERE EXISTS (SELECT FROM unnest(accounts) a WHERE a ~ '^x[0-9a-f]{8}-')"
            )
            await connection.execute("DELETE FROM product_stats")


def encode_sse(kind: str, payload: object) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode()
