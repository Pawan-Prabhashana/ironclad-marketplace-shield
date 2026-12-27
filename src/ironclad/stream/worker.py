"""The stream worker: store events, update sessions, run the shield, refresh statistics."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from prometheus_client import Counter, Gauge, Histogram
from pydantic import ValidationError
from redis.asyncio import Redis

from ironclad.config import Settings
from ironclad.db.core import Connection, Database
from ironclad.fraud.shield import COLUMNS, Ring, Shield, product_stats
from ironclad.recs.session import SessionStore
from ironclad.stream.bus import Bus
from ironclad.stream.schema import Event

log = logging.getLogger(__name__)

STORED = Counter("ironclad_events_total", "Events stored", ["type"])
BAD = Counter("ironclad_events_rejected_total", "Events sent to the dead-letter topic")
FRESHNESS = Histogram(
    "ironclad_event_to_session_seconds", "From click to updated recommendations",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)  # fmt: skip
INSPECT = Histogram("ironclad_shield_seconds", "Time for one shield pass", buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10))
CONTAINED = Gauge("ironclad_accounts_contained", "Accounts currently without trust")
LAG = Gauge("ironclad_stream_lag", "Events waiting on the stream")

CHANNEL = "ironclad:live"
SHIELD_LOCK = 727275


class Worker:
    def __init__(self, settings: Settings, db: Database, redis: Redis, bus: Bus, shield: Shield) -> None:
        self.settings, self.db, self.redis, self.bus, self.shield = settings, db, redis, bus, shield
        self.sessions = SessionStore(redis)
        self.vectors: OrderedDict[str, np.ndarray] = OrderedDict()
        self.changed = asyncio.Event()

    # Ingest ---------------------------------------------------------------------------------

    async def _vectors(self, connection: Connection, products: set[str]) -> dict[str, np.ndarray]:
        missing = [p for p in products if p not in self.vectors]
        if missing:
            rows = await connection.execute(
                "SELECT id, embedding::text AS e FROM products WHERE id = ANY(%s) AND active", (missing,)
            )
            for row in await rows.fetchall():
                self.vectors[row["id"]] = np.fromstring(row["e"][1:-1], sep=",", dtype=np.float32)
            while len(self.vectors) > 50_000:
                self.vectors.popitem(last=False)
        return {p: self.vectors[p] for p in products if p in self.vectors}

    async def handle(self, batch: list[bytes]) -> None:
        events: list[Event] = []
        for raw in batch:
            try:
                events.append(Event.model_validate_json(raw))
            except ValidationError:
                BAD.inc()
                await self.bus.bury(raw)
        if not events:
            return
        async with self.db.public() as connection:
            vectors = await self._vectors(connection, {e.product for e in events})
            known = [e for e in events if e.product in vectors]
            BAD.inc(len(events) - len(known))
            async with connection.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO accounts (id, first_seen) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                    sorted({(e.account, e.ts - timedelta(days=e.age_days)) for e in known}),
                )
                await cursor.executemany(
                    """INSERT INTO events (id, ts, type, account, session, product, rating, device, network, age_days)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
                    [
                        (e.id, e.ts, e.type, e.account, e.session, e.product, e.rating, e.device, e.network, e.age_days)
                        for e in known
                    ],
                )
        now = time.time()
        for event in known:
            STORED.labels(event.type).inc()
            if event.session:
                item = vectors[event.product]
                await self.sessions.update(event.session, event.product, event.type, item, event.ts.timestamp())
                FRESHNESS.observe(max(now - event.ts.timestamp(), 0))
        self.changed.set()

    # Shield ---------------------------------------------------------------------------------

    async def _window(self, connection: Connection) -> pd.DataFrame:
        rows = await connection.execute(
            """SELECT id, extract(epoch FROM ts)::float8 AS ts, type, account, product, rating,
                      device, network, age_days
               FROM events WHERE ts > now() - make_interval(secs => %s) AND ts <= now() + interval '1 minute'
               ORDER BY ts DESC LIMIT 300000""",
            (self.settings.window_hours * 3600,),
        )
        return pd.DataFrame(await rows.fetchall(), columns=COLUMNS)

    async def _contain(self, connection: Connection, found: list[Ring]) -> list[dict[str, Any]]:
        """Open an incident for each new ring, or extend the one it already belongs to."""
        changes = []
        for ring in found:
            existing = await (
                await connection.execute(
                    """SELECT id, accounts, products FROM incidents
                       WHERE status = 'contained' AND accounts && %s AND products && %s ORDER BY opened_at LIMIT 1""",
                    (ring.accounts, ring.products),
                )
            ).fetchone()
            if existing:
                merged = sorted({*existing["accounts"], *ring.accounts})
                products = list(dict.fromkeys([*existing["products"], *ring.products]))
                await connection.execute(
                    """UPDATE incidents SET accounts = %s, products = %s, evidence = %s, updated_at = now()
                       WHERE id = %s AND (evidence <> %s::jsonb OR accounts <> %s)""",
                    (merged, products, proof := json.dumps({**ring.evidence, "accounts": len(merged)}),
                     existing["id"], proof, merged),
                )  # fmt: skip
                if len(merged) == len(existing["accounts"]):
                    continue
                changes.append({"kind": "incident_grew", "id": str(existing["id"]), "accounts": len(merged)})
                continue
            row = await (
                await connection.execute(
                    """INSERT INTO incidents (ring_key, first_event, accounts, products, evidence)
                       VALUES (%s, %s, %s, %s, %s) ON CONFLICT (ring_key) DO NOTHING RETURNING id""",
                    (ring.key, ring.first_event, ring.accounts, ring.products, json.dumps(ring.evidence)),
                )
            ).fetchone()
            if row:
                changes.append(
                    {"kind": "incident_opened", "id": str(row["id"]), "accounts": len(ring.accounts),
                     "products": ring.products}
                )  # fmt: skip
        return changes

    async def protect(self) -> list[dict[str, Any]]:
        """One full pass. Only one worker at a time does this, however many are running."""
        async with self.db.public() as connection:
            lock = await (
                await connection.execute("SELECT pg_try_advisory_xact_lock(%s) AS held", (SHIELD_LOCK,))
            ).fetchone()
            if not lock or not lock["held"]:
                return []
            events = await self._window(connection)
            if events.empty:
                return []
            cleared = await connection.execute(
                "SELECT DISTINCT unnest(accounts) AS a FROM incidents WHERE status = 'released'"
            )
            exempt = frozenset(row["a"] for row in await cleared.fetchall())
            verdict = await asyncio.to_thread(self.shield.inspect, events, exempt)
            INSPECT.observe(verdict.seconds)
            changes = await self._contain(connection, verdict.rings)
            contained = await connection.execute(
                "SELECT DISTINCT unnest(accounts) AS a FROM incidents WHERE status = 'contained'"
            )
            untrusted = {row["a"] for row in await contained.fetchall()} - exempt
            CONTAINED.set(len(untrusted))
            await connection.execute(
                """UPDATE accounts a SET risk = v.risk, trust = v.trust, updated_at = now()
                   FROM (SELECT unnest(%s::text[]) id, unnest(%s::real[]) risk, unnest(%s::real[]) trust) v
                   WHERE a.id = v.id AND (a.trust <> v.trust OR abs(a.risk - v.risk) > 0.01)""",
                (
                    list(verdict.risk),
                    list(verdict.risk.values()),
                    [0.0 if a in untrusted else 1.0 for a in verdict.risk],
                ),
            )
            stats = await asyncio.to_thread(product_stats, events, untrusted, time.time())
            names = list(stats.columns)
            await connection.execute(
                f"""INSERT INTO product_stats ({", ".join(names)}, updated_at)
                    SELECT v.*, now() FROM unnest(
                        %s::text[], %s::real[], %s::int[], %s::real[], %s::real[], %s::int[], %s::real[]) v
                    ON CONFLICT (product) DO UPDATE SET
                    {", ".join(f"{n} = EXCLUDED.{n}" for n in names[1:])}, updated_at = now()""",  # noqa: S608
                [stats[name].tolist() for name in names],
            )
        for change in changes:
            log.warning("shield: %s", change)
            await self.redis.publish(CHANNEL, json.dumps(change))
        await self.redis.publish(CHANNEL, json.dumps({"kind": "refreshed", "seconds": round(verdict.seconds, 3)}))
        return changes

    async def _guard(self, stop: asyncio.Event) -> None:
        self.changed.set()
        while not stop.is_set():
            await asyncio.sleep(self.settings.detect_every_seconds)
            LAG.set(await self.bus.lag("ironclad-worker"))
            if not self.changed.is_set():
                continue
            self.changed.clear()
            try:
                await self.protect()
            except Exception:
                self.changed.set()  # try again on the next tick
                log.exception("shield pass failed")

    async def run(self, stop: asyncio.Event) -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(self.bus.consume("ironclad-worker", self.handle, stop))
            group.create_task(self._guard(stop))
