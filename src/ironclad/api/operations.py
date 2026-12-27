"""What the marketplace team watches: incidents, experiments, models and drift."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from ironclad.api.deps import App, require_operator
from ironclad.api.state import FEATURE_LOG
from ironclad.api.store import card
from ironclad.experiments.stats import compare, sample_ratio_p
from ironclad.mlops.drift import judge

router = APIRouter(tags=["operations"], dependencies=[Depends(require_operator)])


@router.get("/board")
async def board(
    state: App,
    q: Annotated[str, Query(min_length=1, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=30)] = 10,
) -> dict[str, Any]:
    """The same search ranked twice: believing everyone, and believing only trusted accounts."""
    hits, _ = await state.search.search(q, limit=0)

    def entry(hit: Any) -> dict[str, Any]:
        row = hit.row
        return {
            **card(row), "raw_score": round(hit.raw_score, 3), "trusted_score": round(hit.trusted_score, 3),
            "raw_rating": round(row["raw_rating"], 2), "raw_reviews": row["raw_reviews"],
        }  # fmt: skip

    return {
        "query": q,
        "unprotected": [entry(h) for h in sorted(hits, key=lambda h: -h.raw_score)[:limit]],
        "protected": [entry(h) for h in hits[:limit]],
        "raw_position": {h.row["id"]: i + 1 for i, h in enumerate(sorted(hits, key=lambda h: -h.raw_score))},
        "trusted_position": {h.row["id"]: i + 1 for i, h in enumerate(hits)},
    }


@router.get("/incidents")
async def incidents(state: App, limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[dict[str, Any]]:
    async with state.db.public() as connection:
        rows = await connection.execute(
            """SELECT i.id, i.opened_at, i.updated_at, i.first_event, i.status, i.evidence, i.products,
                      cardinality(i.accounts) AS accounts,
                      extract(epoch FROM i.opened_at - i.first_event)::float8 AS seconds_to_contain,
                      (SELECT array_agg(p.title) FROM products p WHERE p.id = ANY(i.products)) AS titles
               FROM incidents i ORDER BY i.opened_at DESC LIMIT %s""",
            (limit,),
        )
        return await rows.fetchall()


@router.get("/incidents/{incident_id}")
async def incident(state: App, incident_id: UUID) -> dict[str, Any]:
    """The full case: every account and what it did, ready to draw as a graph."""
    async with state.db.public() as connection:
        found = await (await connection.execute("SELECT * FROM incidents WHERE id = %s", (incident_id,))).fetchone()
        if found is None:
            raise HTTPException(404, "This incident does not exist.")
        rows = await connection.execute(
            """SELECT e.account, e.type, e.product, e.rating, e.device, e.network, e.ts, a.risk
               FROM events e JOIN accounts a ON a.id = e.account
               WHERE e.account = ANY(%s) ORDER BY e.ts LIMIT 5000""",
            (found["accounts"],),
        )
        events = await rows.fetchall()
    return {**found, "events": events}


@router.get("/experiments")
async def experiments(state: App) -> list[dict[str, Any]]:
    """Live results, always valid however often they are read, with contained accounts removed."""
    async with state.db.public() as connection:
        found = await (await connection.execute("SELECT * FROM experiments ORDER BY created_at")).fetchall()
        out = []
        for experiment in found:
            rows = await (
                await connection.execute(
                    """SELECT x.variant, coalesce(a.trust, 1) AS trust, EXISTS (
                           SELECT FROM events e WHERE e.account = x.account AND e.type = 'purchase' AND e.ts >= x.ts
                       )::int AS bought
                       FROM exposures x LEFT JOIN accounts a ON a.id = x.account WHERE x.experiment = %s""",
                    (experiment["key"],),
                )
            ).fetchall()
            names = list(experiment["weights"])
            groups = {n: np.array([r["bought"] for r in rows if r["variant"] == n and r["trust"] > 0]) for n in names}
            effect = compare(groups[names[0]], groups[names[1]])
            ratio = sample_ratio_p([len(groups[n]) for n in names], [experiment["weights"][n] for n in names])
            out.append(
                {
                    "key": experiment["key"], "name": experiment["name"], "active": experiment["active"],
                    "variants": {
                        n: {"users": len(groups[n]), "rate": float(groups[n].mean()) if len(groups[n]) else 0}
                        for n in names
                    },
                    "removed_accounts": sum(r["trust"] <= 0 for r in rows),
                    "difference": effect.difference,
                    "interval": [effect.low, effect.high] if np.isfinite(effect.low) else None,
                    "split_is_healthy": ratio > 0.001,
                    "conclusive": effect.significant,
                }
            )  # fmt: skip
    return out


@router.get("/models")
async def models(state: App) -> dict[str, Any]:
    async with state.db.public() as connection:
        versions = await connection.execute(
            """SELECT name, version, stage, metrics, decision, created_at FROM model_versions
               ORDER BY name, version DESC LIMIT 50"""
        )
        drift = await connection.execute("SELECT * FROM drift_reports ORDER BY id DESC LIMIT 30")
        return {
            "serving": state.ranker_version,
            "versions": await versions.fetchall(),
            "drift": await drift.fetchall(),
        }


@router.get("/drift")
async def drift(state: App) -> dict[str, Any]:
    """Compare what the ranker sees right now with the searches it was released for."""
    stored: list[Any] = await state.redis.lrange(FEATURE_LOG, 0, -1)
    async with state.db.public() as connection:
        row = await (
            await connection.execute("SELECT profile FROM drift_baselines ORDER BY id DESC LIMIT 1")
        ).fetchone()
    return judge(row["profile"] if row else None, stored)
