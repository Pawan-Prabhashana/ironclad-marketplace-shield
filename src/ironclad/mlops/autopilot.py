"""The maintenance loop that runs without people.

check drift -> collect trusted clicks -> retrain -> compare with the live model -> promote or
reject -> record everything. Airflow runs it daily, and ``ironclad autopilot`` runs it by hand.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import redis
from psycopg.rows import dict_row

from ironclad.config import Settings
from ironclad.mlops.drift import judge, profile
from ironclad.mlops.registry import Registry, decide
from ironclad.search.features import FEATURES, Product, build
from ironclad.search.runtime import SearchModels, session

log = logging.getLogger(__name__)
FEATURE_LOG = "ironclad:features"
MIN_CLICK_QUERIES = 50
# Lower positions are clicked less because fewer people look at them, not because they are worse.
POSITION_BIAS = 0.7
MAX_POSITION_WEIGHT = 5.0


def check_drift(settings: Settings) -> dict[str, Any]:
    stored: list[Any] = redis.Redis.from_url(settings.redis_url).lrange(FEATURE_LOG, 0, -1)
    with psycopg.connect(settings.database_url) as connection:
        row = connection.execute("SELECT profile FROM drift_baselines ORDER BY id DESC LIMIT 1").fetchone()
        result = judge(row[0] if row else None, stored)
        connection.execute(
            "INSERT INTO drift_reports (searches, worst_psi, drifted, features) VALUES (%s, %s, %s, %s)",
            (result["searches"], result["worst_psi"], result["drifted"], json.dumps(result["features"])),
        )
    return result


async def record_baseline(settings: Settings, queries: list[str]) -> int:
    """Run expected searches through the real pipeline and remember what the ranker saw."""
    from ironclad.db.core import Database
    from ironclad.search.backends import make_backend
    from ironclad.search.service import SearchService

    db = Database(settings.database_url)
    await db.open()
    backend = make_backend(settings, db)
    try:
        service = SearchService(db, backend, SearchModels(settings.models_dir))
        seen = []
        for query in queries:
            hits, _ = await service.search(query, limit=20)
            seen += [h.features for h in hits]
        async with db.public() as connection:
            await connection.execute(
                "INSERT INTO drift_baselines (searches, profile) VALUES (%s, %s)",
                (len(queries), json.dumps(profile(FEATURES, np.stack(seen)))),
            )
    finally:
        await backend.close()
        await db.close()
    return len(queries)


def trusted_clicks(settings: Settings, models: SearchModels) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Training rows from real searches. Accounts the shield does not trust teach the model nothing."""
    with psycopg.connect(settings.database_url, row_factory=dict_row) as connection:
        searches = connection.execute(
            """SELECT s.query, s.products, array_agg(e.product || '|' || e.type) AS actions
               FROM searches s
               JOIN accounts a ON a.id = s.account AND a.trust > 0
               JOIN events e ON e.account = s.account AND e.product = ANY(s.products)
                    AND e.ts BETWEEN s.ts AND s.ts + interval '30 minutes' AND e.type IN ('click', 'purchase')
               WHERE s.ts > now() - interval '30 days'
               GROUP BY s.id ORDER BY s.id DESC LIMIT 20000"""
        ).fetchall()
        ids = list({p for s in searches for p in s["products"]})
        rows = connection.execute(
            "SELECT id, title, brand, color, bullets, embedding::text AS e FROM products WHERE id = ANY(%s)", (ids,)
        ).fetchall()
    items = {
        r["id"]: (
            Product(r["title"], r["brand"], r["color"], r["bullets"]),
            np.fromstring(r["e"][1:-1], sep=",", dtype=np.float32),
        )
        for r in rows
    }
    xs, ys, ws, groups = [], [], [], []
    for search in searches:
        shown = [p for p in search["products"] if p in items]
        actions = set(search["actions"])
        grade = np.array([3 if f"{p}|purchase" in actions else 2 if f"{p}|click" in actions else 0 for p in shown])
        if len(shown) < 2 or not grade.any():
            continue
        dense = np.stack([items[p][1] for p in shown]) @ models.encode_query(search["query"])
        xs.append(build(search["query"], [items[p][0] for p in shown], dense, models.lexicon))
        ys.append(grade)
        rank = np.arange(1, len(shown) + 1)
        ws.append(np.where(grade > 0, np.minimum(rank**POSITION_BIAS, MAX_POSITION_WEIGHT), 1.0))
        groups.append(len(shown))
    if not xs:
        return np.zeros((0, len(FEATURES)), np.float32), np.zeros(0, int), np.zeros(0), []
    return np.vstack(xs), np.concatenate(ys), np.concatenate(ws), groups


def retrain(settings: Settings, training: Path, seed: int) -> dict[str, Any]:
    """Train a challenger, compare it with the live ranker on the same held-out queries, and decide."""
    import lightgbm as lgb

    from ironclad.search.metrics import mean_ndcg
    from ironclad.search.ranker import PARAMS, export_ranker

    base = np.load(training / "rank_train.npz")
    held = np.load(training / "rank_eval.npz")
    registry = Registry(settings.database_url, settings.models_dir)
    live = registry.live("ranker")
    if live is None:
        raise RuntimeError("no live ranker is registered. Run `ironclad seed` first.")
    x, y, w, groups = trusted_clicks(settings, SearchModels(settings.models_dir))
    if len(groups) < MIN_CLICK_QUERIES:
        log.info("only %s searches with trusted clicks, training on ESCI alone", len(groups))
        x, y, w, groups = x[:0], y[:0], w[:0], []
    data = lgb.Dataset(
        np.vstack([base["x"], x]), np.concatenate([base["y"], y]),
        weight=np.concatenate([np.ones(len(base["y"])), w]),
        group=np.concatenate([base["groups"], np.array(groups, dtype=int)]),
    )  # fmt: skip
    booster = lgb.train({**PARAMS, "seed": seed, "bagging_seed": seed}, data, int(base["rounds"]))

    ends = np.cumsum(held["groups"])
    queries = [np.arange(e - n, e) for e, n in zip(ends, held["groups"], strict=True)]
    champion = session(live[1], threads=2).run(None, {"features": held["x"]})[0].ravel()
    before = mean_ndcg(queries, held["gains"], champion)
    after = mean_ndcg(queries, held["gains"], np.asarray(booster.predict(held["x"])))
    decision = decide(before, after)
    metrics = {
        "champion_version": live[0],
        "champion_ndcg": round(float(np.nanmean(before)), 5),
        "challenger_ndcg": round(float(np.nanmean(after)), 5),
        "click_searches": len(groups),
        "evaluation_queries": len(queries),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ranker.onnx"
        export_ranker(booster, path, held["x"][:2000])
        version = registry.register("ranker", path, metrics)
        track(metrics, decision.reason, version, path)
    if decision.promote:
        registry.promote("ranker", version, decision.reason)
    else:
        registry.reject("ranker", version, decision.reason)
    return {"version": version, "promoted": decision.promote, "reason": decision.reason, **metrics}


def track(metrics: dict[str, Any], reason: str, version: int, path: Path) -> None:
    """Mirror the run to MLflow when MLFLOW_TRACKING_URI is set."""
    import os

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow

        mlflow.set_experiment("ironclad-ranker")
        with mlflow.start_run(run_name=f"ranker-v{version}"):
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, int | float)})
            mlflow.set_tag("decision", reason)
            mlflow.log_artifact(str(path))
    except Exception:
        log.exception("MLflow is unavailable. The registry in Postgres still has this run.")


def run(settings: Settings, training: Path, force: bool = False, seed: int = 7) -> dict[str, Any]:
    drift = check_drift(settings)
    if not (force or drift["drifted"]):
        return {"drift": drift["worst_psi"], "action": "No drift, so nothing changed"}
    outcome = retrain(settings, training, seed)
    return {"drift": drift["worst_psi"], "action": outcome["reason"], **outcome}
