"""Fill a fresh database: shops, products, embeddings, two weeks of honest history, live model."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import numpy as np
import pandas as pd
import psycopg

from ironclad.api.security import hash_password
from ironclad.config import Settings
from ironclad.fraud.simulator import DAY, honest_events
from ironclad.mlops.registry import Registry
from ironclad.search.features import Product
from ironclad.search.runtime import SearchModels
from ironclad.search.service import vector_literal

SPACE = UUID("5f3c1c1e-6f7b-4c55-9a53-0f6a1c0b7e11")
DEMO_PASSWORD = "ironclad-demo"  # noqa: S105
HISTORY_DAYS = 6.5
SHOPPERS = 5000
SHOWCASE = ("skirt", "tables", "halloween costumes", "picture frames")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def seed(settings: Settings, history: bool = True) -> dict[str, int]:
    """Safe to run again: existing rows are left alone."""
    catalogue = pd.read_parquet(settings.demo_catalogue).fillna("")
    models = SearchModels(settings.models_dir)
    counts = {"products": len(catalogue), "events": 0}
    with psycopg.connect(settings.admin_database_url) as connection, connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(727276)")
        cursor.execute("SELECT count(*) FROM products")
        if (cursor.fetchone() or (0,))[0] > 0:
            return {"products": 0, "events": 0}
        password = hash_password(DEMO_PASSWORD)
        shops = {name: uuid5(SPACE, name) for name in sorted(catalogue.shop.unique())}
        for name, shop in shops.items():
            cursor.execute("INSERT INTO shops (id, slug, name) VALUES (%s, %s, %s)", (shop, slug(name), name))
            cursor.execute(
                "INSERT INTO members (shop_id, email, password_hash) VALUES (%s, %s, %s)",
                (shop, f"{slug(name)}@demo.shop", password),
            )
        columns = "id, shop_id, title, brand, color, bullets, price_cents, embedding"
        with cursor.copy(f"COPY products ({columns}) FROM STDIN") as copy:
            parts = []
            for start in range(0, len(catalogue), 2048):
                rows: list[Any] = list(catalogue.iloc[start : start + 2048].itertuples(index=False))
                vectors = models.encode_products([Product(r.title, r.brand, r.color, r.bullets) for r in rows])
                parts.append(vectors)
                for r, v in zip(rows, vectors, strict=True):
                    copy.write_row(
                        (r.id, shops[r.shop], r.title[:2000], r.brand, r.color, r.bullets, r.price_cents,
                         vector_literal(v))
                    )  # fmt: skip
        cursor.execute(
            "INSERT INTO experiments (key, name, weights) VALUES (%s, %s, %s)",
            (
                "trusted-ranking",
                "Does ranking by trusted reviews and demand sell more than relevance alone?",
                json.dumps({"relevance": 0.5, "trusted": 0.5}),
            ),
        )
        if history:
            counts["events"] = _history(cursor, catalogue.id.tolist(), _showcase(models, np.vstack(parts)))
        cursor.execute("ANALYZE")
    registry = Registry(settings.admin_database_url, settings.models_dir)
    if registry.live("ranker") is None:
        metrics = json.loads(Path("reports/search_benchmark.json").read_text()) if _has_report() else {}
        ndcg = metrics.get("ranking_judged_products", {}).get("Ironclad reranker", {}).get("ndcg")
        version = registry.register("ranker", settings.models_dir / "ranker.onnx", {"test_ndcg": ndcg})
        registry.promote("ranker", version, "First release")
    return counts


def _has_report() -> bool:
    return Path("reports/search_benchmark.json").exists()


def _showcase(models: SearchModels, vectors: np.ndarray) -> np.ndarray:
    """Products near the searches used in the live demo, which should not look abandoned."""
    near = [np.argsort(-(vectors @ models.encode_query(q)))[:60] for q in SHOWCASE]
    return np.unique(np.concatenate(near))


def _history(cursor: psycopg.Cursor, products: list[str], showcase: np.ndarray) -> int:
    rng = np.random.default_rng(2026)
    popularity = rng.pareto(1.1, len(products)) + 0.05
    popularity = np.minimum(popularity, np.quantile(popularity, 0.999))
    popularity[showcase] += rng.gamma(2.0, 6.0, len(showcase))
    quality = rng.normal(3.95, 0.45, len(products)).clip(1.8, 4.9)
    rows = honest_events(rng, SHOPPERS, quality, popularity / popularity.sum(), HISTORY_DAYS * DAY)
    now = time.time()
    start = now - HISTORY_DAYS * DAY
    rows = sorted((r for r in rows if start + r[0] < now - 60), key=lambda r: r[0])
    seen: dict[int, float] = {}
    for ts, _, account, *_rest, age, _label in rows:
        seen.setdefault(account, start + ts - age * DAY)
    with cursor.copy("COPY accounts (id, first_seen) FROM STDIN") as copy:
        for account, first in seen.items():
            copy.write_row((f"s-{account}", datetime.fromtimestamp(first, UTC)))
    columns = "id, ts, type, account, product, rating, device, network, age_days"
    with cursor.copy(f"COPY events ({columns}) FROM STDIN") as copy:
        for n, (ts, kind, account, product, rating, device, network, age, _label) in enumerate(rows):
            copy.write_row(
                (uuid5(SPACE, f"history-{n}"), datetime.fromtimestamp(start, UTC) + timedelta(seconds=float(ts)), kind,
                 f"s-{account}", products[int(product)], None if np.isnan(rating) else int(rating), device, network,
                 float(age))
            )  # fmt: skip
    return len(rows)
