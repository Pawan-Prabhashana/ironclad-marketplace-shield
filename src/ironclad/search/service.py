"""Hybrid search: keyword and vector candidates, one learned reranker, then trust."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from ironclad.db.core import Database
from ironclad.search.backends import KeywordBackend
from ironclad.search.features import FEATURES, Product
from ironclad.search.runtime import SearchModels

CANDIDATES = 100
RATING_WEIGHT = 0.5
DEMAND_WEIGHT = 0.2
# Reputation decides between similar matches. It fades to nothing for products that are clearly
# less relevant than the best one, so a popular stroller never beats a pair of shoes.
FULL_REPUTATION, NO_REPUTATION = 0.8, 1.5

FETCH = """
    SELECT p.id, p.shop_id, s.name AS shop, p.title, p.brand, p.color, p.bullets, p.price_cents, p.currency,
           p.embedding::text AS embedding, p.updated_at,
           coalesce(t.raw_rating, 4) AS raw_rating, coalesce(t.raw_reviews, 0) AS raw_reviews,
           coalesce(t.raw_demand, 0) AS raw_demand, coalesce(t.trusted_rating, 4) AS trusted_rating,
           coalesce(t.trusted_reviews, 0) AS trusted_reviews, coalesce(t.trusted_demand, 0) AS trusted_demand
    FROM products p JOIN shops s ON s.id = p.shop_id LEFT JOIN product_stats t ON t.product = p.id
    WHERE p.id = ANY(%s) AND p.active
"""


def vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in vector) + "]"


@dataclass
class Hit:
    row: dict[str, Any]
    relevance: float
    trusted_score: float
    raw_score: float
    features: np.ndarray
    sources: list[str]


class SearchService:
    def __init__(self, db: Database, keywords: KeywordBackend, models: SearchModels, cache: int = 20_000) -> None:
        self.db, self.keywords, self.models = db, keywords, models
        self._products: OrderedDict[tuple[str, Any], tuple[Product, np.ndarray]] = OrderedDict()
        self._cache = cache

    def _prepared(self, row: dict[str, Any]) -> tuple[Product, np.ndarray]:
        key = (row["id"], row["updated_at"])
        found = self._products.get(key)
        if found is None:
            vector = np.fromstring(row["embedding"][1:-1], sep=",", dtype=np.float32)
            found = (Product(row["title"], row["brand"], row["color"], row["bullets"]), vector)
            self._products[key] = found
            if len(self._products) > self._cache:
                self._products.popitem(last=False)
        else:
            self._products.move_to_end(key)
        return found

    async def nearest(self, vector: np.ndarray, limit: int, exclude: list[str] | None = None) -> list[str]:
        async with self.db.public() as connection:
            await connection.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(limit, 80)),))
            rows = await connection.execute(
                """SELECT id FROM products WHERE active AND id <> ALL(%s)
                   ORDER BY embedding <=> %s::halfvec LIMIT %s""",
                (exclude or [], vector_literal(vector), limit),
            )
            return [row["id"] for row in await rows.fetchall()]

    async def fetch(self, ids: list[str]) -> list[dict[str, Any]]:
        async with self.db.public() as connection:
            rows = await (await connection.execute(FETCH, (ids,))).fetchall()
        position = {product: i for i, product in enumerate(ids)}
        return sorted(rows, key=lambda row: position[row["id"]])

    async def search(self, query: str, limit: int = 20) -> tuple[list[Hit], dict[str, float]]:
        started = time.perf_counter()
        vector = self.models.encode_query(query)
        lexical, semantic = await asyncio.gather(
            self.keywords.search(query, CANDIDATES), self.nearest(vector, CANDIDATES)
        )
        retrieved = time.perf_counter()
        from_words, from_meaning = set(lexical), set(semantic)
        rows = await self.fetch(list(dict.fromkeys([*lexical, *semantic])))
        fetched = time.perf_counter()
        if not rows:
            return [], {"total_ms": 1000 * (fetched - started)}
        prepared = [self._prepared(row) for row in rows]
        dense = np.stack([v for _, v in prepared]) @ vector
        relevance, features = self.models.rank(query, [p for p, _ in prepared], dense)

        gap = relevance.max() - relevance
        close = np.clip((NO_REPUTATION - gap) / (NO_REPUTATION - FULL_REPUTATION), 0, 1)

        def reputation(kind: str) -> np.ndarray:
            rating = np.array([row[f"{kind}_rating"] for row in rows], dtype=np.float32)
            demand = np.array([row[f"{kind}_demand"] for row in rows], dtype=np.float32)
            return close * (RATING_WEIGHT * (rating - 4) + DEMAND_WEIGHT * np.log1p(demand))

        trusted, raw = relevance + reputation("trusted"), relevance + reputation("raw")
        hits = [
            Hit(
                row, float(relevance[i]), float(trusted[i]), float(raw[i]), features[i],
                [n for n, ids in (("keyword", from_words), ("meaning", from_meaning)) if row["id"] in ids],
            )
            for i, row in enumerate(rows)
        ]  # fmt: skip
        hits.sort(key=lambda h: -h.trusted_score)
        done = time.perf_counter()
        timing = {
            "retrieve_ms": 1000 * (retrieved - started),
            "fetch_ms": 1000 * (fetched - retrieved),
            "rank_ms": 1000 * (done - fetched),
            "total_ms": 1000 * (done - started),
        }
        return hits[:limit] if limit else hits, timing


def reasons(hit: Hit) -> list[str]:
    """Plain-language reasons, read straight from the features the model used."""
    f = dict(zip(FEATURES, hit.features.tolist(), strict=True))
    out = []
    if f["title_coverage"] >= 0.999:
        out.append("Every word is in the title")
    elif f["title_coverage"] > 0:
        out.append(f"{round(100 * f['title_coverage'])}% of the words are in the title")
    if f["brand_match"]:
        out.append("Brand match")
    if f["color_match"]:
        out.append("Colour match")
    if hit.sources == ["meaning"] and not f["title_coverage"]:
        out.append("Found by meaning, not by words")
    if hit.row["trusted_reviews"] >= 5 and hit.row["trusted_rating"] >= 4.2:
        out.append("Well rated by trusted buyers")
    return out[:3]
