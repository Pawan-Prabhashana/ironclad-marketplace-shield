"""Features for the reranker, shared by training and serving.

Each row describes one (query, candidate) pair. The last block compares a candidate with the
others in the same result set, which is why features are built per query and not per pair.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ironclad.search.lexicon import Lexicon
from ironclad.search.text import product_text, terms, words

PAIR_FEATURES = [
    "bm25_all",
    "bm25_title",
    "dense",
    "title_coverage",
    "title_idf_coverage",
    "bullet_idf_coverage",
    "missing_idf",
    "title_precision",
    "first_match_position",
    "phrase_match",
    "brand_match",
    "brand_in_query",
    "color_match",
    "number_match",
    "number_mismatch",
    "query_terms",
    "title_terms",
    "head_term_match",
]
RELATIVE = ["bm25_all", "bm25_title", "dense", "title_idf_coverage"]
FEATURES = PAIR_FEATURES + [f"{name}_z" for name in RELATIVE] + [f"{name}_rank" for name in RELATIVE]
_RELATIVE_INDEX = [PAIR_FEATURES.index(name) for name in RELATIVE]


def _numbers(text: str) -> set[str]:
    return {w for w in words(text) if any(c.isdigit() for c in w)}


@dataclass(slots=True)
class Product:
    """A product with its tokens computed once, so repeat candidates are cheap."""

    title: str
    brand: str = ""
    color: str = ""
    bullets: str = ""
    title_terms: list[str] = field(init=False)
    brand_terms: list[str] = field(init=False)
    color_terms: set[str] = field(init=False)
    bullet_terms: set[str] = field(init=False)
    title_counts: Counter[str] = field(init=False)
    counts: Counter[str] = field(init=False)
    length: int = field(init=False)
    numbers: set[str] = field(init=False)
    bigrams: set[tuple[str, str]] = field(init=False)

    def __post_init__(self) -> None:
        self.title_terms = terms(self.title)
        self.brand_terms = terms(self.brand)
        self.color_terms = set(terms(self.color))
        self.bullet_terms = set(terms(self.bullets))
        self.title_counts = Counter(self.title_terms)
        body = terms(product_text(self.title, self.brand, self.color, self.bullets))
        self.counts, self.length = Counter(body), len(body)
        self.numbers = _numbers(self.title)
        self.bigrams = set(pairwise(self.title_terms))


def build(query: str, products: Sequence[Product], dense: np.ndarray, lexicon: Lexicon) -> np.ndarray:
    """Feature matrix with one row per candidate."""
    if not products:
        return np.zeros((0, len(FEATURES)), dtype=np.float32)
    query_terms = list(dict.fromkeys(terms(query)))
    query_set = set(query_terms)
    weights = {t: lexicon.weight(t) for t in query_terms}
    total = sum(weights.values()) or 1.0
    n_terms = max(len(query_terms), 1)
    numbers = _numbers(query)
    bigrams = set(pairwise(query_terms))
    rows = []
    for product, similarity in zip(products, dense, strict=True):
        matched = [t for t in query_terms if t in product.title_counts]
        first = min((product.title_terms.index(t) for t in matched), default=30)
        brand = set(product.brand_terms)
        rows.append(
            (
                lexicon.bm25(query_terms, product.counts, product.length),
                lexicon.bm25(query_terms, product.title_counts, len(product.title_terms), title=True),
                similarity,
                len(matched) / n_terms,
                sum(weights[t] for t in matched) / total,
                sum(w for t, w in weights.items() if t in product.bullet_terms) / total,
                sum(w for t, w in weights.items() if t not in product.counts),
                len(matched) / max(len(product.title_counts), 1),
                min(first, 30),
                len(bigrams & product.bigrams) / max(len(bigrams), 1),
                bool(brand) and brand <= query_set,
                len(brand & query_set) / max(len(product.brand_terms), 1),
                bool(product.color_terms & query_set),
                len(numbers & product.numbers) / max(len(numbers), 1),
                bool(numbers) and bool(product.numbers) and not numbers & product.numbers,
                len(query_terms),
                len(product.title_terms),
                bool(query_terms) and query_terms[-1] in product.title_counts,
            )
        )
    base = np.array(rows, dtype=np.float32)
    columns = [base[:, i] for i in _RELATIVE_INDEX]
    z = [(c - c.mean()) / (c.std() + 1e-6) for c in columns]
    rank = [np.argsort(np.argsort(-c, kind="stable"), kind="stable") / len(c) for c in columns]
    return np.column_stack([base, *z, *rank]).astype(np.float32)
