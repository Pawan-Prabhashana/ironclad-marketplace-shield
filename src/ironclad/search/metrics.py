"""Ranking metrics, using the gains defined by the ESCI benchmark."""

from __future__ import annotations

import numpy as np

ESCI_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def ndcg(gains: np.ndarray, scores: np.ndarray, k: int | None = None) -> float | None:
    """NDCG for one query. Returns None when nothing relevant exists, so it can be skipped."""
    ideal = np.sort(gains)[::-1][:k]
    discount = 1 / np.log2(np.arange(2, len(ideal) + 2))
    best = float((ideal * discount).sum())
    if best <= 0:
        return None
    order = np.argsort(-scores, kind="stable")[:k]
    return float((gains[order] * discount).sum()) / best


def mean_ndcg(groups: list[np.ndarray], gains: np.ndarray, scores: np.ndarray, k: int | None = None) -> np.ndarray:
    """Per-query NDCG, for means and paired bootstrap intervals."""
    values = [ndcg(gains[g], scores[g], k) for g in groups]
    return np.array([np.nan if v is None else v for v in values])


def bootstrap_ci(values: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    clean = values[~np.isnan(values)]
    means = np.array([clean[rng.integers(0, len(clean), len(clean))].mean() for _ in range(draws)])
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
