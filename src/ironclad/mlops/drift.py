"""Have live searches moved away from the ones the ranker was released for?

The baseline comes from the serving pipeline, not from training data. Training rows are products
that people judged, while live rows are the best twenty results. Comparing those two would report
drift on the first day, forever.
"""

from __future__ import annotations

import numpy as np

WARN, ALERT = 0.10, 0.25  # the usual reading of the population stability index


def profile(names: list[str], x: np.ndarray, bins: int = 10) -> list[dict]:
    """The expected distribution of each feature: bin edges, and the share of rows in each bin.

    Edges sit halfway between neighbouring quantile values. Features that are mostly one value get
    fewer bins, each with its true share, where plain deciles would misstate them.
    """
    features = []  # a list, because jsonb does not keep the order of keys
    for i, name in enumerate(names):
        column = np.sort(x[:, i])
        cuts = np.unique(np.quantile(column, np.linspace(0, 1, bins + 1)))
        edges = (cuts[1:] + cuts[:-1]) / 2
        shares = np.bincount(np.searchsorted(edges, column), minlength=len(edges) + 1) / len(column)
        features.append({"name": name, "edges": edges.round(6).tolist(), "shares": shares.round(6).tolist()})
    return features


def psi(edges: np.ndarray, shares: np.ndarray, live: np.ndarray) -> float:
    """Population stability index of live values against the expected profile."""
    observed = np.bincount(np.searchsorted(edges, live), minlength=len(edges) + 1) / max(len(live), 1)
    expected, observed = np.maximum(shares, 1e-3), np.maximum(observed, 1e-3)
    return float(((observed - expected) * np.log(observed / expected)).sum())


def report(reference: list[dict], live: np.ndarray, searches: int, minimum: int = 200) -> dict:
    """PSI per feature. ``drifted`` needs enough searches and a feature past the alert line.

    Results of one search resemble each other, so the sample size that counts is searches, not rows.
    """
    scores = {
        seen["name"]: round(psi(np.asarray(seen["edges"]), np.asarray(seen["shares"]), live[:, i]), 4)
        for i, seen in enumerate(reference)
    }
    worst = max(scores.values(), default=0.0)
    return {
        "searches": searches,
        "worst_psi": worst,
        "drifted": searches >= minimum and worst > ALERT,
        "features": dict(sorted(scores.items(), key=lambda kv: -kv[1])),
    }


EMPTY = {"searches": 0, "worst_psi": 0.0, "drifted": False, "features": {}}


def judge(reference: list[dict] | None, stored: list[bytes]) -> dict:
    """The report for a list of logged feature matrices."""
    if not reference or not stored:
        return {**EMPTY, "searches": len(stored)}
    live = np.frombuffer(b"".join(stored), np.float32).reshape(-1, len(reference))
    return report(reference, live, len(stored))
