"""How much is a live session vector worth? Measured on real purchase sequences.

The served recommender blends the items a person just touched into one decaying vector. This runs
the same blend on Amazon Video Games sequences, with item vectors learned only from training
history, and then makes the vector progressively staler.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from ironclad.recs.session import blend


def sequences(path: Path) -> list[list[int]]:
    people: dict[int, list[int]] = defaultdict(list)
    for line in path.read_text().splitlines():
        person, item = map(int, line.split())
        people[person].append(item)
    return [s for s in people.values() if len(s) >= 5]


def item_vectors(history: list[list[int]], n_items: int, dim: int = 128, window: int = 5) -> np.ndarray:
    """Positive pointwise mutual information of nearby purchases, factorised."""
    rows, cols, values = [], [], []
    for items in history:
        for i, a in enumerate(items):
            for j in range(i + 1, min(i + 1 + window, len(items))):
                rows += [a, items[j]]
                cols += [items[j], a]
                values += [1 / (j - i)] * 2
    count = sparse.csr_matrix((values, (rows, cols)), shape=(n_items, n_items), dtype=np.float64)
    total = count.sum()
    mass = np.asarray(count.sum(0)).ravel() ** 0.75
    context = mass / mass.sum()
    own = np.asarray(count.sum(1)).ravel()
    coo = count.tocoo()
    pmi = np.log(np.maximum(coo.data * total / (own[coo.row] * context[coo.col] * total), 1e-12))
    kept = pmi > 0
    matrix = sparse.csr_matrix((pmi[kept], (coo.row[kept], coo.col[kept])), shape=count.shape)
    u, s, _ = svds(matrix, k=dim, random_state=0)
    vectors = u * np.sqrt(s)
    return (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def score(ranks: list[int], k: int = 10) -> dict[str, float]:
    r = np.asarray(ranks)
    return {"hit@10": float((r < k).mean()), "ndcg@10": float(np.where(r < k, 1 / np.log2(r + 2), 0).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/sequences/Video.txt"))
    parser.add_argument("--out", type=Path, default=Path("reports/recommendation_benchmark.json"))
    args = parser.parse_args()
    people = sequences(args.data)
    n_items = max(max(s) for s in people) + 1
    history = [s[:-1] for s in people]
    vectors = item_vectors(history, n_items)
    popularity = np.bincount([i for s in history for i in s], minlength=n_items).astype(float)

    methods: dict[str, list[int]] = defaultdict(list)
    for items, target in zip(history, (s[-1] for s in people), strict=True):
        states: list[np.ndarray | None] = [None]
        for item in items[-20:]:
            states.append(blend(states[-1], vectors[item], 1.0, 0.0))
        options = {"Popularity": popularity}
        for stale in (0, 1, 2, 5):
            state = states[-1 - stale] if stale < len(states) else None
            name = (
                "Live session vector" if stale == 0 else f"Session vector, {stale} purchase{'s' * (stale > 1)} behind"
            )
            options[name] = popularity if state is None else vectors @ state
        for name, scores in options.items():
            values = scores.copy()
            values[items] = -np.inf  # never recommend what they already have
            values[0] = -np.inf
            methods[name].append(int((values > values[target]).sum()))
    report = {
        "dataset": "Amazon Video Games, last purchase held out",
        "people": len(people),
        "items": n_items - 1,
        "ranking": "against the full catalogue, with no sampled negatives",
        "methods": {name: score(ranks) for name, ranks in methods.items()},
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
