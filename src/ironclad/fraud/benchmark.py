"""Compare fraud models on the public YelpChi and Amazon review graphs.

Every model sees the same splits. Thresholds and early stopping use the validation split, and the
test split is scored once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from ironclad.fraud.graph import (
    FraudGraph,
    RelationSAGE,
    load_graph,
    neighbour_features,
    standardise,
    to_torch,
)

Split = tuple[np.ndarray, np.ndarray, np.ndarray]


def split(graph: FraudGraph, seed: int) -> Split:
    """40% train, 20% validation, 40% test, stratified by label."""
    y = graph.labels[graph.labelled]
    train, rest = train_test_split(graph.labelled, train_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(rest, train_size=1 / 3, stratify=graph.labels[rest], random_state=seed)
    return train, val, test


def recall_at_k(labels: np.ndarray, scores: np.ndarray) -> float:
    """Recall when we may review exactly as many cases as there are frauds."""
    k = int(labels.sum())
    return float(labels[np.argsort(-scores)[:k]].sum() / k)


def evaluate(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "recall_at_k": recall_at_k(labels, scores),
    }


def logistic(graph: FraudGraph, parts: Split, seed: int) -> np.ndarray:
    train, _, test = parts
    x = standardise(graph.features, train)
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x[train], graph.labels[train])
    return np.asarray(model.predict_proba(x[test]))[:, 1]


def boosted(x: np.ndarray, graph: FraudGraph, parts: Split, seed: int) -> np.ndarray:
    train, val, test = parts
    model = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.05, num_leaves=63, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed, verbose=-1,
    )  # fmt: skip
    model.fit(
        x[train], graph.labels[train], eval_set=[(x[val], graph.labels[val])],
        eval_metric="average_precision", callbacks=[lgb.early_stopping(80, verbose=False)],
    )  # fmt: skip
    return np.asarray(model.predict_proba(x[test]))[:, 1]


def graph_network(graph: FraudGraph, parts: Split, seed: int, epochs: int) -> np.ndarray:
    torch.manual_seed(seed)
    train, val, test = parts
    x = torch.from_numpy(standardise(graph.features, train))
    y = torch.from_numpy(graph.labels)
    relations = [to_torch(r) for r in graph.relations]
    model = RelationSAGE(x.shape[1], len(relations))
    optimiser = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    rate = float(graph.labels[train].mean())
    weight = torch.tensor([1.0, min((1 - rate) / rate, 5.0)])
    best, best_scores, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        loss = F.cross_entropy(model(x, relations)[train], y[train], weight=weight)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        model.eval()
        with torch.no_grad():
            scores = model(x, relations).softmax(1)[:, 1].numpy()
        current = average_precision_score(graph.labels[val], scores[val])
        if current > best:
            best, best_scores, stale = current, scores[test].copy(), 0
        else:
            stale += 1
            if stale >= 40:
                break
    assert best_scores is not None
    return best_scores


def run(root: Path, out: Path, seeds: int, epochs: int) -> dict:
    results: dict = {}
    for name in ("amazon", "yelp"):
        graph = load_graph(name, root)
        rich = neighbour_features(graph)
        runs: dict[str, list[dict[str, float]]] = {}
        for seed in range(seeds):
            parts = split(graph, seed)
            truth = graph.labels[parts[2]]
            predictions = {
                "Logistic regression, own features": logistic(graph, parts, seed),
                "LightGBM, own features": boosted(graph.features, graph, parts, seed),
                "Relation GraphSAGE": graph_network(graph, parts, seed, epochs),
                "LightGBM + neighbourhood features": boosted(rich, graph, parts, seed),
            }
            for model, scores in predictions.items():
                runs.setdefault(model, []).append(evaluate(truth, scores))
                print(name, seed, model, runs[model][-1], flush=True)
        results[name] = {
            "nodes": len(graph.labelled),
            "fraud_rate": float(graph.labels[graph.labelled].mean()),
            "models": {
                model: {
                    metric: {
                        "mean": float(np.mean([r[metric] for r in rows])),
                        "std": float(np.std([r[metric] for r in rows])),
                    }
                    for metric in rows[0]
                }
                for model, rows in runs.items()
            },
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seeds": seeds, "split": "40/20/40", "datasets": results}, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/fraud"))
    parser.add_argument("--out", type=Path, default=Path("reports/fraud_benchmark.json"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    run(args.data, args.out, args.seeds, args.epochs)
