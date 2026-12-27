"""Train the LambdaMART reranker, export both models to ONNX and score the held-out test queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from ironclad.search.bm25 import BM25
from ironclad.search.encoder import TwoTower
from ironclad.search.export import export_encoder
from ironclad.search.features import FEATURES, Product, build
from ironclad.search.lexicon import Lexicon
from ironclad.search.metrics import ESCI_GAINS, bootstrap_ci, mean_ndcg
from ironclad.search.ranker import PARAMS, export_ranker
from ironclad.search.text import MAX_WORDS_QUERY, encode, product_text, terms
from ironclad.search.train_encoder import bags, catalogue_ids, load, ranker_fold


def embed(model: TwoTower, rows: list, side: str) -> np.ndarray:
    encode_bags = model.query_flat if side == "query" else model.doc_flat
    with torch.no_grad():
        parts = [encode_bags(bags(rows[i : i + 4096])).numpy() for i in range(0, len(rows), 4096)]
    return np.vstack(parts).astype(np.float32)


def groups_of(frame: pd.DataFrame) -> list[np.ndarray]:
    return [np.asarray(v) for v in frame.groupby("query_id", sort=False).indices.values()]


def recall(ranked: np.ndarray, relevant: set[int], k: int) -> float:
    return len(relevant.intersection(ranked[:k].tolist())) / len(relevant)


def fuse(rankings: list[np.ndarray], n_docs: int, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion."""
    scores = np.zeros(n_docs, dtype=np.float32)
    for ranking in rankings:
        scores[ranking] += 1 / (k + 1 + np.arange(len(ranking)))
    return np.argsort(-scores, kind="stable")[: max(len(r) for r in rankings)]


def retrieval(test: pd.DataFrame, full: BM25, docs: np.ndarray, vectors: dict, n: int, seed: int) -> dict:
    """Search the whole catalogue and count how many exact matches come back."""
    exact = test[test.esci_label == "E"].groupby("query_id").doc.apply(set)
    sample = exact.sample(min(n, len(exact)), random_state=seed)
    text = test.drop_duplicates("query_id").set_index("query_id")["query"]
    rows: dict[str, dict[int, list[float]]] = {m: {10: [], 100: []} for m in ("BM25", "Dense", "Hybrid")}
    for qid, relevant in zip(sample.index.tolist(), sample.tolist(), strict=True):
        lexical = full.scores(text[qid])
        top_lexical = np.argpartition(-lexical, 200)[:200]
        top_lexical = top_lexical[np.argsort(-lexical[top_lexical], kind="stable")]
        top_lexical = top_lexical[lexical[top_lexical] > 0]
        semantic = docs @ vectors[qid]
        top_dense = np.argpartition(-semantic, 200)[:200]
        top_dense = top_dense[np.argsort(-semantic[top_dense], kind="stable")]
        found = {"BM25": top_lexical, "Dense": top_dense}
        found["Hybrid"] = fuse([top_lexical, top_dense], len(docs))
        for method, ranking in found.items():
            for k in (10, 100):
                rows[method][k].append(recall(ranking, relevant, k))
    return {
        "queries": len(sample),
        "catalogue": len(docs),
        **{m: {f"recall@{k}": float(np.mean(v)) for k, v in ks.items()} for m, ks in rows.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/interim"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--training", type=Path, default=Path("data/training"))
    parser.add_argument("--report", type=Path, default=Path("reports/search_benchmark.json"))
    args = parser.parse_args()

    products, examples = load(args.data)
    model = TwoTower()
    model.load_state_dict(torch.load(args.artifacts / "encoder.pt"))
    model.eval()
    doc_vectors = embed(model, catalogue_ids(products), "doc")
    np.save(args.artifacts / "doc_vectors.npy", doc_vectors)

    in_ranker = (examples.split == "train") & ranker_fold(examples.query_id)
    frame = examples[in_ranker | (examples.split == "test")].reset_index(drop=True)
    texts = frame.drop_duplicates("query_id").set_index("query_id")["query"]
    query_matrix = embed(model, [encode(t, MAX_WORDS_QUERY) for t in texts], "query")
    vectors = dict(zip(texts.index, query_matrix, strict=True))

    fields = ["product_title", "product_brand", "product_color", "product_bullet_point"]
    records = list(products[fields].itertuples(index=False, name=None))
    full = BM25([product_text(t, b, c, p) for t, b, c, p in records])
    lexicon = Lexicon.build(
        [terms(product_text(t, b, c, p)) for t, b, c, p in records], [terms(t) for t, *_ in records], min_df=4
    )
    args.models.mkdir(exist_ok=True)
    lexicon.save(args.models / "lexicon.json.gz")
    print("indexed", flush=True)

    groups = groups_of(frame)
    x = np.zeros((len(frame), len(FEATURES)), dtype=np.float32)
    qids, docs = frame.query_id.to_numpy(), frame.doc.to_numpy()
    for g in groups:
        query, chosen = texts[qids[g[0]]], docs[g]
        items = [Product(*records[d]) for d in chosen]
        x[g] = build(query, items, doc_vectors[chosen] @ vectors[qids[g[0]]], lexicon)
    print("features built", flush=True)

    gains = frame.esci_label.map(ESCI_GAINS).to_numpy(dtype=np.float64)
    grade = frame.esci_label.map({"E": 3, "S": 2, "C": 1, "I": 0}).to_numpy()
    is_test = (frame.split == "test").to_numpy()
    train_groups = [g for g in groups if not is_test[g[0]]]
    test_groups = [g for g in groups if is_test[g[0]]]
    cut = int(len(train_groups) * 0.85)

    def dataset(selected: list[np.ndarray], reference: lgb.Dataset | None = None) -> lgb.Dataset:
        index = np.concatenate(selected)
        return lgb.Dataset(
            x[index], grade[index], group=[len(g) for g in selected], feature_name=FEATURES, reference=reference
        )

    train_set = dataset(train_groups[:cut])
    booster = lgb.train(
        PARAMS, train_set, 800, valid_sets=[dataset(train_groups[cut:], train_set)],
        callbacks=[lgb.early_stopping(60), lgb.log_evaluation(100)],
    )  # fmt: skip

    rng = np.random.default_rng(0)
    methods: dict[str, np.ndarray] = {
        "Random order": rng.random(len(frame)),
        "BM25": x[:, FEATURES.index("bm25_all")],
        "Two-tower encoder": x[:, FEATURES.index("dense")],
        "Ironclad reranker": np.asarray(booster.predict(x)),
    }
    judged = {}
    per_query = {}
    for method, scores in methods.items():
        values = mean_ndcg(test_groups, gains, scores)
        per_query[method] = values
        low, high = bootstrap_ci(values)
        at10 = float(np.nanmean(mean_ndcg(test_groups, gains, scores, 10)))
        judged[method] = {"ndcg": float(np.nanmean(values)), "ci95": [low, high], "ndcg@10": at10}
    gap = per_query["Ironclad reranker"] - per_query["BM25"]
    report = {
        "dataset": "ESCI, US locale, task 1 (small version)",
        "test_queries": len(test_groups),
        "test_judgements": int(is_test.sum()),
        "ranking_judged_products": judged,
        "reranker_minus_bm25_ci95": list(bootstrap_ci(gap)),
        "full_catalogue_retrieval": retrieval(frame[is_test], full, doc_vectors, vectors, 2000, 0),
        "feature_gain": dict(
            sorted(
                zip(FEATURES, booster.feature_importance("gain").round(1).tolist(), strict=True),
                key=lambda item: -item[1],
            )
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    args.training.mkdir(parents=True, exist_ok=True)
    # What the retraining loop needs, so production never has to rebuild features from raw data.
    for name, chosen in (("rank_train", train_groups[:cut]), ("rank_eval", train_groups[cut:])):
        rows = np.concatenate(chosen)
        np.savez_compressed(
            args.training / f"{name}.npz", x=x[rows], y=grade[rows], gains=gains[rows],
            groups=np.array([len(g) for g in chosen]), rounds=booster.best_iteration,
        )  # fmt: skip

    index = np.concatenate(test_groups[:200])
    export_ranker(booster, args.models / "ranker.onnx", x[index])
    export_encoder(model, args.models)


if __name__ == "__main__":
    main()
