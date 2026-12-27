"""Train the two-tower encoder on ESCI.

Stage 1 is self-supervised on the catalogue: a product's title should match its own description.
Stage 2 uses 70% of the training queries: exact matches are pulled close, and products that shoppers
judged a substitute, complement or irrelevant for that same query act as hard negatives.
Test queries and their labels are never read here.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ironclad.search.encoder import TwoTower
from ironclad.search.text import MAX_WORDS_DOC, MAX_WORDS_QUERY, encode, product_text


def load(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    products = pd.read_parquet(data / "prod_us.parquet").fillna("").reset_index(drop=True)
    examples = pd.read_parquet(data / "ex_us.parquet").reset_index(drop=True)
    lookup = pd.Series(products.index, index=products.product_id)
    examples["doc"] = lookup.loc[examples.product_id].to_numpy()
    return products, examples


def ranker_fold(query_ids: pd.Series) -> np.ndarray:
    """Training queries kept away from the encoder.

    The reranker uses the encoder's score as an input. If both learned from the same queries, that
    score would look better in training than it is in production.
    """
    return (query_ids % 10 < 3).to_numpy()


def compact(ids: list[int]) -> np.ndarray:
    return np.asarray(ids, dtype=np.int32)


def catalogue_ids(products: pd.DataFrame) -> list[np.ndarray]:
    fields = products[["product_title", "product_brand", "product_color", "product_bullet_point"]]
    return [
        compact(encode(product_text(title, brand, color, bullets), MAX_WORDS_DOC))
        for title, brand, color, bullets in fields.itertuples(index=False, name=None)
    ]


def bags(rows: list) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenated ids plus the offset where each row starts."""
    lengths = np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows))
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return torch.from_numpy(np.concatenate(rows).astype(np.int64)), torch.from_numpy(offsets)


class Optimiser:
    """Sparse Adam for the embedding tables, Adam for the small dense layers."""

    def __init__(self, model: TwoTower, lr: float) -> None:
        tables = [model.embed.weight, model.importance.weight]
        rest = [model.query_head.weight, model.doc_head.weight, model.log_scale]
        self.parts = [torch.optim.SparseAdam(tables, lr=lr), torch.optim.Adam(rest, lr=lr / 3)]

    def step(self, loss: torch.Tensor) -> None:
        for part in self.parts:
            part.zero_grad()
        loss.backward()
        for part in self.parts:
            part.step()

    def scale_lr(self, factor: float) -> None:
        for part in self.parts:
            for group in part.param_groups:
                group["lr"] *= factor


def train(data: Path, out: Path, pre_epochs: int, epochs: int, batch: int, seed: int = 7) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    products, examples = load(data)
    docs = catalogue_ids(products)
    titles = [compact(encode(t, MAX_WORDS_QUERY)) for t in products.product_title]
    bodies = [
        compact(encode(product_text(None, b, c, p), MAX_WORDS_DOC))
        for b, c, p in products[["product_brand", "product_color", "product_bullet_point"]].itertuples(index=False)
    ]
    usable = np.array([i for i, b in enumerate(bodies) if len(b) > 20])
    model = TwoTower()
    optimiser = Optimiser(model, lr=3e-3)
    started = time.time()

    for epoch in range(pre_epochs):
        order = rng.permutation(usable)
        total = 0.0
        steps = len(order) // batch
        for step in range(steps):
            pick = order[step * batch : (step + 1) * batch]
            # A random window of the title imitates a short query.
            queries = []
            for i in pick:
                ids = titles[i]
                keep = max(4, int(len(ids) * rng.uniform(0.3, 1)))
                start = rng.integers(0, len(ids) - keep + 1) if len(ids) > keep else 0
                queries.append(ids[start : start + keep])
            target = docs if rng.random() < 0.5 else bodies
            q = model.query_flat(bags(queries))
            d = model.doc_flat(bags([target[i] for i in pick]))
            loss = F.cross_entropy(model.log_scale.exp().clamp(max=60) * q @ d.T, torch.arange(len(pick)))
            optimiser.step(loss)
            total += loss.item()
            if step % 100 == 0:
                print(f"  step {step}/{steps} loss {loss.item():.3f} {time.time() - started:.0f}s", flush=True)
        print(f"stage 1 epoch {epoch} loss {total / steps:.3f} {time.time() - started:.0f}s", flush=True)

    labelled = examples[(examples.split == "train") & ~ranker_fold(examples.query_id)]
    queries_by_id = labelled.drop_duplicates("query_id").set_index("query_id")["query"]
    query_ids = {q: encode(text, MAX_WORDS_QUERY) for q, text in queries_by_id.items()}
    exact = labelled[labelled.esci_label == "E"]
    hard = labelled[labelled.esci_label != "E"].groupby("query_id").doc.apply(np.array).to_dict()
    pairs = exact[["query_id", "doc"]].to_numpy()
    optimiser.scale_lr(0.5)

    for epoch in range(epochs):
        order = rng.permutation(len(pairs))
        steps = len(order) // batch
        total = 0.0
        for step in range(steps):
            chosen = pairs[order[step * batch : (step + 1) * batch]]
            qid, pos = chosen[:, 0], chosen[:, 1]
            neg = np.array([rng.choice(hard[q]) if q in hard else rng.integers(len(docs)) for q in qid])
            q = model.query_flat(bags([query_ids[i] for i in qid]))
            d = model.doc_flat(bags([docs[i] for i in np.concatenate([pos, neg])]))
            logits = model.log_scale.exp().clamp(max=60) * q @ d.T
            # Other positives for the same query must not count as negatives.
            same = torch.from_numpy(qid[:, None] == qid[None, :])
            same.fill_diagonal_(False)
            logits[:, : len(qid)] = logits[:, : len(qid)].masked_fill(same, -1e4)
            loss = F.cross_entropy(logits, torch.arange(len(qid)))
            optimiser.step(loss)
            total += loss.item()
        print(f"stage 2 epoch {epoch} loss {total / steps:.3f} {time.time() - started:.0f}s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "encoder.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/interim"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--pre-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1024)
    args = parser.parse_args()
    train(args.data, args.out, args.pre_epochs, args.epochs, args.batch)
