"""Cut a demo catalogue out of ESCI, small enough to live in the repository.

ESCI has real product text but no shops, prices or shoppers. Shop names and prices are invented
here, and the README says so.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ironclad.experiments.assign import unit_hash
from ironclad.search.train_encoder import load

SHOPS = [
    "Northwind Supply", "Juniper & Co", "Harbour Lane", "Copperfield Goods", "Marlow Market", "Tern Street",
    "Oakhurst Trading", "Pebble & Pine", "Lantern House", "Saltbox Store", "Finch and Field", "Quarry Works",
    "Redwood Depot", "Bluebell Home", "Kestrel Outdoor", "Maple Row", "Tidewater Shop", "Thistle & Thread",
    "Ironbridge Tools", "Sunday Kitchen", "Wren Electronics", "Meadow Kids", "Atlas Office", "Coral Bay Living",
]  # fmt: skip


# A public demo should be safe to open at work.
NOT_FOR_DEMO = re.compile(
    r"\b(sex\w*|adult toy|vibrat\w+|lingerie|thongs?|erotic\w*|nud(e|es|ity)|penis|breast\w*|condoms?|enhancement|"
    r"libido|cbd|thc|weed|marijuana|cannabis|kratom|bongs?|vap(e|es|ing)|cigar\w*|tobacco|guns?|pistols?|rifles?|ammo|"
    r"glock|holsters?|fuck\w*|shit\w*|bitch\w*|ass|dildo\w*|fetish|bondage|naughty|panties|boobs?|kill\w*|suicide)\b",
    re.IGNORECASE,
)


def price(product: str) -> int:
    """A stable invented price between about $5 and $180."""
    return max(499, round(np.exp(1.7 + 3.4 * unit_hash("price:" + product)) * 100 // 100) * 100 - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/interim"))
    parser.add_argument("--vectors", type=Path, default=Path("artifacts/doc_vectors.npy"))
    parser.add_argument("--out", type=Path, default=Path("data/demo"))
    parser.add_argument("--queries", type=int, default=900)
    args = parser.parse_args()
    products, examples = load(args.data)
    text = products.product_title + " " + products.product_bullet_point
    clean = ~text.str.contains(NOT_FOR_DEMO)
    examples = examples[clean.to_numpy()[examples.doc] & ~examples["query"].str.contains(NOT_FOR_DEMO)]
    test = examples[examples.split == "test"]
    exact = test[test.esci_label == "E"].groupby("query_id").size()
    good = exact[exact >= 8].sample(args.queries, random_state=11).index
    chosen = test[test.query_id.isin(good)]
    docs = np.sort(chosen.doc.unique())
    vectors = np.load(args.vectors)[docs]
    label = MiniBatchKMeans(len(SHOPS), random_state=3, n_init=5).fit_predict(vectors)
    out = products.iloc[docs][
        ["product_id", "product_title", "product_brand", "product_color", "product_bullet_point"]
    ].copy()
    out.columns = ["id", "title", "brand", "color", "bullets"]
    out["shop"] = [SHOPS[i] for i in label]
    out["price_cents"] = [price(i) for i in out.id]
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out / "catalogue.parquet", index=False, compression="zstd")
    queries = chosen.drop_duplicates("query_id")["query"].sort_values()
    (args.out / "queries.txt").write_text("\n".join(queries) + "\n")
    print(f"{len(out)} products from {len(queries)} searches")


if __name__ == "__main__":
    main()
