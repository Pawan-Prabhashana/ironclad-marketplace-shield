"""Turn a window of marketplace events into per-account evidence of coordination.

The key signal is lockstep behaviour: accounts that touch the same products at the same time,
more than product popularity explains. One account looks normal. A ring does not.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

FEATURES = [
    "reviews",
    "clicks",
    "products",
    "purchase_rate",
    "unverified_review_share",
    "five_star_share",
    "rating_gap",
    "account_age_log",
    "event_gap_log",
    "accounts_on_device_log",
    "accounts_on_network_log",
    "network_five_star_share",
    "lockstep",
    "lockstep_partners_log",
    "partner_age_log",
    "partner_five_star_share",
    "partner_unverified_share",
    "partner_network_overlap",
    "peel_density",
    "target_surge",
]
BUCKETS = (600.0, 7200.0, 86400.0)


@dataclass
class Evidence:
    accounts: np.ndarray
    features: np.ndarray


def peel(edges: sparse.csr_matrix) -> np.ndarray:
    """Greedy dense-subgraph peeling on an account by product graph, after FRAUDAR (KDD 2016).

    Edges into popular products weigh less, so rings cannot hide by also reviewing bestsellers.
    Returns, for every account, the best density of any block that still contained it.
    """
    n_accounts, n_products = edges.shape
    weight = 1 / np.log(np.asarray((edges > 0).sum(0)).ravel() + 5)
    coo = edges.tocoo()
    values = weight[coo.col]
    degree = np.zeros(n_accounts + n_products)
    np.add.at(degree, coo.row, values)
    np.add.at(degree, n_accounts + coo.col, values)
    by_account, by_product = edges.tocsr(), edges.tocsc()
    heap = [(d, i) for i, d in enumerate(degree) if d > 0]
    heapq.heapify(heap)
    alive = degree > 0
    total, count = values.sum(), int(alive.sum())
    best = np.zeros(n_accounts + n_products)
    running = 0.0
    while heap:
        d, node = heapq.heappop(heap)
        if not alive[node] or d > degree[node] + 1e-9:
            continue
        running = max(running, total / count)
        best[node] = running
        alive[node] = False
        total -= degree[node]
        count -= 1
        if node < n_accounts:
            others = by_account.indices[by_account.indptr[node] : by_account.indptr[node + 1]]
            for product in others:
                other = n_accounts + product
                if alive[other]:
                    degree[other] -= weight[product]
                    heapq.heappush(heap, (degree[other], other))
        else:
            product = node - n_accounts
            for other in by_product.indices[by_product.indptr[product] : by_product.indptr[product + 1]]:
                if alive[other]:
                    degree[other] -= weight[product]
                    heapq.heappush(heap, (degree[other], other))
        if count == 0:
            break
    return best[:n_accounts]


def _ones(rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int]) -> sparse.csr_matrix:
    matrix = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=shape)
    matrix.sum_duplicates()
    matrix.data[:] = 1
    return matrix


def lockstep_graph(reviews: pd.DataFrame, n_accounts: int) -> sparse.csr_matrix:
    """Account by account weights for reviewing the same product at close to the same time."""
    total = sparse.csr_matrix((n_accounts, n_accounts), dtype=np.float32)
    if reviews.empty:
        return total
    product_counts = reviews.groupby("p").a.nunique()
    for width in BUCKETS:
        slot = (reviews.ts // width).astype(np.int64)
        column, _ = pd.factorize(pd.MultiIndex.from_arrays([reviews.p, slot]))
        member = _ones(reviews.a.to_numpy(), column, (n_accounts, int(column.max()) + 1))
        crowd = np.asarray(member.sum(0)).ravel()
        owner = np.zeros(len(crowd), dtype=np.int64)
        owner[column] = reviews.p.to_numpy()
        # Share of all of a product's reviewers who arrived inside this one slot.
        concentration = crowd / product_counts.reindex(owner).to_numpy()
        weight = concentration / np.log(crowd + 5)
        weight[crowd > 400] = 0  # a crowd this large is a sale, and would make the matrix dense
        total = total + (member.multiply(weight[None, :]).tocsr() @ member.T).tocsr()
    total.setdiag(0)
    total.eliminate_zeros()
    return total.tocsr()


def extract(events: pd.DataFrame) -> Evidence:
    """Features for every account seen in the window."""
    a, accounts = pd.factorize(events.account)
    p, products = pd.factorize(events["product"])
    frame = pd.DataFrame(
        {
            "a": a, "p": p, "ts": events.ts.to_numpy(float), "type": events.type.to_numpy(),
            "rating": events.rating.to_numpy(float), "age": events.age_days.to_numpy(float),
            "device": pd.factorize(events.device)[0], "network": pd.factorize(events.network)[0],
        }
    )  # fmt: skip
    n = len(accounts)
    reviews = frame[frame.type == "review"]
    clicks, buys = frame[frame.type == "click"], frame[frame.type == "purchase"]

    def per_account(series: pd.Series, default: float = 0.0) -> np.ndarray:
        return series.reindex(range(n)).fillna(default).to_numpy(float)

    n_reviews = np.bincount(reviews.a, minlength=n).astype(float)
    n_clicks = np.bincount(clicks.a, minlength=n).astype(float)
    n_buys = np.bincount(buys.a, minlength=n).astype(float)
    bought = set(zip(buys.a, buys.p, strict=True))
    unverified = np.fromiter(((x, y) not in bought for x, y in zip(reviews.a, reviews.p, strict=True)), float)
    unverified_share = np.bincount(reviews.a, unverified, minlength=n) / np.maximum(n_reviews, 1)
    five_share = np.bincount(reviews.a, reviews.rating == 5, minlength=n) / np.maximum(n_reviews, 1)

    # Leave-one-out product average, so a reviewer is compared with everyone else.
    size = reviews.groupby("p").rating.transform("size")
    others = (reviews.groupby("p").rating.transform("sum") - reviews.rating) / (size - 1).clip(lower=1)
    gap = (reviews.rating - others.where(size > 1, reviews.rating)).groupby(reviews.a).mean()
    ordered = frame.sort_values(["a", "ts"])
    event_gap = ordered.groupby("a").ts.diff().groupby(ordered.a).median()

    device = frame.groupby("a").device.first().to_numpy()
    network = frame.groupby("a").network.first().to_numpy()
    on_device = np.bincount(device)[device]
    on_network = np.bincount(network)[network]
    network_five = (np.bincount(network, five_share) / np.maximum(np.bincount(network), 1))[network]
    age_log = np.log1p(frame.groupby("a").age.first().to_numpy())

    graph = lockstep_graph(reviews, n)
    strength = np.asarray(graph.sum(1)).ravel()
    partners = np.diff(graph.indptr)
    norm = np.maximum(strength, 1e-9)
    coo = graph.tocoo()
    same_network = np.bincount(coo.row, coo.data * (network[coo.row] == network[coo.col]), minlength=n) / norm

    review_edges = _ones(reviews.a.to_numpy(), reviews.p.to_numpy(), (n, len(products)))
    density = peel(review_edges) if len(reviews) else np.zeros(n)

    # How concentrated in time is the busiest product this account reviewed?
    surge = pd.Series(0.0, index=reviews.index)
    if len(reviews):
        slot = (reviews.ts // BUCKETS[1]).astype(np.int64)
        in_slot = reviews.groupby([reviews.p, slot]).a.transform("nunique")
        surge = np.log1p(in_slot) * in_slot / reviews.groupby("p").a.transform("nunique")
    surge_max = per_account(surge.groupby(reviews.a).max())

    columns = [
        n_reviews, n_clicks, per_account(frame.groupby("a").p.nunique()), n_buys / np.maximum(n_clicks, 1),
        unverified_share, five_share, per_account(gap), age_log, np.log1p(per_account(event_gap, 1e6)),
        np.log(on_device), np.log(on_network), network_five, strength, np.log1p(partners),
        graph @ age_log / norm, graph @ five_share / norm, graph @ unverified_share / norm, same_network,
        density, surge_max,
    ]  # fmt: skip
    return Evidence(np.asarray(accounts), np.column_stack(columns).astype(np.float32))


def rings(
    events: pd.DataFrame, suspects: set[str], min_size: int = 6, min_share: float = 0.6, min_overall: float = 0.15
) -> list[tuple[list[str], list[str]]]:
    """Group suspects by the product they push. Returns (accounts, targets) pairs, largest first.

    A target is a product where suspects wrote most of the reviews during the push, and a real
    share of all its reviews. Rings also review bestsellers as cover, and several rings may use
    the same one. So products are taken in order of how much suspects dominate them, and a product
    whose suspects are already explained by other targets is cover, unless one ring pushes both.
    """
    reviews = events[events.type == "review"]
    everyone = reviews.groupby("product").account.nunique()
    pushed = reviews[reviews.account.isin(suspects)]
    size = pushed.groupby("product").account.nunique()
    size = size[size >= min_size]
    share = (size / everyone.reindex(size.index)).rename("share")
    order = pd.DataFrame({"share": share, "size": size}).sort_values(["share", "size"], ascending=False)
    groups: list[tuple[set[str], list[str]]] = []
    explained: set[str] = set()
    for product in order.index[order.share >= min_overall]:
        mine = pushed[pushed["product"] == product]
        during = reviews[(reviews["product"] == product) & reviews.ts.between(mine.ts.min(), mine.ts.max())]
        members = set(mine.account)
        if len(members) < min_share * during.account.nunique():
            continue
        same = next((g for g in groups if len(g[0] & members) >= 0.6 * max(len(g[0]), len(members))), None)
        if same:
            same[0].update(members)
            same[1].append(product)
        elif len(members - explained) >= max(min_size, 0.5 * len(members)):
            groups.append((members, [product]))
        else:
            continue
        explained |= members
    return sorted(((sorted(m), t) for m, t in groups), key=lambda g: -len(g[0]))
