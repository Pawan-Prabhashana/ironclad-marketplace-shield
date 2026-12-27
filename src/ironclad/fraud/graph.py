"""Graph models for fraud, on multi-relation graphs.

``RelationSAGE`` keeps a node's own features separate from each relation's neighbourhood. That
matters for fraud, where most neighbours of a fraudster are honest and plain averaging washes the
signal out.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import io, sparse
from torch import nn

RELATIONS = {"yelp": ("net_rur", "net_rtr", "net_rsr"), "amazon": ("net_upu", "net_usu", "net_uvu")}
FILES = {"yelp": "YelpChi.mat", "amazon": "Amazon.mat"}
AMAZON_UNLABELLED = 3305  # the dataset authors left the first 3,305 users unlabelled


@dataclass
class FraudGraph:
    name: str
    features: np.ndarray
    labels: np.ndarray
    relations: list[sparse.csr_matrix]
    labelled: np.ndarray


def load_graph(name: str, root: Path) -> FraudGraph:
    raw = io.loadmat(root / FILES[name], spmatrix=True)
    features = np.asarray(raw["features"].todense(), dtype=np.float32)
    labels = raw["label"].ravel().astype(np.int64)
    first = AMAZON_UNLABELLED if name == "amazon" else 0
    return FraudGraph(
        name=name,
        features=features,
        labels=labels,
        relations=[row_normalise(raw[r].tocsr()) for r in RELATIONS[name]],
        labelled=np.arange(first, len(labels)),
    )


def row_normalise(adjacency: sparse.csr_matrix) -> sparse.csr_matrix:
    adjacency = adjacency.astype(np.float32)
    adjacency.data[:] = 1
    degree = np.asarray(adjacency.sum(1)).ravel()
    return sparse.diags(1 / np.maximum(degree, 1)).dot(adjacency).tocsr().astype(np.float32)


def standardise(features: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Scale with training statistics only."""
    mean, std = features[train].mean(0), features[train].std(0) + 1e-6
    return np.clip((features - mean) / std, -5, 5).astype(np.float32)


def neighbour_features(graph: FraudGraph, hops: int = 2) -> np.ndarray:
    """Own features plus neighbourhood means per relation. Uses no labels."""
    blocks = [graph.features]
    for relation in graph.relations:
        current = graph.features
        for _ in range(hops):
            current = relation @ current
            blocks.append(current)
        degree = np.diff(relation.indptr)[:, None]
        blocks.append(np.log1p(degree).astype(np.float32))
    return np.hstack(blocks)


def to_torch(matrix: sparse.csr_matrix) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr.astype(np.int64)),
        torch.from_numpy(matrix.indices.astype(np.int64)),
        torch.from_numpy(matrix.data),
        size=matrix.shape,
    )


class RelationSAGE(nn.Module):
    def __init__(self, n_features: int, n_relations: int, hidden: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.own = nn.Linear(n_features, hidden)
        self.first = nn.ModuleList(nn.Linear(n_features, hidden) for _ in range(n_relations))
        self.second = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(n_relations))
        self.norm1 = nn.LayerNorm(hidden * (n_relations + 1))
        self.mix = nn.Linear(hidden * (n_relations + 1), hidden)
        self.out = nn.Sequential(
            nn.LayerNorm(hidden * (n_relations + 2)),
            nn.Dropout(dropout),
            nn.Linear(hidden * (n_relations + 2), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, relations: list[torch.Tensor]) -> torch.Tensor:
        own = torch.relu(self.own(x))
        hop1 = [torch.relu(layer(a @ x)) for layer, a in zip(self.first, relations, strict=True)]
        h = torch.relu(self.mix(self.dropout(self.norm1(torch.cat([own, *hop1], 1)))))
        hop2 = [torch.relu(layer(a @ h)) for layer, a in zip(self.second, relations, strict=True)]
        return self.out(torch.cat([own, h, *hop2], 1))
