"""A compact two-tower text encoder.

Queries and products are bags of hashed words, bigrams and character trigrams, pooled with a
learned importance weight for each feature. The design follows Nigam et al., "Semantic Product
Search" (KDD 2019), which showed that average pooling works well for short product queries. It
trains on a laptop CPU and encodes a query in well under a millisecond.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ironclad.search.text import HASH_BUCKETS


class TwoTower(nn.Module):
    def __init__(self, dim: int = 96, buckets: int = HASH_BUCKETS) -> None:
        super().__init__()
        self.embed = nn.Embedding(buckets, dim, padding_idx=0, sparse=True)
        self.importance = nn.Embedding(buckets, 1, padding_idx=0, sparse=True)
        self.query_head = nn.Linear(dim, dim, bias=False)
        self.doc_head = nn.Linear(dim, dim, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(3.0))
        nn.init.normal_(self.embed.weight, std=0.1)
        nn.init.zeros_(self.importance.weight)
        nn.init.eye_(self.query_head.weight)
        nn.init.eye_(self.doc_head.weight)

    def pool(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids > 0).float().unsqueeze(-1)
        weight = torch.exp(self.importance(ids)) * mask
        return (self.embed(ids) * weight).sum(1) / weight.sum(1).clamp(min=1e-6)

    def pool_flat(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """The same pooling over concatenated bags. Much faster to train than padded batches."""
        weight = torch.exp(self.importance(ids)).squeeze(-1)
        total = F.embedding_bag(ids, self.embed.weight, offsets, mode="sum", per_sample_weights=weight, sparse=True)
        bag = torch.bucketize(torch.arange(len(ids)), offsets, right=True) - 1
        norm = torch.zeros(len(offsets)).index_add(0, bag, weight)
        return total / norm.clamp(min=1e-6).unsqueeze(-1)

    def query_flat(self, bags: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return F.normalize(self.query_head(self.pool_flat(*bags)), dim=-1)

    def doc_flat(self, bags: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return F.normalize(self.doc_head(self.pool_flat(*bags)), dim=-1)

    def query(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.query_head(self.pool(ids)), dim=-1)

    def doc(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.doc_head(self.pool(ids)), dim=-1)


class Tower(nn.Module):
    """One side of the model, for ONNX export."""

    def __init__(self, model: TwoTower, side: str) -> None:
        super().__init__()
        self.model, self.side = model, side

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model.query(ids) if self.side == "query" else self.model.doc(ids)
