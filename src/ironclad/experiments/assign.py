"""Stable variant assignment."""

from __future__ import annotations

import hashlib


def unit_hash(key: str) -> float:
    """A deterministic draw in [0, 1)."""
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


def assign(experiment: str, user: str, weights: dict[str, float]) -> str:
    """The same user always gets the same variant. Different experiments are independent."""
    total = sum(weights.values())
    if total <= 0 or any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative and sum to more than zero")
    draw = unit_hash(f"{experiment}:{user}") * total
    running = 0.0
    for name, weight in weights.items():
        running += weight
        if draw < running:
            return name
    return next(reversed(weights))
