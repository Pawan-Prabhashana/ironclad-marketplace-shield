"""Recommendations: nearest items to the session vector, trusted quality, and one honest gamble."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

QUALITY_WEIGHT = 0.06
DEMAND_WEIGHT = 0.02
EXPLORE_RATE = 0.15


@dataclass(frozen=True)
class Slot:
    product: str
    score: float
    propensity: float
    explored: bool


def choose(
    ids: list[str],
    similarity: np.ndarray,
    rating: np.ndarray,
    demand: np.ndarray,
    slots: int,
    rng: np.random.Generator,
) -> list[Slot]:
    """Rank candidates, and sometimes give the last slot to a random runner-up.

    Without exploration the system only learns about products it already likes. The probability of
    every choice is recorded, which is what makes off-policy evaluation possible later.
    """
    score = similarity + QUALITY_WEIGHT * (rating - rating.mean()) + DEMAND_WEIGHT * np.log1p(demand)
    order = np.argsort(-score, kind="stable")
    picked = order[:slots]
    runners = order[slots:]
    result = [Slot(ids[i], float(score[i]), 1.0, False) for i in picked]
    if len(runners) and len(result) == slots:
        if rng.random() < EXPLORE_RATE:
            lucky = int(rng.choice(runners))
            result[-1] = Slot(ids[lucky], float(score[lucky]), EXPLORE_RATE / len(runners), True)
        else:
            last = result[-1]
            result[-1] = Slot(last.product, last.score, 1 - EXPLORE_RATE, False)
    return result
