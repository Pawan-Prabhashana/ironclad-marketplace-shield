"""Off-policy evaluation: estimate how a policy would have done from another policy's logs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    effective_samples: float


def snips(
    reward: np.ndarray,
    logged: np.ndarray,
    target: np.ndarray,
    clip: float | None = None,
    draws: int = 1000,
    seed: int = 0,
) -> Estimate:
    """Self-normalised inverse propensity score with a bootstrap interval.

    ``logged`` and ``target`` are each policy's probability of the action that was shown.
    """
    if np.any(logged <= 0):
        raise ValueError("logged propensities must be positive")
    weight = target / logged
    if clip is not None:
        weight = np.minimum(weight, clip)
    rng = np.random.default_rng(seed)
    n = len(reward)
    samples = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, n, n)
        samples[i] = (weight[pick] * reward[pick]).sum() / weight[pick].sum()
    return Estimate(
        value=float((weight * reward).sum() / weight.sum()),
        low=float(np.quantile(samples, 0.025)),
        high=float(np.quantile(samples, 0.975)),
        effective_samples=float(weight.sum() ** 2 / (weight**2).sum()),
    )
