"""Statistics for online experiments.

Results are watched live, so ordinary p-values are wrong: checking every hour and stopping at the
first p < 0.05 produces far more than 5% false wins. Intervals here are asymptotic confidence
sequences (Waudby-Smith et al., 2024), which stay valid however often anyone looks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Effect:
    control_mean: float
    treatment_mean: float
    difference: float
    low: float
    high: float
    n_control: int
    n_treatment: int
    variance_reduction: float = 0.0

    @property
    def significant(self) -> bool:
        return self.low > 0 or self.high < 0


def sample_ratio_p(counts: list[int], weights: list[float]) -> float:
    """Chi-square test that traffic was split as designed. Below 0.001 the experiment is broken."""
    observed = np.asarray(counts, dtype=float)
    share = np.asarray(weights, dtype=float) / np.sum(weights)
    if observed.sum() == 0:
        return 1.0
    return float(stats.chisquare(observed, observed.sum() * share).pvalue)


def cuped(outcome: np.ndarray, before: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove the part of the outcome that pre-experiment behaviour already explains."""
    variance = before.var()
    if variance == 0 or outcome.var() == 0:
        return outcome, 0.0
    theta = np.cov(outcome, before, ddof=0)[0, 1] / variance
    adjusted = outcome - theta * (before - before.mean())
    return adjusted, float(1 - adjusted.var() / outcome.var())


def sequence_radius(variance_of_mean: float, n: int, alpha: float, tightest_at: int) -> float:
    """Half-width of an always-valid interval, tightest near ``tightest_at`` users."""
    budget = -2 * np.log(alpha)
    rho2 = (budget + np.log(budget + 1)) / tightest_at
    boundary = (n * rho2 + 1) / rho2 * np.log((n * rho2 + 1) / alpha**2)
    return float(np.sqrt(variance_of_mean * boundary / n))


def compare(
    control: np.ndarray,
    treatment: np.ndarray,
    before_control: np.ndarray | None = None,
    before_treatment: np.ndarray | None = None,
    alpha: float = 0.05,
    always_valid: bool = True,
    tightest_at: int = 5000,
) -> Effect:
    """Treatment minus control, one value per user."""
    control, treatment = np.asarray(control, float), np.asarray(treatment, float)
    reduction = 0.0
    if before_control is not None and before_treatment is not None:
        joined, reduction = cuped(
            np.concatenate([control, treatment]), np.concatenate([before_control, before_treatment])
        )
        control, treatment = joined[: len(control)], joined[len(control) :]
    n_c, n_t = len(control), len(treatment)
    if min(n_c, n_t) < 2:
        return Effect(0, 0, 0, -np.inf, np.inf, n_c, n_t)
    variance = control.var(ddof=1) / n_c + treatment.var(ddof=1) / n_t
    difference = treatment.mean() - control.mean()
    if always_valid:
        radius = sequence_radius(variance, n_c + n_t, alpha, tightest_at)
    else:
        radius = float(stats.norm.ppf(1 - alpha / 2) * np.sqrt(variance))
    return Effect(
        float(control.mean()), float(treatment.mean()), float(difference),
        float(difference - radius), float(difference + radius), n_c, n_t, reduction,
    )  # fmt: skip
