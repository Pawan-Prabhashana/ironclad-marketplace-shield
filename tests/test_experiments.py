import numpy as np
import pytest

from ironclad.experiments.assign import assign
from ironclad.experiments.ope import snips
from ironclad.experiments.stats import compare, cuped, sample_ratio_p


def test_assignment_is_stable_and_follows_the_weights():
    weights = {"a": 1.0, "b": 3.0}
    got = [assign("exp", f"user{i}", weights) for i in range(20_000)]
    assert got == [assign("exp", f"user{i}", weights) for i in range(20_000)]
    assert np.mean([g == "b" for g in got]) == pytest.approx(0.75, abs=0.02)


def test_experiments_do_not_share_their_split():
    weights = {"a": 1, "b": 1}
    same = [assign("one", f"u{i}", weights) == assign("two", f"u{i}", weights) for i in range(10_000)]
    assert np.mean(same) == pytest.approx(0.5, abs=0.03)


def test_bad_weights_are_refused():
    with pytest.raises(ValueError, match="weights"):
        assign("x", "u", {"a": 0})


def test_broken_splits_are_noticed():
    assert sample_ratio_p([5000, 5050], [1, 1]) > 0.05
    assert sample_ratio_p([5000, 5600], [1, 1]) < 0.001


def test_cuped_removes_known_variation():
    rng = np.random.default_rng(0)
    before = rng.normal(size=5000)
    after = before + rng.normal(size=5000) * 0.5
    adjusted, reduction = cuped(after, before)
    assert adjusted.mean() == pytest.approx(after.mean())
    assert reduction > 0.7


def test_peeking_does_not_create_winners():
    rng = np.random.default_rng(1)
    wrong = 0
    for _ in range(200):
        a, b = rng.normal(size=(2, 4000))
        wrong += any(compare(a[:n], b[:n]).significant for n in range(200, 4001, 200))
    assert wrong / 200 <= 0.05


def test_real_effects_are_found():
    rng = np.random.default_rng(2)
    effect = compare(rng.binomial(1, 0.05, 20_000), rng.binomial(1, 0.08, 20_000))
    assert effect.significant
    assert effect.low <= 0.03 <= effect.high


def test_replay_recovers_a_policy_it_never_ran():
    rng = np.random.default_rng(3)
    rates = np.array([0.1, 0.5])
    logged = np.array([0.9, 0.1])
    target = np.array([0.2, 0.8])
    action = rng.choice(2, 50_000, p=logged)
    reward = rng.binomial(1, rates[action]).astype(float)
    estimate = snips(reward, logged[action], target[action], draws=200)
    assert estimate.low <= float(rates @ target) <= estimate.high


def test_replay_needs_real_propensities():
    with pytest.raises(ValueError, match="positive"):
        snips(np.ones(2), np.array([0.0, 1.0]), np.ones(2))
