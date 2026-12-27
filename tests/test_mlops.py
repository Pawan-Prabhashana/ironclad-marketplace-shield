import numpy as np
import pytest

from ironclad.mlops.drift import profile, report
from ironclad.mlops.registry import Registry, decide

NORMAL = np.random.default_rng(0).normal(size=(50_000, 1))
REFERENCE = profile(["f"], NORMAL)


def score(reference: list[dict], live: np.ndarray) -> float:
    return report(reference, live, 500)["worst_psi"]


def test_drift_is_quiet_when_nothing_changed():
    assert score(REFERENCE, np.random.default_rng(1).normal(size=(5000, 1))) < 0.02


def test_drift_is_loud_after_a_shift():
    result = report(REFERENCE, np.random.default_rng(1).normal(1.0, size=(5000, 1)), 500)
    assert result["worst_psi"] > 0.25
    assert result["drifted"]


@pytest.mark.parametrize("rate", [0.02, 0.1, 0.5])
def test_drift_handles_yes_or_no_features(rate):
    rng = np.random.default_rng(2)
    reference = profile(["f"], rng.binomial(1, rate, (50_000, 1)).astype(float))
    assert score(reference, rng.binomial(1, rate, (5000, 1)).astype(float)) < 0.02
    assert score(reference, rng.binomial(1, 0.9, (5000, 1)).astype(float)) > 0.25


def test_few_searches_never_trigger_retraining():
    result = report(REFERENCE, np.full((2000, 1), 9.0), 100)
    assert result["worst_psi"] > 1
    assert not result["drifted"]


def test_the_gate_promotes_only_real_improvements():
    rng = np.random.default_rng(3)
    champion = rng.uniform(0.6, 0.9, 2000)
    assert decide(champion, champion + rng.normal(0.01, 0.05, 2000)).promote
    assert not decide(champion, champion + rng.normal(-0.01, 0.05, 2000)).promote
    assert not decide(champion, champion.copy()).promote


@pytest.mark.integration
def test_versions_promote_and_roll_back(settings, tmp_path):
    registry = Registry(settings.database_url, tmp_path)
    file = tmp_path / "m.onnx"
    for content in (b"one", b"two"):
        file.write_bytes(content)
        registry.promote("toy", registry.register("toy", file, {}), "test")
    assert registry.live("toy")[0] == 2
    assert registry.rollback("toy") == 1
    assert registry.live("toy")[1].read_bytes() == b"one"
    with pytest.raises(LookupError):
        registry.rollback("toy")


@pytest.mark.integration
def test_a_tampered_model_is_refused(settings, tmp_path):
    registry = Registry(settings.database_url, tmp_path)
    file = tmp_path / "m.onnx"
    file.write_bytes(b"good")
    registry.promote("safe", registry.register("safe", file, {}), "test")
    registry.live("safe")[1].write_bytes(b"evil")
    with pytest.raises(RuntimeError, match="checksum"):
        registry.live("safe")
