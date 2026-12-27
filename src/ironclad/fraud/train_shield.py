"""Train the live detector and test it on attack styles it has never seen."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from sklearn.metrics import average_precision_score, roc_auc_score

from ironclad.fraud.rings import FEATURES, extract
from ironclad.fraud.simulator import STYLES, simulate

SEEN, UNSEEN = ("burst", "device_farm"), ("camouflage", "slow_drip")
MAX_FALSE_POSITIVE_RATE = 0.002


def worlds(seeds: range, styles: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for seed in seeds:
        events = simulate(seed, styles)
        evidence = extract(events)
        label = events.groupby("account").label.max()
        xs.append(evidence.features)
        ys.append(label.loc[evidence.accounts].to_numpy())
    return np.vstack(xs), np.concatenate(ys)


def rule_score(x: np.ndarray) -> np.ndarray:
    """What a careful analyst would write by hand: new account, five stars, no purchase, crowded network."""
    column = {name: x[:, i] for i, name in enumerate(FEATURES)}
    return (
        (column["account_age_log"] < np.log1p(7)).astype(float)
        + (column["five_star_share"] > 0.9)
        + (column["unverified_review_share"] > 0.5)
        + (column["accounts_on_network_log"] > np.log(5))
        + 1e-3 * column["accounts_on_network_log"]
    )


def fit(x: np.ndarray, y: np.ndarray, seed: int = 0) -> lgb.Booster:
    params = {
        "objective": "binary", "learning_rate": 0.04, "num_leaves": 15, "min_data_in_leaf": 60,
        "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5,
        "verbose": -1, "seed": seed,
    }  # fmt: skip
    return lgb.train(params, lgb.Dataset(x, y), 300)


def predict(model: lgb.Booster, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(x))


def threshold_for(scores: np.ndarray, labels: np.ndarray, rate: float) -> float:
    return float(np.quantile(scores[labels == 0], 1 - rate))


def measure(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    flagged = scores > threshold
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "recall": float(flagged[labels == 1].mean()),
        "precision": float(labels[flagged].mean()) if flagged.any() else 0.0,
        "false_positive_rate": float(flagged[labels == 0].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=120)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--report", type=Path, default=Path("reports/shield_benchmark.json"))
    args = parser.parse_args()
    n = args.worlds

    # Generalisation study: train on two styles, test on the other two.
    x_seen, y_seen = worlds(range(0, n), SEEN)
    x_val, y_val = worlds(range(10_000, 10_000 + n // 3), SEEN)
    probe = fit(x_seen, y_seen)
    limit = threshold_for(predict(probe, x_val), y_val, MAX_FALSE_POSITIVE_RATE)
    rule_limit = threshold_for(rule_score(x_val), y_val, MAX_FALSE_POSITIVE_RATE)
    study = {}
    for name, styles, start in (("seen_styles", SEEN, 20_000), ("unseen_styles", UNSEEN, 30_000)):
        x, y = worlds(range(start, start + n // 3), styles)
        study[name] = {
            "styles": list(styles),
            "hand_written_rules": measure(rule_score(x), y, rule_limit),
            "ironclad_shield": measure(predict(probe, x), y, limit),
        }

    # Production model: all styles, with its own validation and test worlds.
    x_train, y_train = worlds(range(40_000, 40_000 + n), STYLES)
    x_val, y_val = worlds(range(50_000, 50_000 + n // 3), STYLES)
    x_test, y_test = worlds(range(60_000, 60_000 + n // 3), STYLES)
    booster = fit(x_train, y_train)
    limit = threshold_for(predict(booster, x_val), y_val, MAX_FALSE_POSITIVE_RATE)
    events = simulate(1)
    started = time.perf_counter()
    extract(events)
    report = {
        "data": "simulated marketplace weeks, disjoint seeds for training, validation and test",
        "generalisation": study,
        "production_model": {**measure(predict(booster, x_test), y_test, limit), "threshold": limit},
        "extract_seconds": round(time.perf_counter() - started, 3),
        "events_in_window": len(events),
        "feature_gain": dict(
            sorted(
                zip(FEATURES, booster.feature_importance("gain").round(1).tolist(), strict=True),
                key=lambda item: -item[1],
            )
        ),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    kind = [("features", FloatTensorType([None, len(FEATURES)]))]
    proto = convert_lightgbm(booster, initial_types=kind, target_opset=15, zipmap=False)
    path = args.models / "shield.onnx"
    path.write_bytes(proto.SerializeToString())
    got = ort.InferenceSession(str(path)).run(None, {"features": x_test[:500]})[1][:, 1]
    if np.abs(got - predict(booster, x_test[:500])).max() > 1e-4:
        raise RuntimeError("ONNX shield does not match LightGBM")
    (args.models / "shield.json").write_text(json.dumps({"threshold": limit, "features": FEATURES}, indent=2) + "\n")


if __name__ == "__main__":
    main()
