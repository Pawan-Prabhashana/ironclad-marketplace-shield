"""Ranker settings and export, shared by first training and the retraining loop. Needs no PyTorch."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10],
    "label_gain": [0, 1, 10, 100],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 7,
}


def export_ranker(booster: lgb.Booster, path: Path, sample: np.ndarray) -> None:
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    proto = convert_lightgbm(
        booster, initial_types=[("features", FloatTensorType([None, sample.shape[1]]))], target_opset=15
    )
    path.write_bytes(proto.SerializeToString())
    got = ort.InferenceSession(str(path)).run(None, {"features": sample})[0].ravel()
    want = booster.predict(sample)
    if np.abs(got - want).max() > 1e-3:
        raise RuntimeError("ONNX ranker does not match LightGBM")
