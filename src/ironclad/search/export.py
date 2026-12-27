"""ONNX export, with a parity check so a broken export can never ship."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from ironclad.search.encoder import TwoTower


def _quantise(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int8. Four times smaller, and rows keep their own scale."""
    scale = np.abs(table).max(axis=1, keepdims=True) / 127
    scale[scale == 0] = 1
    return np.round(table / scale).astype(np.int8), scale.astype(np.float32)


def export_encoder(model: TwoTower, out: Path) -> None:
    """Write one graph with two outputs that share the int8 embedding table.

    The graph is built by hand because the exporter would duplicate the table and store it as
    float32. Input: ids [batch, tokens], where 0 is padding. ``side`` picks the projection.
    """
    table, scale = _quantise(model.embed.weight.detach().numpy())
    weight = np.exp(model.importance.weight.detach().numpy())
    weight[0] = 0  # padding contributes nothing
    heads = np.stack([model.query_head.weight.detach().numpy().T, model.doc_head.weight.detach().numpy().T])
    constants = {
        "table": table,
        "row_weight": (scale * weight).astype(np.float32),
        "weight": weight.astype(np.float32),
        "heads": heads.astype(np.float32),
        "axis1": np.array([1], dtype=np.int64),
        "eps": np.array(1e-6, dtype=np.float32),
    }
    nodes = [
        helper.make_node("Gather", ["table", "ids"], ["codes"]),
        helper.make_node("Cast", ["codes"], ["codes_f"], to=TensorProto.FLOAT),
        helper.make_node("Gather", ["row_weight", "ids"], ["rw"]),
        helper.make_node("Mul", ["codes_f", "rw"], ["weighted"]),
        helper.make_node("ReduceSum", ["weighted", "axis1"], ["total"], keepdims=0),
        helper.make_node("Gather", ["weight", "ids"], ["w"]),
        helper.make_node("ReduceSum", ["w", "axis1"], ["norm"], keepdims=0),
        helper.make_node("Max", ["norm", "eps"], ["safe"]),
        helper.make_node("Div", ["total", "safe"], ["pooled"]),
        helper.make_node("Gather", ["heads", "side"], ["head"]),
        helper.make_node("MatMul", ["pooled", "head"], ["projected"]),
        helper.make_node("LpNormalization", ["projected"], ["vector"], axis=-1, p=2),
    ]
    graph = helper.make_graph(
        nodes,
        "ironclad-two-tower",
        [
            helper.make_tensor_value_info("ids", TensorProto.INT64, ["batch", "tokens"]),
            helper.make_tensor_value_info("side", TensorProto.INT64, []),
        ],
        [helper.make_tensor_value_info("vector", TensorProto.FLOAT, ["batch", table.shape[1]])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(proto)
    path = out / "encoder.onnx"
    onnx.save(proto, path)

    session = ort.InferenceSession(str(path))
    ids = np.random.default_rng(0).integers(1, table.shape[0], (64, 20))
    ids[:, 15:] = 0
    with torch.no_grad():
        expected = [model.query(torch.from_numpy(ids)).numpy(), model.doc(torch.from_numpy(ids)).numpy()]
    for side, want in enumerate(expected):
        got = session.run(None, {"ids": ids, "side": np.array(side, dtype=np.int64)})[0]
        cosine = float((got * want).sum(1).min())
        if cosine < 0.999:
            raise RuntimeError(f"ONNX encoder drifted from PyTorch: worst cosine {cosine:.4f}")
