"""ONNX models for serving. No PyTorch or LightGBM in the production image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from ironclad.search.features import Product, build
from ironclad.search.lexicon import Lexicon
from ironclad.search.text import MAX_WORDS_DOC, MAX_WORDS_QUERY, encode, pad, product_text


def session(path: Path, threads: int = 1) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class SearchModels:
    def __init__(self, directory: Path, ranker: Path | None = None) -> None:
        self.encoder = session(directory / "encoder.onnx")
        self.ranker = session(ranker or directory / "ranker.onnx")
        self.lexicon = Lexicon.load(directory / "lexicon.json.gz")

    def _encode(self, rows: list[list[int]], side: int) -> np.ndarray:
        feed = {"ids": pad(rows), "side": np.array(side, dtype=np.int64)}
        return self.encoder.run(None, feed)[0]

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([encode(query, MAX_WORDS_QUERY)], 0)[0]

    def encode_products(self, products: list[Product]) -> np.ndarray:
        rows = [encode(product_text(p.title, p.brand, p.color, p.bullets), MAX_WORDS_DOC) for p in products]
        return self._encode(rows, 1)

    def rank(self, query: str, products: list[Product], dense: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Relevance scores, plus the features they came from for monitoring and explanations."""
        features = build(query, products, dense, self.lexicon)
        if not len(features):
            return np.zeros(0, dtype=np.float32), features
        return self.ranker.run(None, {"features": features})[0].ravel(), features
