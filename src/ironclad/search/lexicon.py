"""Corpus statistics that travel with the model.

The reranker's keyword features must mean the same thing online and offline. Elasticsearch finds
candidates, but its scores depend on its own analyser and on whichever documents are indexed, so
they are never fed to the model. Both sides compute BM25 here, from the statistics saved at
training time.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

K1, B = 1.2, 0.75


@dataclass(frozen=True)
class Lexicon:
    idf: dict[str, float]
    default_idf: float
    mean_length: float
    mean_title_length: float

    @classmethod
    def build(cls, bodies: Sequence[Sequence[str]], titles: Sequence[Sequence[str]], min_df: int = 1) -> Lexicon:
        df: Counter[str] = Counter()
        for tokens in bodies:
            df.update(set(tokens))
        n = len(bodies)

        def idf(count: float) -> float:
            return float(np.log(1 + (n - count + 0.5) / (count + 0.5)))

        return cls(
            idf={term: round(idf(count), 4) for term, count in df.items() if count >= min_df},
            default_idf=round(idf(min_df - 1), 4),
            mean_length=float(np.mean([len(t) for t in bodies])),
            mean_title_length=float(np.mean([len(t) for t in titles])),
        )

    def weight(self, term: str) -> float:
        return self.idf.get(term, self.default_idf)

    def bm25(self, query: Sequence[str], counts: Counter[str], length: int, title: bool = False) -> float:
        mean = self.mean_title_length if title else self.mean_length
        norm = K1 * (1 - B + B * length / mean)
        return sum(
            self.weight(t) * counts[t] * (K1 + 1) / (counts[t] + norm) for t in dict.fromkeys(query) if t in counts
        )

    def save(self, path: Path) -> None:
        payload = json.dumps(self.__dict__, sort_keys=True, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(payload, mtime=0))

    @classmethod
    def load(cls, path: Path) -> Lexicon:
        return cls(**json.loads(gzip.decompress(path.read_bytes())))
