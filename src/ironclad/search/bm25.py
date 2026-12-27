"""BM25 search over a whole catalogue, for offline retrieval experiments."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse

from ironclad.search.text import terms


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        vocab: dict[str, int] = {}
        rows, cols, freqs = [], [], []
        lengths = np.zeros(len(texts), dtype=np.float32)
        for doc, text in enumerate(texts):
            tokens = terms(text)
            lengths[doc] = len(tokens)
            for term, count in Counter(tokens).items():
                rows.append(doc)
                cols.append(vocab.setdefault(term, len(vocab)))
                freqs.append(count)
        n_docs, n_terms = len(texts), len(vocab)
        tf = np.asarray(freqs, dtype=np.float32)
        row = np.asarray(rows, dtype=np.int32)
        col = np.asarray(cols, dtype=np.int32)
        df = np.bincount(col, minlength=n_terms)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1e-6))
        weight = self.idf[col] * tf * (k1 + 1) / (tf + norm[row])
        self.vocab = vocab
        self.by_term = sparse.csc_matrix((weight, (row, col)), shape=(n_docs, n_terms))

    def term_ids(self, query: str) -> list[int]:
        return [self.vocab[t] for t in dict.fromkeys(terms(query)) if t in self.vocab]

    def scores(self, query: str) -> np.ndarray:
        """Scores against every document."""
        out = np.zeros(self.by_term.shape[0], dtype=np.float32)
        m = self.by_term
        for t in self.term_ids(query):
            start, end = m.indptr[t], m.indptr[t + 1]
            out[m.indices[start:end]] += m.data[start:end]
        return out
