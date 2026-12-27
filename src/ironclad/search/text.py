"""Text features shared by training and serving.

Training and serving must tokenise identically, or the model silently degrades in production.
Both import this module, and ``tests/test_text.py`` pins its output.
"""

from __future__ import annotations

import itertools
import re
import zlib
from collections.abc import Iterable
from functools import lru_cache

import numpy as np

HASH_BUCKETS = 2**18  # bucket 0 is padding
MAX_WORDS_QUERY = 16
MAX_WORDS_DOC = 48

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    ]
)


def words(text: str | None, limit: int | None = None) -> list[str]:
    """Lower-cased alphanumeric tokens. Decimals such as ``2.5`` stay whole."""
    if not text:
        return []
    found = _TOKEN.findall(text.lower())
    return found if limit is None else found[:limit]


def stem(word: str) -> str:
    """A light plural stemmer. Aggressive stemming hurts brand and model names."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def terms(text: str | None) -> list[str]:
    """Stemmed content terms used for keyword matching."""
    return [stem(w) for w in words(text) if w not in _STOP]


def _bucket(feature: str) -> int:
    return 1 + zlib.crc32(feature.encode()) % (HASH_BUCKETS - 1)


@lru_cache(maxsize=1_000_000)
def _word_ids(word: str) -> tuple[int, ...]:
    """A word contributes itself plus its character trigrams, so typos stay close."""
    ids = [_bucket("w:" + stem(word))]
    if len(word) > 3 and not word.isdigit():
        padded = f"#{word}#"
        ids += [_bucket("t:" + padded[i : i + 3]) for i in range(len(padded) - 2)]
    return tuple(ids)


def encode(text: str, max_words: int) -> list[int]:
    """Hashed ids for words, character trigrams and word bigrams."""
    tokens = [w for w in words(text) if w not in _STOP][:max_words]
    ids: list[int] = []
    for word in tokens:
        ids.extend(_word_ids(word))
    for left, right in itertools.pairwise(tokens):
        ids.append(_bucket(f"b:{stem(left)}_{stem(right)}"))
    return ids or [0]


def product_text(title: str | None, brand: str | None, color: str | None, bullets: str | None) -> str:
    return " ".join(part for part in (brand, title, color, bullets) if part)


def pad(batch: Iterable[list[int]]) -> np.ndarray:
    """Right-pad id lists with 0 into an int64 matrix."""
    rows = list(batch)
    width = max((len(r) for r in rows), default=1)
    out = np.zeros((len(rows), width), dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out
