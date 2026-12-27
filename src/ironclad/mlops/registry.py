"""Model versions, the promotion gate and rollback.

Files are immutable and addressed by version. Postgres holds which version is live, with a unique
index that makes two live versions impossible. API servers poll that row, check the file's
SHA-256 and swap the model without a restart.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import DictRow, dict_row

NOT_WORSE_THAN = -0.001


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str
    gain: float
    low: float
    high: float


def decide(champion: np.ndarray, challenger: np.ndarray, draws: int = 2000, seed: int = 0) -> Decision:
    """Promote only when the challenger is better on average and confidently not worse.

    Both arrays hold NDCG for the same queries, so the comparison is paired.
    """
    gap = challenger - champion
    gap = gap[~np.isnan(gap)]
    rng = np.random.default_rng(seed)
    means = np.array([gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(draws)])
    low, high = (float(q) for q in np.quantile(means, [0.025, 0.975]))
    gain = float(gap.mean())
    promote = gain > 0 and low > NOT_WORSE_THAN
    verdict = "Promoted" if promote else "Rejected"
    return Decision(promote, f"{verdict}: NDCG {gain:+.4f}, 95% interval {low:+.4f} to {high:+.4f}", gain, low, high)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Registry:
    def __init__(self, url: str, directory: Path) -> None:
        self.url, self.directory = url, directory / "registry"

    def _connect(self) -> psycopg.Connection[DictRow]:
        return psycopg.Connection[DictRow].connect(self.url, row_factory=dict_row)

    def register(self, name: str, source: Path, metrics: dict, stage: str = "candidate", decision: str = "") -> int:
        with self._connect() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
            row = connection.execute(
                "SELECT coalesce(max(version), 0) + 1 AS v FROM model_versions WHERE name = %s", (name,)
            ).fetchone()
            version: int = row["v"] if row else 1
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self.directory / f"{name}-v{version}{source.suffix}"
            shutil.copyfile(source, target)
            connection.execute(
                """INSERT INTO model_versions (name, version, stage, path, sha256, metrics, decision)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (name, version, stage, target.name, digest(target), json.dumps(metrics), decision),
            )
        return version

    def promote(self, name: str, version: int, reason: str) -> None:
        with self._connect() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (name,))
            connection.execute(
                "UPDATE model_versions SET stage = 'retired' WHERE name = %s AND stage = 'live'", (name,)
            )
            changed = connection.execute(
                "UPDATE model_versions SET stage = 'live', decision = %s WHERE name = %s AND version = %s",
                (reason, name, version),
            )
            if changed.rowcount != 1:
                raise LookupError(f"{name} v{version} does not exist")

    def reject(self, name: str, version: int, reason: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE model_versions SET stage = 'rejected', decision = %s WHERE name = %s AND version = %s",
                (reason, name, version),
            )

    def rollback(self, name: str) -> int:
        """Return to the newest retired version older than the live one."""
        with self._connect() as connection:
            row = connection.execute(
                """SELECT version FROM model_versions WHERE name = %s AND stage = 'retired'
                   AND version < (SELECT version FROM model_versions WHERE name = %s AND stage = 'live')
                   ORDER BY version DESC LIMIT 1""",
                (name, name),
            ).fetchone()
        if row is None:
            raise LookupError(f"{name} has no earlier version to return to")
        self.promote(name, row["version"], "Rolled back")
        return row["version"]

    def live(self, name: str) -> tuple[int, Path] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT version, path, sha256 FROM model_versions WHERE name = %s AND stage = 'live'", (name,)
            ).fetchone()
        if row is None:
            return None
        path = self.directory / row["path"]
        if digest(path) != row["sha256"]:
            raise RuntimeError(f"{path} does not match its registered checksum")
        return row["version"], path
