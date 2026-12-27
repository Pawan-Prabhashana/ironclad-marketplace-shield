"""The live shield: score accounts, contain rings, and keep two sets of product statistics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from ironclad.fraud.rings import FEATURES, extract, rings
from ironclad.search.runtime import session

MIN_RING = 6
PRIOR_REVIEWS = 8.0
LEAD_IN = 1800.0  # seconds
HALF_LIFE = 48 * 3600.0
EVENT_VALUE = {"view": 0.2, "click": 1.0, "purchase": 5.0, "review": 0.0}
COLUMNS = ["id", "ts", "type", "account", "product", "rating", "device", "network", "age_days"]


@dataclass
class Ring:
    key: str
    accounts: list[str]
    products: list[str]
    first_event: datetime
    evidence: dict


@dataclass
class Verdict:
    risk: dict[str, float] = field(default_factory=dict)
    rings: list[Ring] = field(default_factory=list)
    seconds: float = 0.0


class Shield:
    def __init__(self, directory: Path) -> None:
        self.model = session(directory / "shield.onnx")
        meta = json.loads((directory / "shield.json").read_text())
        if meta["features"] != FEATURES:
            raise RuntimeError("shield.onnx was trained on different features. Run `ironclad train shield`.")
        self.threshold = float(meta["threshold"])

    def inspect(self, events: pd.DataFrame, exempt: frozenset[str] = frozenset()) -> Verdict:
        """Find accounts that act together. ``exempt`` accounts were cleared by a person."""
        if events.empty:
            return Verdict()
        started = datetime.now(UTC)
        evidence = extract(events)
        risk = self.model.run(None, {"features": evidence.features})[1][:, 1]
        suspects = set(evidence.accounts[risk > self.threshold]) - exempt
        found = [self._describe(events, set(who), what, risk, evidence.accounts, exempt)
                 for who, what in rings(events, suspects, MIN_RING)]  # fmt: skip
        return Verdict(
            risk=dict(zip(evidence.accounts.tolist(), risk.astype(float).tolist(), strict=True)),
            rings=found,
            seconds=(datetime.now(UTC) - started).total_seconds(),
        )

    @staticmethod
    def _accomplices(events: pd.DataFrame, members: set[str], targets: list[str], since: float) -> set[str]:
        """Accounts that pushed the same products from the ring's own networks or devices.

        A ring's clicks arrive before its reviews. Waiting for each account to review would let
        those clicks count as demand in the meantime.
        """
        mine = events[events.account.isin(members)]
        near = events[events["product"].isin(targets) & (events.ts >= since) & ~events.account.isin(members)]
        joined: set[str] = set()
        for column in ("network", "device"):
            joined |= set(near[near[column].isin(set(mine[column]))].account)
        return joined

    @classmethod
    def _describe(
        cls, events: pd.DataFrame, members: set[str], targets: list[str], risk: np.ndarray, accounts: np.ndarray,
        exempt: frozenset[str],
    ) -> Ring:  # fmt: skip
        mine = events[events.account.isin(members)]
        reviews = mine[mine.type == "review"]
        aimed = reviews[reviews["product"].isin(targets)]
        everyone = events[events.type == "review"].groupby("product").account.nunique()
        counts = aimed.groupby("product").account.nunique()
        started = float(aimed.ts.min())
        # The first clicks come shortly before the first review.
        accomplices = cls._accomplices(events, members, targets, started - LEAD_IN) - exempt
        everyone_in = members | accomplices
        whole = events[events.account.isin(everyone_in)]
        purchases = mine[mine.type == "purchase"]
        bought = set(zip(purchases.account, purchases["product"], strict=True))
        unverified = [pair not in bought for pair in zip(aimed.account, aimed["product"], strict=True)]
        span = float(aimed.ts.max() - started)
        proof = {
            "accounts": len(everyone_in),
            "reviewers": len(members),
            "networks": int(whole.network.nunique()),
            "devices": int(whole.device.nunique()),
            "median_account_age_days": round(float(whole.groupby("account").age_days.first().median()), 1),
            "five_star_share": round(float((aimed.rating == 5).mean()), 3),
            "without_purchase_share": round(float(np.mean(unverified)), 3),
            "reviews_span_seconds": round(span, 1),
            "share_of_target_reviews": {p: round(float(counts[p] / everyone[p]), 3) for p in targets},
            "mean_risk": round(float(risk[np.isin(accounts, list(members))].mean()), 4),
        }
        push = events[events.account.isin(everyone_in) & events["product"].isin(targets)]
        first = float(push[push.ts >= started - LEAD_IN].ts.min())
        key = hashlib.sha256("|".join(sorted(members)[:5]).encode()).hexdigest()[:16]
        return Ring(key, sorted(everyone_in), targets, datetime.fromtimestamp(first, UTC), proof)


def product_stats(events: pd.DataFrame, untrusted: set[str], now: float) -> pd.DataFrame:
    """Rating and demand per product, as reported and with untrusted accounts removed.

    Ratings are pulled towards the marketplace average until a product has enough reviews, so one
    five-star review cannot beat a hundred good ones.
    """
    if events.empty:
        return pd.DataFrame()
    trusted = ~events.account.isin(untrusted).to_numpy()
    review = (events.type == "review").to_numpy()
    rating = events.rating.fillna(0).to_numpy(float)
    prior = float(rating[review & trusted].mean()) if (review & trusted).any() else 4.0
    value = events.type.map(EVENT_VALUE).to_numpy(float) * 0.5 ** (np.maximum(now - events.ts, 0) / HALF_LIFE)
    code, products = pd.factorize(events["product"])
    out: dict[str, np.ndarray] = {"product": np.asarray(products)}
    for name, keep in (("raw", np.ones(len(events), bool)), ("trusted", trusted)):
        n = np.bincount(code, keep & review, minlength=len(products))
        total = np.bincount(code, np.where(keep & review, rating, 0), minlength=len(products))
        out[f"{name}_rating"] = (PRIOR_REVIEWS * prior + total) / (PRIOR_REVIEWS + n)
        out[f"{name}_reviews"] = n.astype(int)
        out[f"{name}_demand"] = np.bincount(code, np.where(keep, value, 0), minlength=len(products))
    return pd.DataFrame(out)


def release_incident(database_url: str, incident: str) -> int:
    """A person decided these accounts are honest. The shield will not flag them again."""
    with psycopg.connect(database_url) as connection:
        row = connection.execute(
            "UPDATE incidents SET status = 'released', updated_at = now() WHERE id = %s RETURNING accounts", (incident,)
        ).fetchone()
        if row is None:
            raise LookupError(f"incident {incident} does not exist")
        connection.execute("UPDATE accounts SET trust = 1, updated_at = now() WHERE id = ANY(%s)", (row[0],))
    return len(row[0])
