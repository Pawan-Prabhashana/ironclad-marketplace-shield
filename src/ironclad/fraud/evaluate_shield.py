"""Test the whole shield, not only its classifier: scoring, grouping and sweeping up accomplices.

Every world is new to the model. Honest worlds have no attack at all, so any incident there is a
false alarm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ironclad.fraud.shield import Shield
from ironclad.fraud.simulator import COLUMNS, DAY, STYLES, attack_events, honest_events, random_attack


def world(seed: int, style: str | None) -> tuple[pd.DataFrame, int]:
    """A week with 1,000 to 4,000 honest accounts and at most one ring. Returns events and target."""
    rng = np.random.default_rng(seed)
    n_accounts, n_products = int(rng.integers(1000, 4000)), int(rng.integers(200, 2000))
    popularity = rng.pareto(1.1, n_products) + 0.05
    popularity /= popularity.sum()
    quality = rng.normal(3.95, 0.45, n_products).clip(1.8, 4.9)
    rows = honest_events(rng, n_accounts, quality, popularity, 7 * DAY)
    target = -1
    if style:
        attack = random_attack(rng, style, n_products, 7 * DAY)
        rows += attack_events(rng, attack, popularity, n_accounts)
        target = attack.product
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values("ts").reset_index(drop=True)
    return frame.assign(account="a" + frame.account.astype(str)), target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--worlds", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path("reports/containment.json"))
    args = parser.parse_args()
    shield = Shield(args.models)
    styles = {}
    for number, style in enumerate(STYLES):
        found, caught, swept = [], [], 0
        for i in range(args.worlds):
            events, target = world(1_000_000 * (number + 1) + i, style)
            fake = set(events[events.label == 1].account)
            rings = shield.inspect(events).rings
            hits = {a for ring in rings for a in ring.accounts}
            found.append(any(target in ring.products for ring in rings))
            caught.append(len(hits & fake) / len(fake))
            swept += len(hits - fake)
        styles[style] = {
            "rings_found": float(np.mean(found)),
            "accounts_contained": float(np.mean(caught)),
            "honest_accounts_swept_in": swept,
        }
        print(style, styles[style], flush=True)
    alarms = honest = 0
    for i in range(args.worlds):
        events, _ = world(9_000_000 + i, None)
        honest += events.account.nunique()
        alarms += len(shield.inspect(events).rings)
    report = {
        "data": "simulated marketplace weeks that the model never saw",
        "worlds_per_style": args.worlds,
        "styles": styles,
        "no_attack": {"worlds": args.worlds, "honest_accounts": honest, "false_incidents": alarms},
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["no_attack"]))


if __name__ == "__main__":
    main()
