"""Check the experiment tools against worlds where the right answer is known.

1. Peeking: how often does each method declare a winner when nothing changed?
2. Bots: what happens to a real experiment when fake accounts join it?
3. Replay: does off-policy evaluation recover a policy's true click rate on real logs from
   the Open Bandit Dataset?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ironclad.experiments.ope import snips
from ironclad.experiments.stats import compare, sample_ratio_p


def peeking(worlds: int, users: int, looks: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    stops = np.linspace(users // looks, users, looks).astype(int)
    wrong = {"fixed_horizon_with_peeking": 0, "fixed_horizon_one_look": 0, "always_valid_with_peeking": 0}
    for _ in range(worlds):
        a = rng.binomial(1, 0.05, users).astype(float)
        b = rng.binomial(1, 0.05, users).astype(float)
        fixed = [compare(a[:n], b[:n], always_valid=False).significant for n in stops]
        valid = [compare(a[:n], b[:n], always_valid=True).significant for n in stops]
        wrong["fixed_horizon_with_peeking"] += any(fixed)
        wrong["fixed_horizon_one_look"] += fixed[-1]
        wrong["always_valid_with_peeking"] += any(valid)
    rates = {name: count / worlds for name, count in wrong.items()}
    return {"worlds": worlds, "users_per_arm": users, "looks": looks, "false_win_rate": rates}


def bots(worlds: int, users: int, seed: int = 1) -> dict:
    """The treatment truly lifts purchases from 5% to 6%.

    A ring farms the treated ranking: 6% as many fake accounts as real users, which buy far more
    often in the arm that shows their product. The filter sees only behaviour that does not depend
    on the arm, and it misses 10% of bots and wrongly drops 1% of people.
    """
    rng = np.random.default_rng(seed)
    truth = 0.01
    estimates: dict[str, list[float]] = {"clean": [], "polluted": [], "filtered": []}
    covered = dict.fromkeys(estimates, 0)
    ratio_ok = 0
    for _ in range(worlds):
        arms = []
        for arm, rate in enumerate((0.05, 0.06)):
            n_bots = rng.binomial(users, 0.06)
            people = rng.binomial(1, rate, users).astype(float)
            fake = rng.binomial(1, 0.7 if arm else 0.05, n_bots).astype(float)
            arms.append((people, fake))
        kept = []
        for people, fake in arms:
            kept.append(np.concatenate([people[rng.random(len(people)) > 0.01], fake[rng.random(len(fake)) < 0.10]]))
        views = {
            "clean": (arms[0][0], arms[1][0]),
            "polluted": (np.concatenate(arms[0]), np.concatenate(arms[1])),
            "filtered": tuple(kept),
        }
        ratio_ok += sample_ratio_p([len(kept[0]), len(kept[1])], [1, 1]) > 0.001
        for name, (control, treatment) in views.items():
            effect = compare(control, treatment)
            estimates[name].append(effect.difference)
            covered[name] += effect.low <= truth <= effect.high
    return {
        "worlds": worlds,
        "true_lift": truth,
        "mean_estimate": {k: float(np.mean(v)) for k, v in estimates.items()},
        "interval_contains_truth": {k: v / worlds for k, v in covered.items()},
        "filtered_split_passes_ratio_check": ratio_ok / worlds,
    }


def replay(root: Path) -> dict:
    """Estimate the uniform-random policy from Thompson-sampling logs, then check the real answer."""
    out = {}
    for campaign in ("all", "men", "women"):
        logged = pd.read_csv(root / "bts" / campaign / f"{campaign}.csv")
        actual = pd.read_csv(root / "random" / campaign / f"{campaign}.csv")
        items = len(pd.read_csv(root / "bts" / campaign / "item_context.csv"))
        clicks = logged.click.to_numpy(float)
        estimate = snips(clicks, logged.propensity_score.to_numpy(float), np.full(len(logged), 1 / items))
        out[campaign] = {
            "logged_policy_click_rate": float(clicks.mean()),
            "naive_error": float(clicks.mean() - actual.click.mean()),
            "estimated_random_policy": estimate.value,
            "ci95": [estimate.low, estimate.high],
            "true_random_policy": float(actual.click.mean()),
            "true_inside_interval": bool(estimate.low <= actual.click.mean() <= estimate.high),
            "effective_samples": round(estimate.effective_samples),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bandit", type=Path, default=Path("data/raw/open_bandit"))
    parser.add_argument("--out", type=Path, default=Path("reports/experiment_validation.json"))
    parser.add_argument("--worlds", type=int, default=2000)
    args = parser.parse_args()
    report = {
        "peeking": peeking(args.worlds, users=10_000, looks=20),
        "bot_pollution": bots(args.worlds, users=20_000),
        "off_policy_replay": replay(args.bandit),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
