"""A marketplace simulator with honest crowds and several styles of attack.

No public dataset records coordinated attacks together with clicks, devices and timing, so the
live detector is trained here. Honest behaviour includes the cases that fool simple rules: flash
sales where hundreds of strangers review one product at once, offices sharing one network, and
waves of new customers after an advert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOUR = 3600.0
DAY = 24 * HOUR
STYLES = ("burst", "device_farm", "camouflage", "slow_drip")
COLUMNS = ["ts", "type", "account", "product", "rating", "device", "network", "age_days", "label"]


@dataclass(frozen=True)
class Attack:
    """``size`` accounts promote ``product`` over ``duration`` seconds."""

    style: str
    product: int
    size: int
    start: float
    duration: float


def random_attack(rng: np.random.Generator, style: str, n_products: int, span: float) -> Attack:
    if style == "slow_drip":
        duration = rng.uniform(1.0, 4.0) * DAY
    else:
        duration = float(np.exp(rng.uniform(np.log(30), np.log(6 * HOUR))))
    start = rng.uniform(0, max(span - duration, 1))
    return Attack(style, int(rng.integers(n_products)), int(rng.integers(15, 90)), start, duration)


def attack_events(rng: np.random.Generator, attack: Attack, popularity: np.ndarray, first: int) -> list[tuple]:
    """Events for one ring. Account ids start at ``first``."""
    rows: list[tuple] = []
    ring = f"r{first}"
    shared_network = f"n-{ring}"
    for i in range(attack.size):
        account = first + i
        aged = attack.style in ("slow_drip", "camouflage")
        age = rng.gamma(2, 60) if aged else rng.exponential(1.5)
        device = f"d-{ring}-{i % max(attack.size // 8, 1)}" if attack.style == "device_farm" else f"d-{ring}-{i}"
        spread = {"burst": 3, "device_farm": 2, "camouflage": 12, "slow_drip": 15}[attack.style]
        network = f"{shared_network}-{rng.integers(spread)}"
        ts = attack.start + rng.uniform(0, attack.duration)
        clicks = int(rng.integers(1, 5))
        for c in range(clicks):
            rows.append((ts + c * rng.uniform(1, 8), "click", account, attack.product, np.nan, device, network, age, 1))
        if rng.random() < 0.35:
            rows.append((ts + 20, "purchase", account, attack.product, np.nan, device, network, age, 1))
        rating = 5.0 if rng.random() < 0.93 else 4.0
        rows.append((ts + rng.uniform(5, 40), "review", account, attack.product, rating, device, network, age, 1))
        if attack.style in ("camouflage", "slow_drip"):
            for product in rng.choice(len(popularity), size=rng.integers(2, 7), p=popularity):
                when = attack.start + rng.uniform(-1, 1) * DAY
                rows.append((when, "click", account, product, np.nan, device, network, age, 1))
                if rng.random() < 0.6:
                    stars = float(rng.choice([3, 4, 5], p=[0.2, 0.4, 0.4]))
                    rows.append((when + 60, "review", account, product, stars, device, network, age, 1))
    return rows


def honest_events(
    rng: np.random.Generator, n_accounts: int, quality: np.ndarray, popularity: np.ndarray, span: float
) -> list[tuple]:
    rows: list[tuple] = []
    n_products = len(quality)
    offices = max(n_accounts // 60, 1)
    sale_product = int(rng.integers(n_products))
    sale_start = rng.uniform(0, span * 0.8)
    advert_start = rng.uniform(0, span * 0.8)
    for account in range(n_accounts):
        age = rng.gamma(1.6, 150)
        start_window, width = 0.0, span
        in_sale = rng.random() < 0.10
        from_advert = rng.random() < 0.08
        if from_advert:
            age, start_window, width = rng.exponential(1.0), advert_start, 0.2 * span
        network = f"office-{rng.integers(offices)}" if rng.random() < 0.25 else f"home-{account}"
        device = f"h-{account}" if rng.random() > 0.04 else f"family-{account // 3}"
        products = list(rng.choice(n_products, size=1 + rng.poisson(3), p=popularity))
        moments = list(start_window + rng.uniform(0, width, len(products)))
        if in_sale:
            products.append(sale_product)
            moments.append(sale_start + rng.exponential(1.5 * HOUR))
        for product, ts in zip(products, moments, strict=True):
            for c in range(1 + rng.poisson(0.8)):
                rows.append((ts + c * rng.exponential(40), "click", account, product, np.nan, device, network, age, 0))
            if rng.random() < (0.55 if product == sale_product else 0.25):
                bought = ts + rng.exponential(300)
                rows.append((bought, "purchase", account, product, np.nan, device, network, age, 0))
                if rng.random() < 0.45:
                    stars = float(np.clip(np.round(rng.normal(quality[product], 0.9)), 1, 5))
                    delay = rng.exponential(0.5 * DAY) if product != sale_product else rng.exponential(2 * HOUR)
                    rows.append((bought + delay, "review", account, product, stars, device, network, age, 0))
            elif rng.random() < 0.05:
                stars = float(np.clip(np.round(rng.normal(quality[product], 1.1)), 1, 5))
                rows.append((ts + 120, "review", account, product, stars, device, network, age, 0))
    return rows


def simulate(
    seed: int, styles: tuple[str, ...] = STYLES, n_accounts: int = 1500, n_products: int = 300, days: float = 7
) -> pd.DataFrame:
    """One marketplace week. ``label`` is 1 for accounts that belong to an attack."""
    rng = np.random.default_rng(seed)
    span = days * DAY
    popularity = rng.zipf(1.6, n_products).clip(max=400).astype(float)
    popularity /= popularity.sum()
    quality = rng.normal(3.9, 0.5, n_products).clip(1.5, 4.9)
    rows = honest_events(rng, n_accounts, quality, popularity, span)
    first = n_accounts
    for _ in range(int(rng.integers(1, 4))):
        attack = random_attack(rng, str(rng.choice(styles)), n_products, span)
        rows += attack_events(rng, attack, popularity, first)
        first += attack.size
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values("ts", kind="stable")
    return frame.reset_index(drop=True)
