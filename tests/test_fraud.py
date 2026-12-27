import numpy as np
import pandas as pd
import pytest

from ironclad.config import Settings
from ironclad.fraud.rings import extract, peel, rings
from ironclad.fraud.shield import Shield, product_stats
from ironclad.fraud.simulator import COLUMNS, DAY, Attack, attack_events, honest_events, simulate


@pytest.fixture(scope="module")
def shield():
    return Shield(Settings(_env_file=None).models_dir)


def world(seed: int, style: str | None, accounts: int = 1500, products: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    popularity = np.ones(products) / products
    rows = honest_events(rng, accounts, np.full(products, 4.0), popularity, 6 * DAY)
    if style:
        rows += attack_events(rng, Attack(style, 7, 40, 5 * DAY, 60), popularity, accounts)
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values("ts").assign(id="").reset_index(drop=True)
    return frame.assign(account="a" + frame.account.astype(str))


@pytest.mark.parametrize("style", ["burst", "device_farm", "camouflage", "slow_drip"])
def test_every_attack_style_is_contained(shield, style):
    events = world(3, style)
    truth = set(events[events.label == 1].account)
    verdict = shield.inspect(events)
    ring = next(r for r in verdict.rings if 7 in r.products)
    caught = set(ring.accounts)
    assert len(caught & truth) / len(truth) > 0.9
    assert len(caught - truth) <= 2
    assert ring.evidence["five_star_share"] > 0.7


@pytest.mark.parametrize("seed", range(5))
def test_honest_crowds_are_left_alone(shield, seed):
    """Each world contains a flash sale, shared offices and a wave of new customers."""
    assert shield.inspect(world(100 + seed, None)).rings == []


def test_people_cleared_by_hand_stay_cleared(shield):
    events = world(3, "burst")
    fakes = frozenset(events[events.label == 1].account)
    assert shield.inspect(events, exempt=fakes).rings == []


def test_an_empty_window_is_fine(shield):
    assert shield.inspect(pd.DataFrame(columns=[*COLUMNS, "id"])).rings == []


def test_peeling_finds_the_dense_block():
    from scipy import sparse

    rng = np.random.default_rng(0)
    edges = sparse.lil_matrix((200, 100), dtype=np.float32)
    for account in range(200):
        edges[account, rng.integers(100)] = 1
    edges[:20, :5] = 1
    density = peel(edges.tocsr())
    assert density[:20].min() > np.quantile(density[20:], 0.95)


def test_cover_reviews_on_a_bestseller_do_not_make_it_a_target():
    rows = [(float(i), "review", f"honest{i}", "bestseller", 4.0) for i in range(100)]
    rows += [(50 + i / 10, "review", f"fake{i}", "bestseller", 5.0) for i in range(8)]
    rows += [(50 + i / 10, "review", f"fake{i}", "target", 5.0) for i in range(8)]
    events = pd.DataFrame(rows, columns=["ts", "type", "account", "product", "rating"])
    found = rings(events, {f"fake{i}" for i in range(8)})
    assert [targets for _, targets in found] == [["target"]]


def test_two_rings_sharing_cover_products_stay_apart():
    rows = []
    for ring in ("a", "b"):
        for i in range(12):
            rows.append((100.0 + i, "review", f"{ring}{i}", f"target-{ring}", 5.0))
            rows.append((40.0 + i, "review", f"{ring}{i}", "cover", 4.0))
    rows += [(float(i * 5), "review", f"honest{i}", "cover", 4.0) for i in range(30)]
    events = pd.DataFrame(rows, columns=["ts", "type", "account", "product", "rating"])
    found = rings(events, {f"{ring}{i}" for ring in "ab" for i in range(12)})
    assert sorted(targets for _, targets in found) == [["target-a"], ["target-b"]]


def test_one_ring_can_push_two_products():
    rows = [(float(i), "review", f"f{i}", p, 5.0) for i in range(10) for p in ("one", "two")]
    events = pd.DataFrame(rows, columns=["ts", "type", "account", "product", "rating"])
    [(accounts, targets)] = rings(events, {f"f{i}" for i in range(10)})
    assert (len(accounts), sorted(targets)) == (10, ["one", "two"])


def test_statistics_ignore_untrusted_accounts():
    events = pd.DataFrame(
        [(0.0, "review", "a", "p", 3.0), (0.0, "click", "a", "p", None)]
        + [(0.0, "review", f"f{i}", "p", 5.0) for i in range(20)]
        + [(0.0, "click", f"f{i}", "p", None) for i in range(20)],
        columns=["ts", "type", "account", "product", "rating"],
    )
    row = product_stats(events, {f"f{i}" for i in range(20)}, now=0.0).iloc[0]
    assert (row.raw_reviews, row.trusted_reviews) == (21, 1)
    assert row.raw_rating > row.trusted_rating
    assert (row.raw_demand, row.trusted_demand) == (21, 1)


def test_features_are_finite_on_odd_input():
    events = simulate(5, n_accounts=60, n_products=5, days=1)
    assert np.isfinite(extract(events).features).all()
