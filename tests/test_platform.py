"""The running system: tenancy, search, the stream, containment and money."""

from __future__ import annotations

import asyncio
import json
import time
from uuid import uuid4

import httpx
import numpy as np
import psycopg
import pytest
from pydantic import SecretStr

from ironclad.api.app import create_app
from ironclad.demo.director import to_message
from ironclad.demo.seed import DEMO_PASSWORD
from ironclad.fraud.shield import Shield, release_incident
from ironclad.fraud.simulator import Attack, attack_events
from ironclad.mlops.autopilot import trusted_clicks
from ironclad.payments.orders import PaymentMismatch, apply_notice, create_order
from ironclad.payments.providers import Notice
from ironclad.search.runtime import SearchModels
from ironclad.stream.bus import RedisBus
from ironclad.stream.schema import Event
from ironclad.stream.worker import Worker

pytestmark = pytest.mark.integration


@pytest.fixture
async def bus(settings, redis):
    return RedisBus(redis, settings.events_topic, settings.dead_letter_topic)


@pytest.fixture
async def worker(settings, db, redis, bus):
    return Worker(settings, db, redis, bus, Shield(settings.models_dir))


async def drain(worker: Worker) -> None:
    stop = asyncio.Event()
    task = asyncio.create_task(worker.bus.consume("ironclad-worker", worker.handle, stop))
    for _ in range(100):
        await asyncio.sleep(0.05)
        if await worker.bus.lag("ironclad-worker") == 0:
            break
    stop.set()
    await task


async def shops(db) -> list[dict]:
    async with db.public() as connection:
        rows = await connection.execute(
            "SELECT shop_id, min(id) AS product FROM products GROUP BY shop_id ORDER BY shop_id LIMIT 2"
        )
        return await rows.fetchall()


# Tenancy ------------------------------------------------------------------------------------


async def test_one_shop_cannot_touch_another(db):
    mine, theirs = await shops(db)
    order = await create_order(
        db, account="t1", product=theirs["product"], quantity=1, provider="demo", key=uuid4().hex
    )
    async with db.shop(mine["shop_id"]) as connection:
        assert await (await connection.execute("SELECT * FROM orders WHERE id = %s", (order["id"],))).fetchone() is None
        changed = await connection.execute("UPDATE products SET price_cents = 1 WHERE id = %s", (theirs["product"],))
        assert changed.rowcount == 0


async def test_a_shop_cannot_give_its_rows_away(db):
    mine, theirs = await shops(db)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        async with db.shop(mine["shop_id"]) as connection:
            await connection.execute(
                "UPDATE products SET shop_id = %s WHERE id = %s", (theirs["shop_id"], mine["product"])
            )


async def test_the_chosen_shop_does_not_leak_through_the_pool(db):
    mine, _ = await shops(db)
    async with db.shop(mine["shop_id"]) as connection:
        await connection.execute("SELECT 1")
    for _ in range(12):
        async with db.public() as connection:
            row = await (await connection.execute("SELECT current_shop() AS shop")).fetchone()
            assert row["shop"] is None


async def test_the_app_cannot_read_password_hashes(db):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        async with db.public() as connection:
            await connection.execute("SELECT * FROM members")


# HTTP ---------------------------------------------------------------------------------------


async def test_search_ranks_the_obvious_match_first(client):
    reply = (await client.get("/search", params={"q": "slowtide beach towel"})).json()
    assert reply["results"][0]["title"].startswith("Slowtide")
    assert reply["results"][0]["reasons"]


@pytest.mark.parametrize("query", ["'; DROP TABLE products; --", "🙂🙂🙂", "a & | ! ( ) :*", "the of and", "x" * 200])
async def test_strange_searches_are_safe(client, query):
    assert (await client.get("/search", params={"q": query})).status_code == 200


async def test_input_is_validated(client):
    assert (await client.get("/search", params={"q": ""})).status_code == 422
    assert (await client.post("/events", json={"type": "purchase", "product": "x"})).status_code == 422
    assert (await client.post("/events", json={"type": "review", "product": "x"})).status_code == 422
    assert (await client.post("/events", content=b"x" * 300_000)).status_code == 413


async def test_shop_pages_need_a_valid_token(client):
    assert (await client.get("/shop/overview")).status_code == 401
    assert (await client.get("/shop/overview", headers={"authorization": "Bearer nope"})).status_code == 401
    wrong = {"email": "kestrel-outdoor@demo.shop", "password": "wrong"}
    assert (await client.post("/shop/login", json=wrong)).status_code == 401


async def test_a_shop_can_sign_in_and_hide_a_product(client):
    form = {"email": "kestrel-outdoor@demo.shop", "password": DEMO_PASSWORD}
    token = (await client.post("/shop/login", json=form)).json()["token"]
    headers = {"authorization": f"Bearer {token}"}
    view = (await client.get("/shop/overview", headers=headers)).json()
    product = view["products"][0]["id"]
    assert view["shop"] == "Kestrel Outdoor"
    changed = await client.patch(f"/shop/products/{product}", json={"active": False}, headers=headers)
    assert changed.json()["active"] is False
    assert (await client.get(f"/products/{product}")).status_code == 404
    await client.patch(f"/shop/products/{product}", json={"active": True}, headers=headers)
    other = (await client.get("/search", params={"q": "skirt"})).json()["results"][0]["id"]
    assert (await client.patch(f"/shop/products/{other}", json={"price_cents": 1}, headers=headers)).status_code == 404


async def test_login_is_rate_limited(client):
    form = {"email": "nobody@demo.shop", "password": "x"}
    codes = [(await client.post("/shop/login", json=form)).status_code for _ in range(14)]
    assert codes[0] == 401
    assert codes[-1] == 429


# Stream -------------------------------------------------------------------------------------


async def test_clicks_change_recommendations(client, worker):
    before = (await client.get("/recommendations")).json()
    assert before["personal"] is False
    product = (await client.get("/search", params={"q": "milo boots for dogs", "limit": 3})).json()["results"][1]["id"]
    assert (await client.post("/events", json={"type": "click", "product": product})).status_code == 202
    await drain(worker)
    after = (await client.get("/recommendations")).json()
    assert after["personal"] is True
    assert product not in [r["id"] for r in after["results"]]
    assert sum("dog" in r["title"].lower() for r in after["results"]) >= 3


async def test_a_repeated_event_counts_once_and_a_bad_one_is_set_aside(db, worker, bus, redis, settings):
    product = (await shops(db))[0]["product"]
    event = Event(type="click", account=f"dup-{uuid4().hex}", product=product)
    message = (event.account, event.model_dump_json().encode())
    await bus.publish([message, message, ("bad", b"{not json")])
    await drain(worker)
    async with db.public() as connection:
        row = await (
            await connection.execute("SELECT count(*) AS n FROM events WHERE account = %s", (event.account,))
        ).fetchone()
    assert row["n"] == 1
    assert await redis.xlen(settings.dead_letter_topic) == 1


async def test_an_attack_is_contained_and_the_ranking_recovers(client, db, worker, bus):
    query = "skirt"
    start = (await client.get("/board", params={"q": query})).json()
    target = start["protected"][9]["id"]
    # The same events the demo sends, without waiting for the clock.
    rows = attack_events(np.random.default_rng(5), Attack("burst", 0, 40, 0, 20), np.array([1.0]), 0)
    base = time.time() - 70
    await bus.publish([to_message(r, [target], "xfeedbeef", base) for r in rows])
    await drain(worker)
    changes = await worker.protect()
    assert changes[0]["kind"] == "incident_opened"
    board = (await client.get("/board", params={"q": query})).json()
    assert board["raw_position"][target] == 1
    assert board["trusted_position"][target] >= 8
    case = (await client.get("/incidents")).json()[0]
    assert target in case["products"]
    assert case["accounts"] >= 38
    detail = (await client.get(f"/incidents/{case['id']}")).json()
    assert json.loads(json.dumps(detail["events"]))
    assert await worker.protect() == []  # a second look changes nothing

    # A person overrules the shield, and it stays overruled.
    assert release_incident(worker.settings.database_url, case["id"]) == case["accounts"]
    assert await worker.protect() == []
    board = (await client.get("/board", params={"q": query})).json()
    assert board["raw_position"][target] == board["trusted_position"][target]


async def test_the_ranker_learns_only_from_trusted_clicks(db, settings, client):
    models = SearchModels(settings.models_dir)
    before = len(trusted_clicks(settings, models)[3])
    results = (await client.get("/search", params={"q": "picture frame", "limit": 5})).json()["results"]
    shown = [r["id"] for r in results]
    async with db.public() as connection:
        for account, trust in (("good-1", 1), ("bad-1", 0)):
            await connection.execute("INSERT INTO accounts (id, trust) VALUES (%s, %s)", (account, trust))
            await connection.execute(
                "INSERT INTO searches (session, account, query, products) VALUES (%s, %s, 'picture frame', %s)",
                (account, account, shown),
            )
            await connection.execute(
                """INSERT INTO events (id, ts, type, account, product)
                   VALUES (%s, now() + interval '1 second', 'click', %s, %s)""",
                (uuid4(), account, shown[3]),
            )
    _, grades, weights, groups = trusted_clicks(settings, models)
    assert len(groups) == before + 1
    assert groups[0] == 5
    assert grades[:5].tolist() == [0, 0, 0, 2, 0]
    assert weights[3] > 1  # clicked in fourth place, where fewer people look


async def test_operations_are_closed_outside_the_demo(settings, redis):
    closed = settings.model_copy(update={"demo": False, "ops_key": SecretStr("key-for-tests")})
    app = create_app(closed)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as http,
    ):
        assert (await http.get("/incidents")).status_code == 403
        assert (await http.get("/incidents", headers={"x-ops-key": "wrong"})).status_code == 403
        assert (await http.get("/incidents", headers={"x-ops-key": "key-for-tests"})).status_code == 200
        assert (await http.post("/demo/reset")).status_code == 404
        assert (await http.get("/payments/providers")).json() == ["payhere", "stripe"]


# Money --------------------------------------------------------------------------------------


async def ledger(db, order) -> dict[str, int]:
    async with db.shop(order["shop_id"]) as connection:
        rows = await connection.execute(
            "SELECT entry, sum(amount_cents)::int AS cents FROM ledger WHERE order_id = %s GROUP BY entry",
            (order["id"],),
        )
        return {r["entry"]: r["cents"] for r in await rows.fetchall()}


async def test_a_payment_is_applied_exactly_once(db):
    product = (await shops(db))[0]["product"]
    order = await create_order(db, account="b1", product=product, quantity=2, provider="demo", key=uuid4().hex)
    paid = Notice("evt-1" + uuid4().hex, str(order["id"]), "paid", order["amount_cents"], order["currency"])
    results = await asyncio.gather(*(apply_notice(db, "demo", paid, 500) for _ in range(8)))
    assert sum(r is not None for r in results) == 1
    books = await ledger(db, order)
    assert sum(books.values()) == 0
    assert books["cash"] == order["amount_cents"]
    assert books["platform_fee"] == -(order["amount_cents"] * 500 // 10_000)


async def test_late_failures_cannot_undo_a_payment_but_refunds_can(db):
    product = (await shops(db))[0]["product"]
    order = await create_order(db, account="b2", product=product, quantity=1, provider="demo", key=uuid4().hex)
    amount, currency, number = order["amount_cents"], order["currency"], str(order["id"])
    assert await apply_notice(db, "demo", Notice(uuid4().hex, number, "paid", amount, currency), 500)
    assert await apply_notice(db, "demo", Notice(uuid4().hex, number, "failed", amount, currency), 500) is None
    assert await apply_notice(db, "demo", Notice(uuid4().hex, number, "refunded", amount, currency), 500)
    assert set((await ledger(db, order)).values()) == {0}


async def test_paying_the_wrong_amount_is_refused(db):
    product = (await shops(db))[0]["product"]
    order = await create_order(db, account="b3", product=product, quantity=1, provider="demo", key=uuid4().hex)
    with pytest.raises(PaymentMismatch):
        await apply_notice(db, "demo", Notice(uuid4().hex, str(order["id"]), "paid", 1, order["currency"]), 500)


async def test_checkout_end_to_end(client):
    product = (await client.get("/search", params={"q": "tables"})).json()["results"][0]["id"]
    headers = {"idempotency-key": uuid4().hex}
    first = (await client.post("/checkout", json={"product": product}, headers=headers)).json()
    again = (await client.post("/checkout", json={"product": product}, headers=headers)).json()
    assert first["order"] == again["order"]
    assert (await client.post("/payments/demo/webhook", content=b"{}")).status_code == 400
    assert (await client.post(f"/demo/pay/{first['order']}")).status_code == 200
    assert (await client.get(f"/orders/{first['order']}")).json()["status"] == "paid"
    client.cookies.clear()
    assert (await client.get(f"/orders/{first['order']}")).status_code == 404
