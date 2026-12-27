"""What shoppers use: search, products, recommendations, events and checkout."""

from __future__ import annotations

import asyncio
import json
import secrets
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from ironclad.api.deps import App, Shopper, limit
from ironclad.api.state import State
from ironclad.experiments.assign import assign
from ironclad.payments.orders import PaymentMismatch, apply_notice, create_order
from ironclad.payments.providers import Order, SignatureError
from ironclad.recs.recommend import choose
from ironclad.recs.session import SessionStore
from ironclad.search.service import Hit, reasons
from ironclad.stream.schema import Event

router = APIRouter(tags=["store"])
RANKING_EXPERIMENT = "trusted-ranking"
_rng = np.random.default_rng()


def card(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "brand": row["brand"],
        "color": row["color"],
        "shop": row["shop"],
        "price_cents": row["price_cents"],
        "currency": row["currency"].strip(),
        "rating": round(row["trusted_rating"], 2),
        "reviews": row["trusted_reviews"],
    }


def present(hit: Hit) -> dict[str, Any]:
    return {
        **card(hit.row),
        "reasons": reasons(hit),
        "found_by": hit.sources,
        "relevance": round(hit.relevance, 3),
        "score": round(hit.trusted_score, 3),
    }


async def record_search(state: State, visitor: Any, query: str, variant: str, hits: list[Hit]) -> None:
    async with state.db.public() as connection:
        await connection.execute(
            "INSERT INTO searches (session, account, query, variant, products) VALUES (%s, %s, %s, %s, %s)",
            (visitor.session, visitor.id, query, variant, [h.row["id"] for h in hits]),
        )
        if variant:
            await connection.execute(
                "INSERT INTO exposures (experiment, account, variant) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (RANKING_EXPERIMENT, visitor.id, variant),
            )
    if hits:
        await state.log_features(np.stack([h.features for h in hits]))


@router.get("/search", dependencies=[Depends(limit("search", 20, 60))])
async def search(
    state: App,
    visitor: Shopper,
    background: BackgroundTasks,
    q: Annotated[str, Query(min_length=1, max_length=200)],
    size: Annotated[int, Query(alias="limit", ge=1, le=50)] = 20,
) -> dict[str, Any]:
    """Hybrid search. Results already ignore what untrusted accounts did."""
    hits, timing = await state.search.search(q, limit=0)
    variant = await ranking_variant(state, visitor.id)
    if variant == "relevance":
        hits.sort(key=lambda h: -h.relevance)
    hits = hits[:size]
    background.add_task(record_search, state, visitor, q, variant, hits)
    return {
        "query": q,
        "results": [present(h) for h in hits],
        "variant": variant,
        "ranker": state.ranker_version,
        "timing": {k: round(v, 1) for k, v in timing.items()},
    }


async def ranking_variant(state: State, account: str) -> str:
    cached = await state.redis.get("experiment:" + RANKING_EXPERIMENT)
    if cached is None:
        async with state.db.public() as connection:
            row = await (
                await connection.execute(
                    "SELECT weights FROM experiments WHERE key = %s AND active", (RANKING_EXPERIMENT,)
                )
            ).fetchone()
        weights = row["weights"] if row else {}
        await state.redis.set("experiment:" + RANKING_EXPERIMENT, json.dumps(weights), ex=30)
    else:
        weights = json.loads(cached)
    return assign(RANKING_EXPERIMENT, account, weights) if weights else ""


@router.get("/products/{product_id}")
async def product(state: App, product_id: str) -> dict[str, Any]:
    rows = await state.search.fetch([product_id])
    if not rows:
        raise HTTPException(404, "This product is not available.")
    vector = np.fromstring(rows[0]["embedding"][1:-1], sep=",", dtype=np.float32)
    similar = await state.search.fetch(await state.search.nearest(vector, 6, [product_id]))
    return {**card(rows[0]), "bullets": rows[0]["bullets"], "similar": [card(r) for r in similar]}


@router.get("/recommendations", dependencies=[Depends(limit("recs", 20, 60))])
async def recommendations(
    state: App, visitor: Shopper, size: Annotated[int, Query(alias="limit", ge=1, le=24)] = 8
) -> dict[str, Any]:
    """Changes with every click. New visitors see what trusted shoppers like."""
    vector, seen = await SessionStore(state.redis).read(visitor.session)
    if vector is None:
        async with state.db.public() as connection:
            rows = await connection.execute(
                """SELECT product FROM product_stats WHERE trusted_reviews >= 3
                   ORDER BY trusted_rating + 0.15 * ln(1 + trusted_demand) DESC LIMIT %s""",
                (size,),
            )
            ids = [row["product"] for row in await rows.fetchall()]
        return {"personal": False, "results": [card(r) for r in await state.search.fetch(ids)]}
    found = await state.search.fetch(await state.search.nearest(vector, max(40, size * 4), seen))
    if not found:
        return {"personal": True, "results": []}
    items = np.stack([np.fromstring(r["embedding"][1:-1], sep=",", dtype=np.float32) for r in found])
    slots = choose(
        [r["id"] for r in found], items @ vector,
        np.array([r["trusted_rating"] for r in found]), np.array([r["trusted_demand"] for r in found]), size, _rng,
    )  # fmt: skip
    async with state.db.public() as connection, connection.cursor() as cursor:
        await cursor.executemany(
            "INSERT INTO impressions (session, product, slot, propensity, explored) VALUES (%s, %s, %s, %s, %s)",
            [(visitor.session, s.product, i, s.propensity, s.explored) for i, s in enumerate(slots)],
        )
    by_id = {r["id"]: r for r in found}
    return {"personal": True, "results": [{**card(by_id[s.product]), "explored": s.explored} for s in slots]}


class Action(BaseModel):
    type: Literal["view", "click", "review"]
    product: str = Field(min_length=1, max_length=40)
    rating: int | None = Field(default=None, ge=1, le=5)


@router.post("/events", status_code=202, dependencies=[Depends(limit("events", 10, 40))])
async def record(state: App, visitor: Shopper, action: Action) -> dict[str, str]:
    """Accept one action. Identity, network and account age come from the server, never the caller."""
    async with state.db.public() as connection:
        row = await (
            await connection.execute(
                "SELECT extract(epoch FROM now() - first_seen)::float8 / 86400 AS age FROM accounts WHERE id = %s",
                (visitor.id,),
            )
        ).fetchone()
    try:
        event = Event(
            type=action.type, account=visitor.id, session=visitor.session, product=action.product,
            rating=action.rating, device=visitor.id, network=visitor.network, age_days=max(row["age"], 0) if row else 0,
        )  # fmt: skip
    except ValueError as error:
        raise HTTPException(422, "A review needs a rating, and nothing else may carry one.") from error
    await state.bus.publish([(event.account, event.model_dump_json().encode())])
    return {"id": str(event.id)}


class CheckoutRequest(BaseModel):
    product: str = Field(min_length=1, max_length=40)
    quantity: int = Field(default=1, ge=1, le=20)
    provider: str = Field(default="demo", max_length=20)


@router.get("/payments/providers")
async def providers(state: App) -> list[str]:
    return list(state.providers)


@router.post("/checkout", status_code=201, dependencies=[Depends(limit("checkout", 1, 10))])
async def checkout(
    state: App,
    visitor: Shopper,
    request: CheckoutRequest,
    idempotency_key: Annotated[str, Header(min_length=8, max_length=100)],
) -> dict[str, Any]:
    """Start a payment. Sending the same Idempotency-Key again returns the same order."""
    provider = state.providers.get(request.provider)
    if provider is None:
        raise HTTPException(400, f"Payment provider '{request.provider}' is not set up.")
    try:
        order = await create_order(
            state.db, account=visitor.id, product=request.product, quantity=request.quantity,
            provider=request.provider, key=f"{visitor.id}:{idempotency_key}",
        )  # fmt: skip
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    if order is None:
        raise HTTPException(404, "This product is not available.")
    target = await provider.checkout(
        Order(str(order["id"]), order["title"], order["amount_cents"], order["currency"].strip())
    )
    return {"order": str(order["id"]), "status": order["status"], "url": target.url, "fields": target.fields}


async def settle(state: State, provider: str, notice: Any) -> None:
    changed = await apply_notice(state.db, provider, notice, state.settings.platform_fee_bps)
    if changed and changed["status"] == "paid":
        event = Event(
            type="purchase", account=changed["account"], session=changed["account"], product=changed["product"],
            device=changed["account"], ts=datetime.now(UTC),
        )  # fmt: skip
        await state.bus.publish([(event.account, event.model_dump_json().encode())])


@router.post("/payments/{provider}/webhook")
async def webhook(state: App, provider: str, request: Request) -> Response:
    """Called by payment providers. Unsigned or altered messages are refused."""
    handler = state.providers.get(provider)
    if handler is None:
        raise HTTPException(404, "Unknown provider.")
    try:
        notice = handler.verify(await request.body(), request.headers)
        if notice is not None:
            await settle(state, provider, notice)
    except SignatureError as error:
        raise HTTPException(400, str(error)) from error
    except PaymentMismatch as error:
        raise HTTPException(409, str(error)) from error
    return Response(status_code=200)


@router.get("/orders/{order_id}")
async def order(state: App, visitor: Shopper, order_id: UUID) -> dict[str, Any]:
    async with state.db.public() as connection:
        found = await (await connection.execute("SELECT order_shop(%s) AS shop", (order_id,))).fetchone()
    if found and found["shop"]:
        async with state.db.shop(found["shop"]) as connection:
            row = await (
                await connection.execute(
                    """SELECT o.id, o.status, o.amount_cents, o.currency, o.quantity, o.provider, o.created_at,
                              o.product, p.title, s.name AS shop
                       FROM orders o JOIN products p ON p.id = o.product JOIN shops s ON s.id = o.shop_id
                       WHERE o.id = %s AND o.account = %s""",
                    (order_id, visitor.id),
                )
            ).fetchone()
        if row:
            return {**row, "currency": row["currency"].strip()}
    raise HTTPException(404, "We could not find this order.")


@router.get("/live")
async def live(state: App, request: Request) -> Response:
    """Server-sent events: shield activity as it happens."""
    from fastapi.responses import StreamingResponse

    from ironclad.demo.director import encode_sse
    from ironclad.stream.worker import CHANNEL

    async def stream() -> Any:
        channel = state.redis.pubsub()
        await channel.subscribe(CHANNEL)
        try:
            yield encode_sse("hello", {"id": secrets.token_hex(4)})
            quiet = 0.0
            while not await request.is_disconnected():
                message = await channel.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if message:
                    payload = json.loads(message["data"])
                    yield encode_sse(payload["kind"], payload)
                    quiet = 0.0
                else:
                    quiet += 1
                    if quiet >= 15:
                        yield b": keep-alive\n\n"
                        quiet = 0.0
                await asyncio.sleep(0)
        finally:
            await channel.unsubscribe()
            await channel.aclose()

    headers = {"cache-control": "no-cache", "x-accel-buffering": "no"}
    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)
