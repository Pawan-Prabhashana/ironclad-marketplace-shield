"""Buttons for the live demonstration. Not mounted when IRONCLAD_DEMO is false."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel, Field

from ironclad.api.deps import App, Shopper, limit
from ironclad.api.store import settle
from ironclad.payments.providers import Demo, Notice
from ironclad.search.service import FULL_REPUTATION

router = APIRouter(prefix="/demo", tags=["demo"])


class AttackRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    style: Literal["burst", "device_farm", "camouflage", "slow_drip"] = "burst"
    accounts: int = Field(default=45, ge=10, le=80)
    seconds: float = Field(default=20, ge=5, le=120)


@router.post("/attack", status_code=202, dependencies=[Depends(limit("attack", 0.2, 5))])
async def attack(state: App, request: AttackRequest) -> dict[str, Any]:
    """Send a ring of fake accounts to promote a mediocre result of this search."""
    if len(state.director.tasks) >= 3:
        raise HTTPException(429, "Three attacks are already running. Wait for one to finish.")
    hits, _ = await state.search.search(request.query, limit=0)
    if len(hits) < 12:
        raise HTTPException(404, "This search has too few results to attack. Try a broader one.")
    # Relevant enough to be believable, but well below the top.
    best = max(h.relevance for h in hits)
    believable = [h for h in hits[7:25] if best - h.relevance <= FULL_REPUTATION]
    target = believable[-1] if believable else max(hits[5:15], key=lambda h: h.relevance)
    plan = await state.director.attack(target.row["id"], request.style, request.accounts, request.seconds)
    await state.redis.set(f"attack:{plan['run']}", target.row["id"], ex=86_400)
    return {**plan, "title": target.row["title"], "position": hits.index(target) + 1}


@router.get("/attack/{run}")
async def attack_progress(state: App, run: Annotated[str, Path(pattern=r"^[0-9a-f]{8}$")]) -> list[dict[str, Any]]:
    """Every account in one staged attack, and whether the shield has caught it yet."""
    stored: Any = await state.redis.get(f"attack:{run}")
    target = stored.decode() if stored else ""
    async with state.db.public() as connection:
        rows = await connection.execute(
            """SELECT e.account, min(e.network) AS network,
                      extract(epoch FROM min(e.ts))::float8 AS arrived,
                      bool_or(e.type = 'review') AS reviewed, a.trust <= 0 AS contained
               FROM events e JOIN accounts a ON a.id = e.account
               WHERE e.account LIKE %s AND e.product = %s GROUP BY e.account, a.trust ORDER BY arrived""",
            (f"x{run}-%", target),
        )
        return await rows.fetchall()


@router.post("/reset", dependencies=[Depends(limit("reset", 0.1, 3))])
async def reset(state: App) -> dict[str, str]:
    await state.director.reset(state.settings.admin_database_url)
    return {"status": "clean"}


@router.post("/pay/{order_id}")
async def pay(state: App, visitor: Shopper, order_id: UUID, outcome: Literal["paid", "failed"] = "paid") -> dict:
    """Plays the payment provider: signs a webhook for this visitor's own demo order."""
    provider = state.providers["demo"]
    assert isinstance(provider, Demo)
    async with state.db.public() as connection:
        found = await (await connection.execute("SELECT order_shop(%s) AS shop", (order_id,))).fetchone()
    if not found or not found["shop"]:
        raise HTTPException(404, "We could not find this order.")
    async with state.db.shop(found["shop"]) as connection:
        order = await (
            await connection.execute(
                "SELECT amount_cents, currency FROM orders WHERE id = %s AND account = %s AND provider = 'demo'",
                (order_id, visitor.id),
            )
        ).fetchone()
    if order is None:
        raise HTTPException(404, "We could not find this order.")
    notice = Notice(uuid4().hex, str(order_id), outcome, order["amount_cents"], order["currency"].strip())
    body = json.dumps(asdict(notice)).encode()
    await settle(state, "demo", provider.verify(body, {"x-demo-signature": provider.sign(body)}))
    return {"status": outcome}
