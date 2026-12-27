"""What shop owners use. Every query runs inside that shop's row-security scope."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ironclad.api.deps import App, Member, limit
from ironclad.api.security import DUMMY_HASH, check_password, issue_token

router = APIRouter(prefix="/shop", tags=["shop"])


class Login(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


@router.post("/login", dependencies=[Depends(limit("login", 0.2, 10))])
async def login(state: App, form: Login) -> dict[str, str]:
    async with state.db.public() as connection:
        row = await (await connection.execute("SELECT * FROM login_lookup(%s)", (form.email,))).fetchone()
    stored = row["password_hash"] if row else DUMMY_HASH
    valid = await asyncio.to_thread(check_password, form.password, stored)
    if row is None or not valid:
        raise HTTPException(401, "The email or password is wrong.")
    secret = state.settings.jwt_secret.get_secret_value()
    token = issue_token(secret, str(row["member_id"]), str(row["shop_id"]), row["shop_name"])
    return {"token": token, "shop": row["shop_name"]}


@router.get("/overview")
async def overview(state: App, member: Member) -> dict[str, Any]:
    async with state.db.shop(member["shop"]) as connection:
        totals = await (
            await connection.execute(
                """SELECT count(*) FILTER (WHERE status = 'paid') AS paid_orders,
                          coalesce(sum(amount_cents) FILTER (WHERE status = 'paid'), 0) AS sales_cents,
                          count(*) FILTER (WHERE status = 'pending') AS pending_orders FROM orders"""
            )
        ).fetchone()
        balance = await (
            await connection.execute(
                "SELECT coalesce(-sum(amount_cents), 0) AS cents FROM ledger WHERE entry = 'shop_payable'"
            )
        ).fetchone()
        rows = await connection.execute(
            """SELECT p.id, p.title, p.price_cents, p.currency, p.active,
                      coalesce(t.raw_rating, 0) AS raw_rating, coalesce(t.trusted_rating, 0) AS trusted_rating,
                      coalesce(t.raw_reviews, 0) AS raw_reviews, coalesce(t.trusted_reviews, 0) AS trusted_reviews,
                      coalesce(t.trusted_demand, 0) AS demand
               FROM products p LEFT JOIN product_stats t ON t.product = p.id
               WHERE p.shop_id = current_shop() ORDER BY demand DESC, p.id LIMIT 12"""
        )
        products = await rows.fetchall()
        count = await (
            await connection.execute("SELECT count(*) AS n FROM products WHERE shop_id = current_shop()")
        ).fetchone()
    return {
        "shop": member["name"], **(totals or {}), "payable_cents": balance["cents"] if balance else 0,
        "product_count": count["n"] if count else 0, "products": products,
    }  # fmt: skip


@router.get("/orders")
async def orders(state: App, member: Member, limit: Annotated[int, Query(ge=1, le=100)] = 25) -> list[dict[str, Any]]:
    async with state.db.shop(member["shop"]) as connection:
        rows = await connection.execute(
            """SELECT o.id, o.created_at, o.status, o.amount_cents, o.currency, o.quantity, o.provider, p.title
               FROM orders o JOIN products p ON p.id = o.product ORDER BY o.created_at DESC LIMIT %s""",
            (limit,),
        )
        return await rows.fetchall()


class ProductChange(BaseModel):
    price_cents: int | None = Field(default=None, gt=0, le=100_000_000)
    active: bool | None = None


@router.patch("/products/{product_id}")
async def change_product(state: App, member: Member, product_id: str, change: ProductChange) -> dict[str, Any]:
    async with state.db.shop(member["shop"]) as connection:
        row = await (
            await connection.execute(
                """UPDATE products SET price_cents = coalesce(%s, price_cents), active = coalesce(%s, active),
                          updated_at = now()
                   WHERE id = %s AND shop_id = current_shop() RETURNING id, price_cents, active""",
                (change.price_cents, change.active, product_id),
            )
        ).fetchone()
    if row is None:
        raise HTTPException(404, "This product is not in your shop.")
    return row
