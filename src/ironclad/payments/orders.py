"""Orders and the ledger. The only place money moves."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from ironclad.db.core import Database
from ironclad.payments.providers import Notice

# What each status may become. Late or repeated webhooks that ask for anything else are recorded
# and ignored, so a delayed "failed" can never undo a payment.
NEXT = {
    "pending": {"paid", "failed", "cancelled"},
    "failed": {"paid"},
    "cancelled": {"paid"},
    "paid": {"refunded"},
    "refunded": set(),
}


class PaymentMismatch(ValueError):
    """The provider reported a different amount or currency than the order."""


async def create_order(
    db: Database, *, account: str, product: str, quantity: int, provider: str, key: str
) -> dict[str, Any] | None:
    """Create an order at the price in the database. A repeated key returns the first order."""
    async with db.public() as connection:
        item = await (
            await connection.execute("SELECT shop_id, title FROM products WHERE id = %s AND active", (product,))
        ).fetchone()
    if item is None:
        return None
    async with db.shop(item["shop_id"]) as connection:
        await connection.execute(
            """INSERT INTO orders
                   (shop_id, account, product, quantity, amount_cents, currency, provider, idempotency_key)
               SELECT shop_id, %s, id, %s, price_cents * %s, currency, %s, %s FROM products WHERE id = %s
               ON CONFLICT (idempotency_key) DO NOTHING""",
            (account, quantity, quantity, provider, key, product),
        )
        order = await (await connection.execute("SELECT * FROM orders WHERE idempotency_key = %s", (key,))).fetchone()
    if order is None or order["account"] != account or order["product"] != product:
        raise ValueError("this idempotency key belongs to another order")
    return {**order, "title": item["title"]}


async def apply_notice(db: Database, provider: str, notice: Notice, fee_bps: int) -> dict[str, Any] | None:
    """Apply one provider event exactly once. Returns the order if its status changed."""
    try:
        order_id = UUID(notice.order_id)
    except ValueError:
        return None
    async with db.public() as connection:
        found = await (await connection.execute("SELECT order_shop(%s) AS shop", (order_id,))).fetchone()
    if not found or found["shop"] is None:
        return None
    async with db.shop(found["shop"]) as connection:
        order = await (
            await connection.execute("SELECT * FROM orders WHERE id = %s FOR UPDATE", (order_id,))
        ).fetchone()
        if order is None or order["provider"] != provider:
            return None
        paid = notice.status == "paid"
        if paid and (notice.amount_cents, notice.currency) != (order["amount_cents"], order["currency"]):
            raise PaymentMismatch(f"order {order_id} expected {order['amount_cents']} {order['currency']}")
        fresh = await connection.execute(
            """INSERT INTO payment_events (provider, event_id, order_id, status)
               VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            (provider, notice.event_id, order_id, notice.status),
        )
        if fresh.rowcount == 0 or notice.status not in NEXT[order["status"]]:
            return None
        await connection.execute(
            "UPDATE orders SET status = %s, paid_at = CASE WHEN %s THEN now() ELSE paid_at END WHERE id = %s",
            (notice.status, paid, order_id),
        )
        if notice.status in ("paid", "refunded"):
            amount = order["amount_cents"]
            fee = amount * fee_bps // 10_000
            sign, reason = (1, "sale") if paid else (-1, "refund")
            async with connection.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO ledger (order_id, shop_id, entry, amount_cents, reason) VALUES (%s, %s, %s, %s, %s)",
                    [
                        (order_id, order["shop_id"], "cash", sign * amount, reason),
                        (order_id, order["shop_id"], "shop_payable", -sign * (amount - fee), reason),
                        (order_id, order["shop_id"], "platform_fee", -sign * fee, reason),
                    ],
                )
        return {**order, "status": notice.status}
