"""Payment providers behind one interface.

PayHere serves Sri Lanka, Stripe serves most other places, and ``demo`` signs its own webhooks so
the whole flow runs locally with no account. Card details never touch this application: buyers
always pay on the provider's page.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol
from urllib.parse import parse_qsl

import httpx

from ironclad.config import Settings


class SignatureError(ValueError):
    """The webhook was not signed by the provider."""


@dataclass(frozen=True)
class Order:
    id: str
    title: str
    amount_cents: int
    currency: str


@dataclass(frozen=True)
class Checkout:
    """Where to send the buyer. ``fields`` are posted as a form when present."""

    url: str
    fields: dict[str, str] | None = None


@dataclass(frozen=True)
class Notice:
    event_id: str
    order_id: str
    status: str  # paid, pending, failed, cancelled or refunded
    amount_cents: int | None
    currency: str | None


class Provider(Protocol):
    name: str

    async def checkout(self, order: Order) -> Checkout: ...
    def verify(self, body: bytes, headers: Mapping[str, str]) -> Notice | None: ...


def money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def cents(amount: str) -> int:
    whole, _, part = amount.partition(".")
    return int(whole) * 100 + int((part + "00")[:2])


def _md5(text: str) -> str:
    # PayHere's protocol specifies MD5. Every value inside is also covered by the merchant secret.
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest().upper()


class PayHere:
    name = "payhere"
    STATUS: ClassVar[dict[str, str]] = {
        "2": "paid",
        "0": "pending",
        "-1": "cancelled",
        "-2": "failed",
        "-3": "refunded",
    }

    def __init__(self, settings: Settings) -> None:
        self.merchant = settings.payhere_merchant_id
        self.secret = settings.payhere_secret.get_secret_value()
        host = "sandbox.payhere.lk" if settings.payhere_sandbox else "www.payhere.lk"
        self.url = f"https://{host}/pay/checkout"
        self.public_url, self.api_url = settings.public_url, settings.api_url

    async def checkout(self, order: Order) -> Checkout:
        amount = money(order.amount_cents)
        signature = _md5(f"{self.merchant}{order.id}{amount}{order.currency}{_md5(self.secret)}")
        fields = {
            "merchant_id": self.merchant,
            "return_url": f"{self.public_url}/orders/{order.id}",
            "cancel_url": f"{self.public_url}/orders/{order.id}",
            "notify_url": f"{self.api_url}/payments/payhere/webhook",
            "order_id": order.id,
            "items": order.title[:120],
            "currency": order.currency,
            "amount": amount,
            "hash": signature,
        }
        return Checkout(self.url, fields)

    def verify(self, body: bytes, headers: Mapping[str, str]) -> Notice:
        form = dict(parse_qsl(body.decode(), keep_blank_values=True))
        try:
            signed = "".join(
                form[k] for k in ("merchant_id", "order_id", "payhere_amount", "payhere_currency", "status_code")
            )
            given = form["md5sig"]
        except KeyError as missing:
            raise SignatureError(f"missing field {missing}") from None
        if form["merchant_id"] != self.merchant or not hmac.compare_digest(_md5(signed + _md5(self.secret)), given):
            raise SignatureError("PayHere signature does not match")
        code = form["status_code"]
        return Notice(
            event_id=f"{form.get('payment_id', form['order_id'])}:{code}",
            order_id=form["order_id"],
            status=self.STATUS.get(code, "failed"),
            amount_cents=cents(form["payhere_amount"]),
            currency=form["payhere_currency"],
        )


class Stripe:
    name = "stripe"
    TOLERANCE = 300
    STATUS: ClassVar[dict[str, str]] = {
        "checkout.session.completed": "paid",
        "checkout.session.async_payment_succeeded": "paid",
        "checkout.session.async_payment_failed": "failed",
        "checkout.session.expired": "cancelled",
    }

    def __init__(self, settings: Settings) -> None:
        self.secret = settings.stripe_secret.get_secret_value()
        self.webhook_secret = settings.stripe_webhook_secret.get_secret_value()
        self.public_url = settings.public_url

    async def checkout(self, order: Order) -> Checkout:
        form = {
            "mode": "payment",
            "client_reference_id": order.id,
            "success_url": f"{self.public_url}/orders/{order.id}",
            "cancel_url": f"{self.public_url}/orders/{order.id}",
            "line_items[0][quantity]": "1",
            "line_items[0][price_data][currency]": order.currency.lower(),
            "line_items[0][price_data][unit_amount]": str(order.amount_cents),
            "line_items[0][price_data][product_data][name]": order.title[:120],
        }
        async with httpx.AsyncClient(timeout=10) as client:
            reply = await client.post(
                "https://api.stripe.com/v1/checkout/sessions",
                data=form,
                auth=(self.secret, ""),
                headers={"Idempotency-Key": order.id},
            )
        reply.raise_for_status()
        return Checkout(reply.json()["url"])

    def verify(self, body: bytes, headers: Mapping[str, str]) -> Notice | None:
        parts = [p.split("=", 1) for p in headers.get("stripe-signature", "").split(",") if "=" in p]
        stamp = next((v for k, v in parts if k == "t"), "0")
        expected = hmac.new(self.webhook_secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
        if not any(k == "v1" and hmac.compare_digest(expected, v) for k, v in parts):
            raise SignatureError("Stripe signature does not match")
        if not stamp.isdigit() or abs(time.time() - int(stamp)) > self.TOLERANCE:
            raise SignatureError("Stripe webhook is too old")
        event: dict[str, Any] = json.loads(body)
        checkout = event.get("data", {}).get("object", {})
        status = self.STATUS.get(event["type"])
        if status is None or not checkout.get("client_reference_id"):
            return None
        if event["type"] == "checkout.session.completed" and checkout.get("payment_status") != "paid":
            status = "pending"
        return Notice(
            event["id"], checkout["client_reference_id"], status,
            checkout.get("amount_total"), (checkout.get("currency") or "").upper() or None,
        )  # fmt: skip


class Demo:
    name = "demo"

    def __init__(self, settings: Settings) -> None:
        self.key = settings.jwt_secret.get_secret_value().encode()
        self.public_url = settings.public_url

    async def checkout(self, order: Order) -> Checkout:
        return Checkout(f"{self.public_url}/orders/{order.id}")

    def sign(self, body: bytes) -> str:
        return hmac.new(self.key, b"demo-payment:" + body, hashlib.sha256).hexdigest()

    def verify(self, body: bytes, headers: Mapping[str, str]) -> Notice:
        if not hmac.compare_digest(self.sign(body), headers.get("x-demo-signature", "")):
            raise SignatureError("demo signature does not match")
        return Notice(**json.loads(body))


def available(settings: Settings) -> dict[str, Provider]:
    """Only providers that are fully configured are offered."""
    out: dict[str, Provider] = {}
    if settings.payhere_merchant_id and settings.payhere_secret.get_secret_value():
        out["payhere"] = PayHere(settings)
    if settings.stripe_secret.get_secret_value() and settings.stripe_webhook_secret.get_secret_value():
        out["stripe"] = Stripe(settings)
    if settings.demo:
        out["demo"] = Demo(settings)
    return out
