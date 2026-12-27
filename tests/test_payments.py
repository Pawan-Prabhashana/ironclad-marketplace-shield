import hashlib
import hmac
import json
import time
from urllib.parse import urlencode

import pytest

from ironclad.config import Settings
from ironclad.payments.providers import Order, PayHere, SignatureError, Stripe, available, cents, money

CONFIG = Settings(
    _env_file=None,
    payhere_merchant_id="1211149",
    payhere_secret="secret",
    stripe_secret="sk",
    stripe_webhook_secret="wh",
)


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest().upper()


def payhere_body(**changes: str) -> bytes:
    form = {
        "merchant_id": "1211149",
        "order_id": "o1",
        "payment_id": "p1",
        "payhere_amount": "10.50",
        "payhere_currency": "LKR",
        "status_code": "2",
    }
    signed = (
        f"{form['merchant_id']}{form['order_id']}{form['payhere_amount']}{form['payhere_currency']}2{md5('secret')}"
    )
    return urlencode({**form, "md5sig": md5(signed), **changes}).encode()


@pytest.mark.parametrize(("text", "value"), [("10.50", 1050), ("10", 1000), ("0.05", 5), ("1999.9", 199990)])
def test_amounts_never_touch_floats(text, value):
    assert cents(text) == value


def test_money_formats_two_places():
    assert money(5) == "0.05"
    assert money(123456) == "1234.56"


async def test_payhere_checkout_is_signed():
    checkout = await PayHere(CONFIG).checkout(Order("o1", "Shoes", 1050, "LKR"))
    assert checkout.url.startswith("https://sandbox.payhere.lk/")
    assert checkout.fields["hash"] == md5(f"1211149o110.50LKR{md5('secret')}")


def test_payhere_accepts_its_own_notice():
    notice = PayHere(CONFIG).verify(payhere_body(), {})
    assert (notice.status, notice.amount_cents, notice.order_id) == ("paid", 1050, "o1")


@pytest.mark.parametrize("change", [{"payhere_amount": "1.00"}, {"order_id": "o2"}, {"md5sig": "0" * 32}])
def test_payhere_refuses_altered_notices(change):
    with pytest.raises(SignatureError):
        PayHere(CONFIG).verify(payhere_body(**change), {})


def stripe_call(age: int = 0, key: str = "wh") -> tuple[bytes, dict[str, str]]:
    session = {"client_reference_id": "o1", "payment_status": "paid", "amount_total": 1050, "currency": "usd"}
    body = json.dumps({"id": "evt_1", "type": "checkout.session.completed", "data": {"object": session}}).encode()
    stamp = int(time.time()) - age
    mark = hmac.new(key.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    return body, {"stripe-signature": f"t={stamp},v1={mark}"}


def test_stripe_accepts_a_fresh_signature():
    notice = Stripe(CONFIG).verify(*stripe_call())
    assert (notice.status, notice.amount_cents, notice.currency) == ("paid", 1050, "USD")


@pytest.mark.parametrize("call", [stripe_call(key="wrong"), stripe_call(age=4000), (b"{}", {})])
def test_stripe_refuses_forged_or_old_messages(call):
    with pytest.raises(SignatureError):
        Stripe(CONFIG).verify(*call)


def test_unconfigured_providers_are_not_offered():
    assert list(available(Settings(_env_file=None, demo=False))) == []
