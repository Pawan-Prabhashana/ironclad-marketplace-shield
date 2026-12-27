"""Request dependencies: who is asking, and how fast they may ask."""

from __future__ import annotations

import hmac
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Any
from uuid import uuid4

import jwt
from fastapi import Depends, Header, HTTPException, Request, Response

from ironclad.api.security import network_of, read_token, read_visitor, sign_visitor
from ironclad.api.state import State

COOKIE = "ironclad_visitor"


def get_state(request: Request) -> State:
    return request.app.state.ironclad


App = Annotated[State, Depends(get_state)]


@dataclass(frozen=True)
class Visitor:
    """An anonymous shopper. The id is signed, so it cannot be forged for someone else."""

    id: str
    network: str
    session: str


def get_visitor(
    request: Request,
    response: Response,
    state: App,
    x_session: Annotated[str | None, Header(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")] = None,
) -> Visitor:
    secret = state.settings.jwt_secret.get_secret_value()
    visitor = read_visitor(secret, request.cookies.get(COOKIE))
    if visitor is None:
        visitor = f"v-{uuid4().hex[:20]}"
        response.set_cookie(
            COOKIE, sign_visitor(secret, visitor), max_age=365 * 86_400, httponly=True,
            samesite="lax", secure=state.settings.env == "production",
        )  # fmt: skip
    address = request.client.host if request.client else "unknown"
    return Visitor(visitor, network_of(secret, address), x_session or visitor)


Shopper = Annotated[Visitor, Depends(get_visitor)]


def limit(name: str, rate: float, burst: int) -> Callable[..., Awaitable[None]]:
    async def check(request: Request, state: App) -> None:
        address = request.client.host if request.client else "unknown"
        if not await state.limiter.allow(f"{name}:{address}", rate, burst):
            raise HTTPException(429, "Too many requests. Please wait a moment.", headers={"Retry-After": "1"})

    return check


def require_operator(state: App, x_ops_key: Annotated[str | None, Header()] = None) -> None:
    """Incidents and experiments are open in the demo, and need a key everywhere else."""
    if state.settings.demo:
        return
    key = state.settings.ops_key
    if key is None or not hmac.compare_digest(key.get_secret_value().encode(), (x_ops_key or "").encode()):
        raise HTTPException(403, "This page is for the marketplace team.")


def get_member(state: App, authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    try:
        return read_token(state.settings.jwt_secret.get_secret_value(), token)
    except jwt.PyJWTError:
        raise HTTPException(401, "Your session has ended. Please sign in again.") from None


Member = Annotated[dict[str, Any], Depends(get_member)]
