"""Passwords, tokens, signed visitor cookies and rate limits."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Any

import jwt
from redis.asyncio import Redis

TOKEN_SECONDS = 12 * 3600
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT).hex()}"


def check_password(password: str, stored: str) -> bool:
    _, salt, digest = stored.split("$")
    actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    return hmac.compare_digest(actual.hex(), digest)


# Compared against when an email is unknown, so both cases take the same time.
DUMMY_HASH = hash_password(secrets.token_hex(8))


def issue_token(secret: str, member: str, shop: str, name: str) -> str:
    now = int(time.time())
    claims = {"sub": member, "shop": shop, "name": name, "iat": now, "exp": now + TOKEN_SECONDS, "aud": "shop"}
    return jwt.encode(claims, secret, algorithm="HS256")


def read_token(secret: str, token: str) -> dict[str, Any]:
    return jwt.decode(token, secret, algorithms=["HS256"], audience="shop", options={"require": ["exp", "sub", "shop"]})


def sign_visitor(secret: str, visitor: str) -> str:
    mark = hmac.new(secret.encode(), f"visitor:{visitor}".encode(), hashlib.sha256).hexdigest()[:32]
    return f"{visitor}.{mark}"


def read_visitor(secret: str, cookie: str | None) -> str | None:
    if not cookie or "." not in cookie:
        return None
    visitor, _, _ = cookie.rpartition(".")
    return visitor if hmac.compare_digest(sign_visitor(secret, visitor), cookie) else None


def network_of(secret: str, address: str) -> str:
    """A keyed hash of the network prefix. Raw addresses are never stored."""
    prefix = ":".join(address.split(":")[:3]) if ":" in address else ".".join(address.split(".")[:3])
    return "net-" + hmac.new(secret.encode(), prefix.encode(), hashlib.sha256).hexdigest()[:16]


class RateLimiter:
    """Token bucket in Redis, atomic across every API instance."""

    SCRIPT = """
        local state = redis.call('HMGET', KEYS[1], 'tokens', 'at')
        local clock = redis.call('TIME')
        local now = tonumber(clock[1]) + tonumber(clock[2]) / 1e6
        local rate, burst = tonumber(ARGV[1]), tonumber(ARGV[2])
        local tokens = tonumber(state[1]) or burst
        tokens = math.min(burst, tokens + (now - (tonumber(state[2]) or now)) * rate)
        local allowed = tokens >= 1
        if allowed then tokens = tokens - 1 end
        redis.call('HSET', KEYS[1], 'tokens', tokens, 'at', now)
        redis.call('EXPIRE', KEYS[1], math.ceil(burst / rate) + 1)
        return allowed and 1 or 0
    """

    def __init__(self, redis: Redis) -> None:
        self.script = redis.register_script(self.SCRIPT)

    async def allow(self, key: str, rate: float, burst: int) -> bool:
        return bool(await self.script(keys=[f"limit:{key}"], args=[rate, burst]))
