"""The HTTP application."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from ironclad import __version__
from ironclad.api import demo, operations, shop, store
from ironclad.api.state import State
from ironclad.config import Settings, get_settings

log = logging.getLogger("ironclad.api")

REQUESTS = Counter("ironclad_requests_total", "Requests", ["method", "route", "status"])
LATENCY = Histogram(
    "ironclad_request_seconds", "Request time", ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5),
)  # fmt: skip
MAX_BODY = 256 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ironclad = await State.start(settings)
        try:
            yield
        finally:
            await app.state.ironclad.stop()

    app = FastAPI(title="Ironclad", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["authorization", "content-type", "idempotency-key", "x-session"],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = uuid4().hex
        started = time.perf_counter()
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > MAX_BODY:
            return JSONResponse({"detail": "The request body is too large."}, status_code=413)
        try:
            response = await call_next(request)
        except Exception:
            log.exception("request %s failed", request_id)
            response = JSONResponse(
                {"detail": "Something went wrong on our side.", "request_id": request_id}, status_code=500
            )
        route = getattr(request.scope.get("route"), "path", "unmatched")
        if route != "/live":
            LATENCY.labels(route).observe(time.perf_counter() - started)
        REQUESTS.labels(request.method, route, response.status_code).inc()
        response.headers["x-request-id"] = request_id
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "strict-origin-when-cross-origin"
        return response

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        """The process is up."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["health"])
    async def ready(request: Request) -> JSONResponse:
        """Every dependency answers, so traffic may be sent here."""
        state: State = request.app.state.ironclad
        checks: dict[str, bool] = {}

        async def database() -> bool:
            async with state.db.public() as connection:
                await connection.execute("SELECT 1")
            return True

        async def cache() -> bool:
            return bool(await state.redis.ping())

        for name, check in (("database", database), ("redis", cache), ("search", state.keywords.ready)):
            try:
                checks[name] = await check()
            except Exception:
                log.warning("%s is not ready", name)
                checks[name] = False
        return JSONResponse(checks, status_code=200 if all(checks.values()) else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(store.router)
    app.include_router(shop.router)
    app.include_router(operations.router)
    if settings.demo:
        app.include_router(demo.router)
    return app
