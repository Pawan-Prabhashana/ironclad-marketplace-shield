"""Load test a running API with real searches. Results go to reports/load_test.json.

The rate limiter counts per address, so each request names a different one, as a real crowd would.
The API believes that header only from its own machine or proxy, so run this next to the API.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import time
from pathlib import Path

import httpx
import numpy as np


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--out", type=Path, default=Path("reports/load_test.json"))
    parser.add_argument("--setup", default="", help="a note about the machine, kept in the report")
    return parser.parse_args()


async def main(args: argparse.Namespace, queries: list[str]) -> list[dict]:
    rows = []
    for level in args.levels:
        times: list[float] = []
        errors = 0
        stop = time.perf_counter() + args.seconds

        async def shopper(client: httpx.AsyncClient, stop: float = stop, times: list[float] = times) -> None:
            nonlocal errors
            while time.perf_counter() < stop:
                address = f"10.{random.randrange(256)}.{random.randrange(256)}.{random.randrange(256)}"
                started = time.perf_counter()
                reply = await client.get(
                    "/search", params={"q": random.choice(queries)}, headers={"x-forwarded-for": address}
                )
                times.append(time.perf_counter() - started)
                errors += reply.status_code != 200

        async with httpx.AsyncClient(base_url=args.url, timeout=30) as client:
            await asyncio.gather(*(shopper(client) for _ in range(level)))
        p50, p95, p99 = (round(1000 * float(q), 1) for q in np.quantile(times, [0.5, 0.95, 0.99]))
        rate = round(len(times) / args.seconds, 1)
        rows.append(
            {"shoppers": level, "per_second": rate, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "errors": errors}
        )
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    settings = options()
    searches = Path("data/demo/queries.txt").read_text().splitlines()
    levels = asyncio.run(main(settings, searches))
    machine = settings.setup or f"{platform.machine()}, {os.cpu_count()} cores"
    settings.out.write_text(json.dumps({"machine": machine, "endpoint": "/search", "levels": levels}, indent=2) + "\n")
