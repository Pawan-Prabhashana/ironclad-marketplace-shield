"""Command line: ``ironclad <command>``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
from pathlib import Path

from ironclad.config import Settings, get_settings


async def _worker(settings: Settings, traffic: bool) -> None:
    from prometheus_client import start_http_server
    from redis.asyncio import Redis

    from ironclad.db.core import Database
    from ironclad.demo.director import Director
    from ironclad.fraud.shield import Shield
    from ironclad.stream.bus import make_bus
    from ironclad.stream.worker import Worker

    db = Database(settings.database_url, size=5)
    await db.open()
    redis = Redis.from_url(settings.redis_url)
    bus = make_bus(settings, redis)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(name, stop.set)
    start_http_server(9100)
    worker = Worker(settings, db, redis, bus, Shield(settings.models_dir))
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(worker.run(stop))
            if traffic and settings.demo:
                group.create_task(Director(db, bus).traffic(stop))
    finally:
        await bus.close()
        await redis.aclose()
        await db.close()


async def _index(settings: Settings) -> int:
    import psycopg
    from psycopg.rows import dict_row

    from ironclad.db.core import Database
    from ironclad.search.backends import make_backend

    backend = make_backend(settings, Database(settings.database_url))
    try:
        with psycopg.connect(settings.database_url, row_factory=dict_row) as connection:
            rows = connection.execute("SELECT id, title, brand, color, bullets, active FROM products WHERE active")
            return await backend.index(rows.fetchall())
    finally:
        await backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="ironclad", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database schema")
    commands.add_parser("seed", help="load the demo catalogue and history")
    commands.add_parser("index", help="rebuild the search index with no downtime")
    commands.add_parser("baseline", help="record what expected searches look like, for drift checks")
    commands.add_parser("setup", help="migrate, seed, index and record the baseline")
    api = commands.add_parser("api", help="run the HTTP API")
    api.add_argument("--port", type=int, default=8000)
    worker = commands.add_parser("worker", help="run the stream worker and shield")
    worker.add_argument("--traffic", action="store_true", help="add honest demo shoppers")
    pilot = commands.add_parser("autopilot", help="check drift, retrain, and promote or reject")
    pilot.add_argument("--force", action="store_true", help="retrain even without drift")
    pilot.add_argument("--training", type=Path, default=Path("data/training"))
    pilot.add_argument("--seed", type=int, default=7)
    commands.add_parser("drift", help="check drift. Exits with 99 when nothing drifted")
    release = commands.add_parser("release", help="restore trust to an incident's accounts, for good")
    release.add_argument("incident")
    commands.add_parser("rollback", help="return to the previous ranker")
    data = commands.add_parser("download", help="download the public datasets")
    data.add_argument("names", nargs="*", help="leave empty for all of them")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()

    if args.command in ("migrate", "setup"):
        from ironclad.db.core import migrate

        done = migrate(settings.admin_database_url, settings.app_password.get_secret_value())
        print("applied:", ", ".join(done) or "nothing new")
    if args.command in ("seed", "setup"):
        from ironclad.demo.seed import seed

        print("seeded:", seed(settings))
    if args.command in ("index", "setup"):
        print("indexed:", asyncio.run(_index(settings)))
    if args.command in ("baseline", "setup"):
        from ironclad.mlops.autopilot import record_baseline

        queries = (settings.demo_catalogue.parent / "queries.txt").read_text().splitlines()
        print("baseline searches:", asyncio.run(record_baseline(settings, queries)))
    if args.command == "api":
        import uvicorn

        uvicorn.run(
            "ironclad.api.app:create_app", factory=True, host="0.0.0.0", port=args.port,  # noqa: S104
            proxy_headers=True, access_log=False,
        )  # fmt: skip
    if args.command == "worker":
        asyncio.run(_worker(settings, args.traffic))
    if args.command == "autopilot":
        from ironclad.mlops.autopilot import run

        print(json.dumps(run(settings, args.training, args.force, args.seed), indent=2))
    if args.command == "drift":
        from ironclad.mlops.autopilot import check_drift

        result = check_drift(settings)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["drifted"] else 99)
    if args.command == "release":
        from ironclad.fraud.shield import release_incident

        print("restored accounts:", release_incident(settings.database_url, args.incident))
    if args.command == "rollback":
        from ironclad.mlops.registry import Registry

        print("live version:", Registry(settings.database_url, settings.models_dir).rollback("ranker"))
    if args.command == "download":
        from ironclad.data.download import download

        download(args.names)


if __name__ == "__main__":
    main()
