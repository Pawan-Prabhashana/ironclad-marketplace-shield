"""The event stream. Kafka in production, Redis Streams for a one-machine install.

Both give at-least-once delivery: a batch is acknowledged only after the handler has committed
it. The handler is idempotent, so a crash between the two never loses or double counts an event.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from ironclad.config import Settings

log = logging.getLogger(__name__)
Handler = Callable[[list[bytes]], Awaitable[None]]


class Bus(Protocol):
    async def publish(self, messages: Sequence[tuple[str, bytes]]) -> None: ...
    async def consume(self, group: str, handler: Handler, stop: asyncio.Event) -> None: ...
    async def bury(self, message: bytes) -> None: ...
    async def lag(self, group: str) -> int: ...
    async def close(self) -> None: ...


class KafkaBus:
    def __init__(self, bootstrap: str, topic: str, dead_topic: str) -> None:
        from confluent_kafka import Producer

        self.bootstrap, self.topic, self.dead_topic = bootstrap, topic, dead_topic
        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "enable.idempotence": True,
                "linger.ms": 5,
                "compression.type": "lz4",
                "message.timeout.ms": 10_000,
            }
        )
        self._consumer: Any = None

    def ensure_topics(self, partitions: int = 6) -> None:
        from confluent_kafka import KafkaError, KafkaException
        from confluent_kafka.admin import AdminClient, NewTopic

        admin = AdminClient({"bootstrap.servers": self.bootstrap})
        topics = [NewTopic(self.topic, partitions, 1), NewTopic(self.dead_topic, 1, 1)]
        for future in admin.create_topics(topics).values():
            try:
                future.result(timeout=15)
            except KafkaException as error:
                if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                    raise

    def _send(self, topic: str, messages: Sequence[tuple[str, bytes]]) -> None:
        failures: list[str] = []

        def done(error: Any, _message: Any) -> None:
            if error is not None:
                failures.append(str(error))

        for key, value in messages:
            self.producer.produce(topic, value, key=key.encode(), on_delivery=done)
        left = self.producer.flush(10)
        if failures or left:
            raise RuntimeError(f"{len(failures) + left} events were not accepted by Kafka: {failures[:1]}")

    async def publish(self, messages: Sequence[tuple[str, bytes]]) -> None:
        await asyncio.to_thread(self._send, self.topic, messages)

    async def bury(self, message: bytes) -> None:
        await asyncio.to_thread(self._send, self.dead_topic, [("", message)])

    async def consume(self, group: str, handler: Handler, stop: asyncio.Event) -> None:
        from confluent_kafka import Consumer

        consumer = Consumer(
            {
                "bootstrap.servers": self.bootstrap,
                "group.id": group,
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
                "partition.assignment.strategy": "cooperative-sticky",
            }
        )
        consumer.subscribe([self.topic])
        self._consumer = consumer
        try:
            while not stop.is_set():
                batch = await asyncio.to_thread(consumer.consume, 500, 0.2)
                good = [m for m in batch if m.error() is None]
                for message in batch:
                    if message.error() is not None:
                        log.warning("kafka: %s", message.error())
                if good:
                    await handler([m.value() or b"" for m in good])
                    await asyncio.to_thread(consumer.commit, asynchronous=False)
        finally:
            self._consumer = None
            consumer.close()

    async def lag(self, group: str) -> int:
        consumer = self._consumer
        if consumer is None:
            return 0

        def total() -> int:
            waiting = 0
            for part in consumer.committed(consumer.assignment(), timeout=5):
                low, high = consumer.get_watermark_offsets(part, timeout=5)
                waiting += high - (part.offset if part.offset >= 0 else low)
            return waiting

        return await asyncio.to_thread(total)

    async def close(self) -> None:
        await asyncio.to_thread(self.producer.flush, 5)


class RedisBus:
    def __init__(self, redis: Redis, topic: str, dead_topic: str, keep: int = 200_000) -> None:
        self.redis, self.topic, self.dead_topic, self.keep = redis, topic, dead_topic, keep

    async def publish(self, messages: Sequence[tuple[str, bytes]]) -> None:
        async with self.redis.pipeline(transaction=False) as pipe:
            for _key, value in messages:
                pipe.xadd(self.topic, {"v": value}, maxlen=self.keep, approximate=True)
            await pipe.execute()

    async def bury(self, message: bytes) -> None:
        await self.redis.xadd(self.dead_topic, {"v": message}, maxlen=10_000, approximate=True)

    async def consume(self, group: str, handler: Handler, stop: asyncio.Event) -> None:
        with contextlib.suppress(ResponseError):
            await self.redis.xgroup_create(self.topic, group, id="0", mkstream=True)
        cursor = "0"  # first finish anything this consumer read but never acknowledged
        while not stop.is_set():
            reply: Any = await self.redis.xreadgroup(group, "worker", {self.topic: cursor}, count=500, block=200)
            entries = reply[0][1] if reply else []
            if not entries:
                cursor = ">"
                continue
            await handler([fields[b"v"] for _, fields in entries if fields])
            await self.redis.xack(self.topic, group, *(entry for entry, _ in entries))

    async def lag(self, group: str) -> int:
        with contextlib.suppress(ResponseError):
            for info in await self.redis.xinfo_groups(self.topic):
                if info["name"] == group.encode():
                    return int(info["pending"]) + int(info.get("lag") or 0)
        return 0

    async def close(self) -> None:
        return None


def make_bus(settings: Settings, redis: Redis) -> Bus:
    if settings.event_bus == "kafka":
        bus = KafkaBus(settings.kafka_bootstrap, settings.events_topic, settings.dead_letter_topic)
        bus.ensure_topics()
        return bus
    return RedisBus(redis, settings.events_topic, settings.dead_letter_topic)
