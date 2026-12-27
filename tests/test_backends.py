"""Contracts with Elasticsearch and Kafka. CI also runs both for real."""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import pytest

from ironclad.search.backends import ElasticBackend
from ironclad.stream.bus import KafkaBus


@pytest.fixture
def kafka_servers():
    """A real broker from the environment, or librdkafka's in-process mock cluster."""
    if servers := os.environ.get("TEST_KAFKA"):
        yield servers
        return
    from confluent_kafka import Producer

    cluster = Producer({"bootstrap.servers": "unused", "test.mock.num.brokers": 1})
    metadata = cluster.list_topics(timeout=10)
    broker = next(iter(metadata.brokers.values()))
    yield f"{broker.host}:{broker.port}"
    cluster.flush(1)


async def test_kafka_delivers_and_commits_after_handling(kafka_servers):
    topic = f"events-{uuid4().hex[:8]}"
    bus = KafkaBus(kafka_servers, topic, f"{topic}.dead")
    if "TEST_KAFKA" in os.environ:  # the mock creates topics on first use and has no admin API
        bus.ensure_topics(partitions=2)
    sent = [(f"k{i}", f"m{i}".encode()) for i in range(50)]
    await bus.publish(sent)
    got: list[bytes] = []
    stop = asyncio.Event()

    async def handler(batch: list[bytes]) -> None:
        got.extend(batch)
        if len(got) >= 50:
            stop.set()

    await asyncio.wait_for(bus.consume("group", handler, stop), 40)
    assert sorted(got) == sorted(v for _, v in sent)
    # The group's position is saved, so a restarted worker carries on from here.
    from confluent_kafka import Consumer, TopicPartition

    reader = Consumer({"bootstrap.servers": kafka_servers, "group.id": "group"})
    parts = [TopicPartition(topic, p) for p in reader.list_topics(topic, timeout=10).topics[topic].partitions]
    assert sum(max(p.offset, 0) for p in reader.committed(parts, timeout=10)) == 50
    reader.close()
    await bus.close()


@pytest.mark.skipif("TEST_ELASTICSEARCH" not in os.environ, reason="needs a running Elasticsearch")
async def test_elasticsearch_searches_and_reindexes_without_a_gap():
    backend = ElasticBackend(os.environ["TEST_ELASTICSEARCH"], f"products-{uuid4().hex[:8]}")
    blank = {"brand": "", "color": "", "bullets": "", "active": True}
    products = [{"id": "1", "title": "Red running shoes", **blank}, {"id": "2", "title": "Blue garden hose", **blank}]
    try:
        assert not await backend.ready()
        assert await backend.index(products) == 2
        assert await backend.search("runing shoe", 10) == ["1"]  # a typo and a plural
        await backend.index([*products, {"id": "3", "title": "Red shoe rack", **blank}])
        assert set(await backend.search("red shoe", 10)) == {"1", "3"}
        assert len(await backend.client.indices.get(index=f"{backend.name}-*")) == 1
    finally:
        await backend.close()
