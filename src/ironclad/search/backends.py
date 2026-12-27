"""Keyword candidate retrieval. Elasticsearch in production, Postgres for small installs."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from typing import Any, Protocol

from ironclad.config import Settings
from ironclad.db.core import Database
from ironclad.search.text import terms

MAPPING: dict[str, Any] = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "analysis": {
            "filter": {
                "english_stop": {"type": "stop", "stopwords": "_english_"},
                "english_light": {"type": "stemmer", "language": "light_english"},
            },
            "analyzer": {
                "product": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding", "english_stop", "english_light"],
                }
            },
        },
    },
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "title": {"type": "text", "analyzer": "product"},
            "brand": {"type": "text", "analyzer": "product"},
            "color": {"type": "text", "analyzer": "product"},
            "bullets": {"type": "text", "analyzer": "product"},
            "active": {"type": "boolean"},
        },
    },
}


class KeywordBackend(Protocol):
    async def search(self, query: str, limit: int) -> list[str]: ...
    async def index(self, products: Iterable[dict[str, Any]]) -> int: ...
    async def ready(self) -> bool: ...
    async def close(self) -> None: ...


class ElasticBackend:
    def __init__(self, url: str, index: str, client: Any = None) -> None:
        if client is None:
            from elasticsearch import AsyncElasticsearch

            client = AsyncElasticsearch(url, request_timeout=5, retry_on_timeout=True, max_retries=2)
        self.client, self.name = client, index

    def body(self, query: str) -> dict[str, Any]:
        return {
            "bool": {
                "filter": [{"term": {"active": True}}],
                "should": [
                    {
                        "multi_match": {
                            "query": query,
                            "type": "cross_fields",
                            "fields": ["title^3", "brand^2", "color", "bullets"],
                            "minimum_should_match": "2<70%",
                        }
                    },
                    {"match": {"title": {"query": query, "fuzziness": "AUTO", "prefix_length": 2, "boost": 0.5}}},
                    {"match_phrase": {"title": {"query": query, "slop": 2, "boost": 2}}},
                ],
                "minimum_should_match": 1,
            }
        }

    async def search(self, query: str, limit: int) -> list[str]:
        reply = await self.client.search(index=self.name, query=self.body(query), size=limit, source=False)
        return [hit["_id"] for hit in reply["hits"]["hits"]]

    async def index(self, products: Iterable[dict[str, Any]]) -> int:
        """Build a fresh index, then swap the alias, so search never sees a half-filled index."""
        from uuid import uuid4

        from elasticsearch.helpers import async_bulk

        fresh = f"{self.name}-{uuid4().hex[:10]}"
        await self.client.indices.create(index=fresh, **MAPPING)

        async def actions() -> AsyncIterator[dict[str, Any]]:
            for p in products:
                source = {k: p[k] for k in ("title", "brand", "color", "bullets", "active")}
                yield {"_index": fresh, "_id": p["id"], "_source": source}

        count, _ = await async_bulk(self.client, actions(), chunk_size=1000)
        await self.client.indices.refresh(index=fresh)
        old = []
        if await self.client.indices.exists_alias(name=self.name):
            old = list(await self.client.indices.get_alias(name=self.name))
        swap: list[dict[str, Any]] = [{"remove": {"index": i, "alias": self.name}} for i in old]
        await self.client.indices.update_aliases(actions=[*swap, {"add": {"index": fresh, "alias": self.name}}])
        for name in old:
            await self.client.indices.delete(index=name)
        return count

    async def ready(self) -> bool:
        return bool(await self.client.indices.exists_alias(name=self.name))

    async def close(self) -> None:
        await self.client.close()


class PostgresBackend:
    SQL = """
        WITH q AS (SELECT to_tsquery('english', %(any)s) AS query)
        SELECT id FROM products, q
        WHERE active AND document @@ q.query
        ORDER BY ts_rank_cd('{0.1, 0.2, 0.6, 1.0}', document, q.query, 1) DESC, id
        LIMIT %(limit)s
    """

    def __init__(self, db: Database) -> None:
        self.db = db

    async def search(self, query: str, limit: int) -> list[str]:
        tokens = [t.replace(".", " <-> ") for t in dict.fromkeys(terms(query))][:16]
        if not tokens:
            return []
        async with self.db.public() as connection:
            rows = await connection.execute(self.SQL, {"any": " | ".join(tokens), "limit": limit})
            return [row["id"] for row in await rows.fetchall()]

    async def index(self, products: Iterable[dict[str, Any]]) -> int:
        return 0  # the tsvector column is maintained by Postgres

    async def ready(self) -> bool:
        return True

    async def close(self) -> None:
        return None


def make_backend(settings: Settings, db: Database) -> KeywordBackend:
    if settings.search_backend == "elasticsearch":
        return ElasticBackend(settings.elasticsearch_url, settings.elasticsearch_index)
    return PostgresBackend(db)
