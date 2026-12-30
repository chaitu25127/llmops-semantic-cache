"""Redis semantic cache.

Data model (all keys share a configurable prefix, ``semcache`` by default):

* ``{prefix}:entry:{entry_id}``        JSON cache entry (string + TTL)
* ``{prefix}:ns:{namespace}:lru``      sorted set of entry ids, scored by a monotonic access sequence
* ``{prefix}:ns:{namespace}:accessed`` hash entry_id -> epoch seconds of last access (for display)
* ``{prefix}:namespaces``              set of known namespaces
* ``{prefix}:seq``                     monotonically increasing access counter

Using a monotonic counter as the LRU score (instead of a timestamp) guarantees a
strict least-recently-used order even when several operations happen within the
same clock tick, and across multiple API workers.

Similarity search is a brute-force cosine scan over the entries of a namespace
(bounded by ``CACHE_MAX_ENTRIES_PER_NAMESPACE``). That keeps the cache
compatible with plain Redis (no Redis Stack / RediSearch module needed) and is
plenty fast for thousands of entries; see the README for the scaling path.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import redis.asyncio as aioredis

from .similarity import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    id: str
    namespace: str
    scope: str
    query: str
    response: str
    embedding: list[float]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    created_at: float
    ttl_seconds: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> "CacheEntry":
        data = json.loads(raw)
        return cls(**data)


@dataclass
class CacheMatch:
    entry: CacheEntry
    similarity: float


class RedisSemanticCache:
    def __init__(
        self,
        redis_url: str,
        *,
        key_prefix: str = "semcache",
        max_entries_per_namespace: int = 1000,
        timeout_seconds: float = 2.0,
        client: Any | None = None,
    ) -> None:
        self._prefix = key_prefix
        self._max_entries = max_entries_per_namespace
        self._owns_client = client is None
        self._redis = (
            client
            if client is not None
            else aioredis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=timeout_seconds,
                socket_timeout=timeout_seconds,
            )
        )

    # ── key helpers ──────────────────────────────────────────────────────
    def _entry_key(self, entry_id: str) -> str:
        return f"{self._prefix}:entry:{entry_id}"

    def _lru_key(self, namespace: str) -> str:
        return f"{self._prefix}:ns:{namespace}:lru"

    def _accessed_key(self, namespace: str) -> str:
        return f"{self._prefix}:ns:{namespace}:accessed"

    @property
    def _namespaces_key(self) -> str:
        return f"{self._prefix}:namespaces"

    @property
    def _seq_key(self) -> str:
        return f"{self._prefix}:seq"

    async def _next_seq(self) -> int:
        return int(await self._redis.incr(self._seq_key))

    # ── low-level helpers ────────────────────────────────────────────────
    async def _mget_entries(self, ids: list[str]) -> list[str | None]:
        if not ids:
            return []
        pipe = self._redis.pipeline(transaction=False)
        for entry_id in ids:
            pipe.get(self._entry_key(entry_id))
        return await pipe.execute()

    async def _drop_stale(self, namespace: str, ids: list[str]) -> None:
        """Remove index/timestamp bookkeeping for entries whose key expired."""
        if not ids:
            return
        pipe = self._redis.pipeline(transaction=False)
        pipe.zrem(self._lru_key(namespace), *ids)
        pipe.hdel(self._accessed_key(namespace), *ids)
        await pipe.execute()

    # ── public API ───────────────────────────────────────────────────────
    async def lookup(
        self,
        *,
        namespace: str,
        scope: str,
        embedding: list[float],
        threshold: float,
    ) -> CacheMatch | None:
        """Return the most similar entry in ``scope`` if similarity >= ``threshold``.

        Refreshes the LRU position of a hit. Expired entries are skipped and
        lazily removed from the namespace index.
        """
        lru_key = self._lru_key(namespace)
        ids: list[str] = await self._redis.zrange(lru_key, 0, -1)
        if not ids:
            return None

        raw_entries = await self._mget_entries(ids)
        stale = [entry_id for entry_id, raw in zip(ids, raw_entries) if raw is None]
        if stale:
            await self._drop_stale(namespace, stale)

        best_entry: CacheEntry | None = None
        best_similarity = -1.0
        for raw in raw_entries:
            if raw is None:
                continue
            try:
                entry = CacheEntry.from_json(raw)
            except (ValueError, TypeError, KeyError):
                logger.warning("Skipping unreadable cache entry in namespace %s", namespace)
                continue
            if entry.scope != scope:
                continue
            if len(entry.embedding) != len(embedding):
                # e.g. an old entry written by a different embedding model
                continue
            similarity = cosine_similarity(embedding, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        if best_entry is None or best_similarity < threshold:
            return None

        # Refresh the LRU position (best effort; the entry's TTL is untouched).
        seq = await self._next_seq()
        pipe = self._redis.pipeline(transaction=False)
        pipe.zadd(lru_key, {best_entry.id: seq})
        pipe.hset(self._accessed_key(namespace), best_entry.id, repr(time.time()))
        await pipe.execute()
        return CacheMatch(entry=best_entry, similarity=best_similarity)

    async def store(
        self,
        *,
        namespace: str,
        scope: str,
        query: str,
        response: str,
        embedding: list[float],
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        estimated_cost_usd: float,
        ttl_seconds: int,
    ) -> CacheEntry:
        """Store a cache entry with a TTL, then enforce the namespace size limit."""
        now = time.time()
        entry = CacheEntry(
            id=uuid.uuid4().hex,
            namespace=namespace,
            scope=scope,
            query=query,
            response=response,
            embedding=list(embedding),
            model=model,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            total_tokens=int(total_tokens),
            estimated_cost_usd=float(estimated_cost_usd),
            created_at=now,
            ttl_seconds=int(ttl_seconds),
        )
        seq = await self._next_seq()
        pipe = self._redis.pipeline(transaction=True)
        pipe.set(self._entry_key(entry.id), entry.to_json(), ex=entry.ttl_seconds)
        pipe.zadd(self._lru_key(namespace), {entry.id: seq})
        pipe.hset(self._accessed_key(namespace), entry.id, repr(now))
        pipe.sadd(self._namespaces_key, namespace)
        await pipe.execute()

        await self._enforce_max_entries(namespace)
        return entry

    async def _enforce_max_entries(self, namespace: str) -> None:
        lru_key = self._lru_key(namespace)
        size = await self._redis.zcard(lru_key)
        if size <= self._max_entries:
            return

        # Drop ids whose entry key already expired via TTL before evicting live entries.
        ids = await self._redis.zrange(lru_key, 0, -1)
        raw_entries = await self._mget_entries(ids)
        stale = [entry_id for entry_id, raw in zip(ids, raw_entries) if raw is None]
        if stale:
            await self._drop_stale(namespace, stale)

        overflow = await self._redis.zcard(lru_key) - self._max_entries
        while overflow > 0:
            # zpopmin pops the least-recently-used members atomically.
            popped = await self._redis.zpopmin(lru_key, count=overflow)
            if not popped:
                break
            ids_to_delete = [member for member, _score in popped]
            pipe = self._redis.pipeline(transaction=False)
            for entry_id in ids_to_delete:
                pipe.delete(self._entry_key(entry_id))
                pipe.hdel(self._accessed_key(namespace), entry_id)
            await pipe.execute()
            overflow -= len(ids_to_delete)

    # ── invalidation ─────────────────────────────────────────────────────
    async def invalidate(
        self,
        *,
        namespace: str | None = None,
        entry_id: str | None = None,
        flush_all: bool = False,
        model: str | None = None,
    ) -> int:
        """Remove cache entries. Returns the number of live entries removed.

        * ``flush_all=True``           -> every namespace
        * ``entry_id=...``             -> one entry
        * ``namespace=..., model=...`` -> entries of a namespace, optionally only one model
        * ``namespace=...``            -> every entry of the namespace
        """
        if flush_all:
            namespaces = sorted(await self._redis.smembers(self._namespaces_key))
            return sum([await self._invalidate_namespace(ns) for ns in namespaces])
        if entry_id is not None:
            return await self._invalidate_entry(entry_id, namespace=namespace)
        if namespace is not None:
            return await self._invalidate_namespace(namespace, model=model)
        raise ValueError("One of namespace, entry_id or flush_all must be provided")

    async def _invalidate_entry(self, entry_id: str, namespace: str | None = None) -> int:
        key = self._entry_key(entry_id)
        raw = await self._redis.get(key)
        if raw is None:
            # Already expired or unknown: clean up any stale index memberships.
            if namespace is not None:
                pipe = self._redis.pipeline(transaction=False)
                pipe.zrem(self._lru_key(namespace), entry_id)
                pipe.hdel(self._accessed_key(namespace), entry_id)
                await pipe.execute()
            else:
                for ns in await self._redis.smembers(self._namespaces_key):
                    pipe = self._redis.pipeline(transaction=False)
                    pipe.zrem(self._lru_key(ns), entry_id)
                    pipe.hdel(self._accessed_key(ns), entry_id)
                    await pipe.execute()
            return 0

        try:
            entry = CacheEntry.from_json(raw)
        except (ValueError, TypeError, KeyError):
            # Unreadable entry: delete the key and any index membership we were told about.
            await self._redis.delete(key)
            if namespace is not None:
                pipe = self._redis.pipeline(transaction=False)
                pipe.zrem(self._lru_key(namespace), entry_id)
                pipe.hdel(self._accessed_key(namespace), entry_id)
                await pipe.execute()
            return 1

        if namespace is not None and entry.namespace != namespace:
            return 0

        pipe = self._redis.pipeline(transaction=True)
        pipe.delete(key)
        pipe.zrem(self._lru_key(entry.namespace), entry_id)
        pipe.hdel(self._accessed_key(entry.namespace), entry_id)
        await pipe.execute()
        return 1

    async def _invalidate_namespace(self, namespace: str, model: str | None = None) -> int:
        lru_key = self._lru_key(namespace)
        accessed_key = self._accessed_key(namespace)
        ids: list[str] = await self._redis.zrange(lru_key, 0, -1)

        if not ids:
            pipe = self._redis.pipeline(transaction=False)
            pipe.delete(lru_key)
            pipe.delete(accessed_key)
            pipe.srem(self._namespaces_key, namespace)
            await pipe.execute()
            return 0

        raw_entries = await self._mget_entries(ids)

        if model is None:
            deleted = sum(1 for raw in raw_entries if raw is not None)
            pipe = self._redis.pipeline(transaction=False)
            for entry_id in ids:
                pipe.delete(self._entry_key(entry_id))
            pipe.delete(lru_key)
            pipe.delete(accessed_key)
            pipe.srem(self._namespaces_key, namespace)
            await pipe.execute()
            return deleted

        target_model = model.strip().lower()
        targets: list[str] = []
        stale: list[str] = []
        for entry_id, raw in zip(ids, raw_entries):
            if raw is None:
                stale.append(entry_id)
                continue
            try:
                entry = CacheEntry.from_json(raw)
            except (ValueError, TypeError, KeyError):
                targets.append(entry_id)
                continue
            if entry.model.lower() == target_model:
                targets.append(entry_id)

        if not targets:
            await self._drop_stale(namespace, stale)
            return 0

        pipe = self._redis.pipeline(transaction=False)
        for entry_id in targets + stale:
            pipe.delete(self._entry_key(entry_id))
            pipe.zrem(lru_key, entry_id)
            pipe.hdel(accessed_key, entry_id)
        await pipe.execute()

        if await self._redis.zcard(lru_key) == 0:
            pipe = self._redis.pipeline(transaction=False)
            pipe.delete(lru_key)
            pipe.delete(accessed_key)
            pipe.srem(self._namespaces_key, namespace)
            await pipe.execute()
        return len(targets)

    # ── introspection ────────────────────────────────────────────────────
    async def stats(self) -> dict[str, Any]:
        namespaces = sorted(await self._redis.smembers(self._namespaces_key))
        result: dict[str, dict[str, int]] = {}
        total = 0
        for ns in namespaces:
            lru_key = self._lru_key(ns)
            ids: list[str] = await self._redis.zrange(lru_key, 0, -1)
            raw_entries = await self._mget_entries(ids)
            stale = [entry_id for entry_id, raw in zip(ids, raw_entries) if raw is None]
            if stale:
                await self._drop_stale(ns, stale)
            live = len(ids) - len(stale)
            if live == 0:
                pipe = self._redis.pipeline(transaction=False)
                pipe.delete(lru_key)
                pipe.delete(self._accessed_key(ns))
                pipe.srem(self._namespaces_key, ns)
                await pipe.execute()
                continue
            result[ns] = {"entries": live, "max_entries": self._max_entries}
            total += live
        return {
            "total_entries": total,
            "namespaces": result,
            "max_entries_per_namespace": self._max_entries,
        }

    async def list_entries(self, namespace: str, limit: int = 50) -> list[dict[str, Any]]:
        """List live entries of a namespace, most recently used first."""
        lru_key = self._lru_key(namespace)
        if limit <= 0:
            return []
        rows: list[tuple[str, float]] = await self._redis.zrevrange(lru_key, 0, -1, withscores=True)
        if not rows:
            return []
        ids = [entry_id for entry_id, _score in rows]
        raw_entries = await self._mget_entries(ids)
        accessed_rows: list[str | None] = await self._redis.hmget(self._accessed_key(namespace), ids)

        entries: list[dict[str, Any]] = []
        for entry_id, raw, accessed in zip(ids, raw_entries, accessed_rows):
            if raw is None:
                continue
            try:
                entry = CacheEntry.from_json(raw)
            except (ValueError, TypeError, KeyError):
                continue
            try:
                accessed_at = float(accessed) if accessed is not None else entry.created_at
            except (TypeError, ValueError):
                accessed_at = entry.created_at
            entries.append(
                {
                    "id": entry.id,
                    "query": entry.query,
                    "model": entry.model,
                    "scope": entry.scope,
                    "prompt_tokens": entry.prompt_tokens,
                    "completion_tokens": entry.completion_tokens,
                    "total_tokens": entry.total_tokens,
                    "estimated_cost_usd": entry.estimated_cost_usd,
                    "ttl_seconds": entry.ttl_seconds,
                    "created_at": datetime.fromtimestamp(entry.created_at, tz=timezone.utc).isoformat(),
                    "last_accessed_at": datetime.fromtimestamp(accessed_at, tz=timezone.utc).isoformat(),
                }
            )
            if len(entries) >= limit:
                break
        return entries

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:  # noqa: BLE001 - any connection error means "not reachable"
            return False

    async def aclose(self) -> None:
        if not self._owns_client:
            return
        try:
            await self._redis.aclose()
        except Exception:  # noqa: BLE001
            logger.debug("Ignoring error while closing Redis client", exc_info=True)
