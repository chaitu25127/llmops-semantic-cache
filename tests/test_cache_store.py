import asyncio
from datetime import datetime

import pytest

from tests.helpers import make_settings, new_cache

EMB_A = [1.0, 0.0, 0.0, 0.0]
EMB_B = [0.0, 1.0, 0.0, 0.0]
EMB_C = [0.0, 0.0, 1.0, 0.0]


def make_store(fake_redis, *, max_entries: int = 100, prefix: str = "test"):
    settings = make_settings(cache_max_entries_per_namespace=max_entries)
    return new_cache(fake_redis, settings, key_prefix=prefix)


async def put(
    store,
    *,
    namespace: str = "ns",
    scope: str = "scope",
    query: str = "q",
    response: str = "a",
    embedding=EMB_A,
    model: str = "gpt-4o-mini",
    ttl: int = 60,
    cost: float = 0.001,
    total_tokens: int = 10,
):
    return await store.store(
        namespace=namespace,
        scope=scope,
        query=query,
        response=response,
        embedding=embedding,
        model=model,
        prompt_tokens=total_tokens - 2,
        completion_tokens=2,
        total_tokens=total_tokens,
        estimated_cost_usd=cost,
        ttl_seconds=ttl,
    )


async def test_store_writes_entry_with_ttl_and_indexes(fake_redis):
    store = make_store(fake_redis)
    entry = await put(store, ttl=120)

    ttl = await fake_redis.ttl(f"test:entry:{entry.id}")
    assert 0 < ttl <= 120
    assert await fake_redis.zscore("test:ns:ns:lru", entry.id) is not None
    assert await fake_redis.hexists("test:ns:ns:accessed", entry.id)
    assert await fake_redis.sismember("test:namespaces", "ns")


async def test_lookup_returns_exact_match_with_similarity_one(fake_redis):
    store = make_store(fake_redis)
    entry = await put(store, query="What is the capital of France?", response="Paris")

    match = await store.lookup(namespace="ns", scope="scope", embedding=EMB_A, threshold=0.85)
    assert match is not None
    assert match.entry.id == entry.id
    assert match.entry.response == "Paris"
    assert match.similarity == pytest.approx(1.0)


async def test_threshold_boundary_is_inclusive(fake_redis):
    store = make_store(fake_redis)
    await put(store)

    probe = [0.6, 0.8, 0.0, 0.0]  # cosine with EMB_A == 0.6
    hit = await store.lookup(namespace="ns", scope="scope", embedding=probe, threshold=0.5999)
    miss = await store.lookup(namespace="ns", scope="scope", embedding=probe, threshold=0.6001)
    assert hit is not None
    assert hit.similarity == pytest.approx(0.6)
    assert miss is None


async def test_lookup_picks_the_most_similar_entry(fake_redis):
    store = make_store(fake_redis)
    first = await put(store, query="capital of France", embedding=EMB_A)
    second = await put(store, query="capital city of France", embedding=[0.8, 0.6, 0.0, 0.0])

    probe = [0.75, 0.66, 0.0, 0.0]
    match = await store.lookup(namespace="ns", scope="scope", embedding=probe, threshold=0.85)
    assert match is not None
    assert match.entry.id == second.id
    assert match.entry.id != first.id
    assert match.similarity > 0.99


async def test_lookup_ignores_other_scopes_and_embedding_dimensions(fake_redis):
    store = make_store(fake_redis)
    await put(store, scope="scope-a", embedding=EMB_A)

    # Different scope: never matched even with an identical vector.
    assert await store.lookup(namespace="ns", scope="scope-b", embedding=EMB_A, threshold=0.1) is None

    # Same scope, orthogonal embedding: below any sensible threshold.
    await put(store, scope="scope-b", embedding=EMB_B)
    assert await store.lookup(namespace="ns", scope="scope-b", embedding=EMB_A, threshold=0.1) is None

    # Same scope, wrong vector dimension (e.g. embedding model was swapped): skipped.
    assert await store.lookup(namespace="ns", scope="scope-b", embedding=[1.0, 0.0, 0.0], threshold=0.0) is None


async def test_namespaces_are_isolated(fake_redis):
    store = make_store(fake_redis)
    await put(store, namespace="alpha", embedding=EMB_A)
    assert await store.lookup(namespace="beta", scope="scope", embedding=EMB_A, threshold=0.1) is None
    assert await store.lookup(namespace="alpha", scope="scope", embedding=EMB_A, threshold=0.85) is not None


async def test_lookup_touches_lru_so_recently_used_entry_is_kept(fake_redis):
    store = make_store(fake_redis, max_entries=2)
    a = await put(store, query="A", embedding=EMB_A)
    b = await put(store, query="B", embedding=EMB_B)

    # Touch A so B becomes the least recently used entry.
    assert await store.lookup(namespace="ns", scope="scope", embedding=EMB_A, threshold=0.85) is not None

    c = await put(store, query="C", embedding=EMB_C)

    assert await store.lookup(namespace="ns", scope="scope", embedding=EMB_B, threshold=0.85) is None
    match_a = await store.lookup(namespace="ns", scope="scope", embedding=EMB_A, threshold=0.85)
    match_c = await store.lookup(namespace="ns", scope="scope", embedding=EMB_C, threshold=0.85)
    assert match_a is not None and match_a.entry.id == a.id
    assert match_c is not None and match_c.entry.id == c.id
    assert not await fake_redis.exists(f"test:entry:{b.id}")
    assert not await fake_redis.hexists("test:ns:ns:accessed", b.id)
    stats = await store.stats()
    assert stats["total_entries"] == 2


async def test_eviction_without_any_hits_removes_oldest_entry(fake_redis):
    store = make_store(fake_redis, max_entries=2)
    a = await put(store, query="A")
    await put(store, query="B")
    await put(store, query="C")
    assert not await fake_redis.exists(f"test:entry:{a.id}")
    assert (await store.stats())["total_entries"] == 2


async def test_expired_entry_is_skipped_and_cleaned_lazily(fake_redis):
    store = make_store(fake_redis)
    entry = await put(store, embedding=EMB_A)

    await fake_redis.pexpire(f"test:entry:{entry.id}", 5)
    await asyncio.sleep(0.05)

    assert await store.lookup(namespace="ns", scope="scope", embedding=EMB_A, threshold=0.1) is None
    assert await fake_redis.zcard("test:ns:ns:lru") == 0
    assert not await fake_redis.hexists("test:ns:ns:accessed", entry.id)

    stats = await store.stats()
    assert stats["total_entries"] == 0
    assert stats["namespaces"] == {}
    assert not await fake_redis.sismember("test:namespaces", "ns")


async def test_eviction_does_not_count_expired_entries_against_capacity(fake_redis):
    store = make_store(fake_redis, max_entries=2)
    a = await put(store, query="A", embedding=EMB_A)
    b = await put(store, query="B", embedding=EMB_B)

    await fake_redis.pexpire(f"test:entry:{a.id}", 5)
    await asyncio.sleep(0.05)

    # Namespace has 2 zset members (A expired, B live) but only 1 live entry, so storing C must not evict B.
    c = await put(store, query="C", embedding=EMB_C)
    match_b = await store.lookup(namespace="ns", scope="scope", embedding=EMB_B, threshold=0.85)
    match_c = await store.lookup(namespace="ns", scope="scope", embedding=EMB_C, threshold=0.85)
    assert match_b is not None and match_b.entry.id == b.id
    assert match_c is not None and match_c.entry.id == c.id
    assert (await store.stats())["total_entries"] == 2


async def test_invalidate_by_entry_id(fake_redis):
    store = make_store(fake_redis)
    a = await put(store, query="A")
    b = await put(store, query="B")

    assert await store.invalidate(entry_id=a.id) == 1
    assert not await fake_redis.exists(f"test:entry:{a.id}")
    assert not await fake_redis.hexists("test:ns:ns:accessed", a.id)
    assert await store.invalidate(entry_id=a.id) == 0  # already gone
    assert await store.invalidate(entry_id=b.id, namespace="other-ns") == 0  # wrong namespace
    assert await fake_redis.exists(f"test:entry:{b.id}")
    assert await store.invalidate(entry_id=b.id, namespace="ns") == 1
    stats = await store.stats()
    assert stats["total_entries"] == 0
    assert stats["namespaces"] == {}


async def test_invalidate_namespace_purges_all_its_entries(fake_redis):
    store = make_store(fake_redis)
    a = await put(store, namespace="ns", query="A")
    b = await put(store, namespace="ns", query="B", embedding=EMB_B)
    c = await put(store, namespace="other", query="C")

    assert await store.invalidate(namespace="ns") == 2
    assert not await fake_redis.exists(f"test:entry:{a.id}")
    assert not await fake_redis.exists(f"test:entry:{b.id}")
    assert not await fake_redis.exists("test:ns:ns:lru")
    assert not await fake_redis.exists("test:ns:ns:accessed")
    assert not await fake_redis.sismember("test:namespaces", "ns")
    assert await fake_redis.exists(f"test:entry:{c.id}")

    stats = await store.stats()
    assert stats["total_entries"] == 1
    assert set(stats["namespaces"]) == {"other"}
    assert await store.invalidate(namespace="does-not-exist") == 0


async def test_invalidate_namespace_filtered_by_model(fake_redis):
    store = make_store(fake_redis)
    a1 = await put(store, query="A1", model="model-a", embedding=EMB_A)
    await put(store, query="A2", model="model-A", embedding=EMB_B)
    b = await put(store, query="B", model="model-b", embedding=EMB_C)

    assert await store.invalidate(namespace="ns", model="model-a") == 2
    assert not await fake_redis.exists(f"test:entry:{a1.id}")

    listing = await store.list_entries("ns")
    assert [row["model"] for row in listing] == ["model-b"]
    assert listing[0]["id"] == b.id

    # Model matching is case-insensitive; purging the last model removes namespace bookkeeping too.
    assert await store.invalidate(namespace="ns", model="MODEL-B") == 1
    stats = await store.stats()
    assert stats["total_entries"] == 0
    assert stats["namespaces"] == {}
    assert not await fake_redis.sismember("test:namespaces", "ns")


async def test_flush_all_removes_every_namespace(fake_redis):
    store = make_store(fake_redis)
    a = await put(store, namespace="one", embedding=EMB_A)
    b = await put(store, namespace="two", embedding=EMB_B)
    c = await put(store, namespace="two", embedding=EMB_C)

    assert await store.invalidate(flush_all=True) == 3
    for entry in (a, b, c):
        assert not await fake_redis.exists(f"test:entry:{entry.id}")
    assert (await store.stats())["total_entries"] == 0
    assert await fake_redis.smembers("test:namespaces") == set()
    assert await store.invalidate(flush_all=True) == 0


async def test_list_entries_orders_by_recent_use_and_exposes_metadata(fake_redis):
    store = make_store(fake_redis)
    a = await put(store, query="A", embedding=EMB_A, ttl=30, total_tokens=12, cost=0.002)
    b = await put(store, query="B", embedding=EMB_B, ttl=45, total_tokens=20, cost=0.003)

    # Both stored -> B most recent. Touch A -> A becomes most recent.
    listing = await store.list_entries("ns")
    assert [row["query"] for row in listing] == ["B", "A"]
    await store.lookup(namespace="ns", scope="scope", embedding=EMB_A, threshold=0.85)
    listing = await store.list_entries("ns")
    assert [row["query"] for row in listing] == ["A", "B"]

    row = listing[1]
    assert row["id"] == b.id
    assert row["model"] == "gpt-4o-mini"
    assert row["scope"] == "scope"
    assert row["prompt_tokens"] == 18 and row["completion_tokens"] == 2 and row["total_tokens"] == 20
    assert row["estimated_cost_usd"] == pytest.approx(0.003)
    assert row["ttl_seconds"] == 45
    datetime.fromisoformat(row["created_at"])
    datetime.fromisoformat(row["last_accessed_at"])
    assert "embedding" not in row and "response" not in row

    assert [r["query"] for r in await store.list_entries("ns", limit=1)] == ["A"]
    assert await store.list_entries("unknown") == []
    assert await store.list_entries("ns", limit=0) == []

    # Expired entries are not listed.
    await fake_redis.pexpire(f"test:entry:{b.id}", 5)
    await asyncio.sleep(0.05)
    assert [row["query"] for row in await store.list_entries("ns")] == ["A"]
    assert a.id in {row["id"] for row in await store.list_entries("ns")}


async def test_expired_namespace_is_forgotten_after_stats(fake_redis):
    store = make_store(fake_redis)
    entry = await put(store)
    await fake_redis.pexpire(f"test:entry:{entry.id}", 5)
    await asyncio.sleep(0.05)

    stats = await store.stats()
    assert stats["total_entries"] == 0
    assert stats["namespaces"] == {}
    assert await fake_redis.smembers("test:namespaces") == set()


async def test_invalidate_requires_a_target(fake_redis):
    store = make_store(fake_redis)
    with pytest.raises(ValueError):
        await store.invalidate()


async def test_unicode_queries_and_responses_roundtrip(fake_redis):
    store = make_store(fake_redis)
    entry = await put(store, query="¿Cuál es la capital de Francia? 日本語", response="París — フランスの首都 🗼")
    match = await store.lookup(namespace="ns", scope="scope", embedding=EMB_A, threshold=0.85)
    assert match is not None
    assert match.entry.id == entry.id
    assert match.entry.query == "¿Cuál es la capital de Francia? 日本語"
    assert match.entry.response == "París — フランスの首都 🗼"


async def test_ping_reports_health(fake_redis):
    store = make_store(fake_redis)
    assert await store.ping() is True
