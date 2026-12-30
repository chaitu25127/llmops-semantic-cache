import asyncio

import pytest

from app.analytics.store import AnalyticsStore
from app.cache.similarity import cosine_similarity
from app.embeddings.mock import MockEmbeddings
from app.llm.base import LLMProviderError
from app.pricing import PricingTable
from app.schemas import ChatRequest
from app.service import SemanticCacheService, build_scope, clamp_ttl
from tests.helpers import (
    CountingLLM,
    FailingEmbeddings,
    FlakyCache,
    build_service,
    make_settings,
    new_cache,
)

Q_FRANCE = "What is the capital of France?"
Q_FRANCE_PARAPHRASE = "Tell me the capital of France."
Q_REDIS = "How does semantic caching with Redis work?"
Q_REDIS_SHORT = "Explain semantic caching with Redis."


# ── pure helpers ─────────────────────────────────────────────────────────
def test_build_scope_changes_with_every_component():
    base = dict(model="gpt-4o-mini", temperature=0.0, system_prompt="", embedding_signature="mock:384")
    scope = build_scope(**base)
    assert scope == build_scope(**base)
    assert "gpt-4o-mini" in scope and "emb=mock:384" in scope

    variants = [
        {**base, "model": "gpt-4o"},
        {**base, "temperature": 0.5},
        {**base, "system_prompt": "Be terse."},
        {**base, "embedding_signature": "sentence_transformers:all-MiniLM-L6-v2"},
    ]
    scopes = {scope} | {build_scope(**variant) for variant in variants}
    assert len(scopes) == 1 + len(variants)


def test_build_scope_is_bounded_for_very_long_model_names():
    scope = build_scope(
        model="x" * 400,
        temperature=0.0,
        system_prompt="",
        embedding_signature="mock:384",
    )
    assert scope.startswith("sha256:") and len(scope) == len("sha256:") + 64


def test_clamp_ttl_uses_default_and_enforces_bounds():
    settings = make_settings(cache_ttl_seconds=3600, cache_ttl_min_seconds=10, cache_ttl_max_seconds=100)
    assert clamp_ttl(None, settings) == 100  # default 3600 clamped down to max
    assert clamp_ttl(1, settings) == 10
    assert clamp_ttl(55, settings) == 55
    assert clamp_ttl(99999, settings) == 100


# ── happy path ───────────────────────────────────────────────────────────
async def test_miss_then_semantic_paraphrase_hit(fake_redis):
    env = build_service(fake=fake_redis)

    first = await env.service.chat(ChatRequest(query=Q_FRANCE))
    assert first.cache.hit is False
    assert first.cache.stored is True
    assert first.cache.bypassed is False
    assert first.cache.bypass_reason is None
    assert first.cache.similarity is None
    assert first.cache.threshold == 0.85
    assert first.cache.matched_query is None and first.cache.matched_entry_id is None
    assert first.usage.total > 0 and first.usage.saved == 0
    assert first.usage.total == first.usage.prompt + first.usage.completion
    assert first.estimated_cost_usd > 0 and first.estimated_savings_usd == 0.0
    assert first.latency.llm_ms >= 0 and first.latency.total_ms >= 0
    assert len(env.llm.calls) == 1
    assert env.llm.calls[0]["model"] == "gpt-4o-mini"
    assert env.llm.calls[0]["temperature"] == 0.0
    assert env.llm.calls[0]["messages"] == [{"role": "user", "content": Q_FRANCE}]

    second = await env.service.chat(ChatRequest(query=Q_FRANCE_PARAPHRASE))
    assert second.cache.hit is True
    assert second.cache.stored is False
    assert second.cache.bypassed is False
    assert second.cache.matched_query == Q_FRANCE
    assert isinstance(second.cache.matched_entry_id, str) and len(second.cache.matched_entry_id) == 32
    assert second.cache.similarity == pytest.approx(1.0, abs=1e-4)
    assert second.answer == first.answer
    assert second.usage.prompt == 0 and second.usage.completion == 0 and second.usage.total == 0
    assert second.usage.saved == first.usage.total
    assert second.estimated_cost_usd == 0.0
    assert second.estimated_savings_usd == pytest.approx(first.estimated_cost_usd)
    assert second.latency.llm_ms == 0.0

    # The LLM was only called once; the paraphrase was served from Redis.
    assert len(env.llm.calls) == 1

    metrics = await env.analytics.metrics()
    assert metrics["requests"] == 2
    assert metrics["completed"] == 2 and metrics["errors"] == 0
    assert metrics["cache_hits"] == 1 and metrics["cache_misses"] == 1 and metrics["cache_bypasses"] == 0
    assert metrics["hit_rate"] == 0.5
    assert metrics["tokens"]["consumed"] == first.usage.total
    assert metrics["tokens"]["saved"] == first.usage.total
    assert metrics["tokens"]["baseline_without_cache"] == 2 * first.usage.total
    assert metrics["tokens"]["saved_pct"] == 50.0
    assert metrics["cost_usd"]["actual"] == pytest.approx(first.estimated_cost_usd)
    assert metrics["cost_usd"]["savings"] == pytest.approx(first.estimated_cost_usd)
    assert metrics["cost_usd"]["baseline_without_cache"] == pytest.approx(2 * first.estimated_cost_usd)
    assert metrics["cost_usd"]["savings_pct"] == 50.0
    assert metrics["by_namespace"]["default"]["cache_hits"] == 1


async def test_cost_estimate_matches_price_table(fake_redis):
    env = build_service(fake=fake_redis)
    first = await env.service.chat(ChatRequest(query=Q_FRANCE))
    expected = first.usage.prompt / 1_000_000 * 0.15 + first.usage.completion / 1_000_000 * 0.60
    assert first.estimated_cost_usd == pytest.approx(expected)

    # A different model uses its own price entry (gpt-4o: 2.50 / 10.00 per 1M tokens).
    other = await env.service.chat(ChatRequest(query=Q_FRANCE, model="gpt-4o"))
    expected_other = other.usage.prompt / 1_000_000 * 2.50 + other.usage.completion / 1_000_000 * 10.00
    assert other.estimated_cost_usd == pytest.approx(expected_other)
    assert other.cache.hit is False  # different model -> different cache scope


async def test_system_prompt_and_temperature_are_forwarded_to_the_llm(fake_redis):
    env = build_service(fake=fake_redis)
    response = await env.service.chat(
        ChatRequest(query=Q_FRANCE, system_prompt="  Be terse.  ", temperature=0.3)
    )
    assert response.cache.hit is False and response.cache.stored is True
    call = env.llm.calls[0]
    assert call["temperature"] == 0.3
    assert call["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": Q_FRANCE},
    ]


async def test_whitespace_is_trimmed_from_query(fake_redis):
    env = build_service(fake=fake_redis)
    response = await env.service.chat(ChatRequest(query="   What is the capital of France?   "))
    assert env.llm.calls[0]["messages"][-1]["content"] == Q_FRANCE
    assert response.cache.hit is False


# ── threshold configuration ──────────────────────────────────────────────
async def test_similarity_threshold_is_configurable_per_request(fake_redis):
    env = build_service(fake=fake_redis)
    similarity = cosine_similarity(await env.embeddings.embed(Q_REDIS), await env.embeddings.embed(Q_REDIS_SHORT))
    assert 0.86 < similarity < 0.95  # dataset assumption for this pair

    first = await env.service.chat(ChatRequest(query=Q_REDIS))
    assert first.cache.hit is False and first.cache.stored is True

    # Exact repeat with threshold 1.0 hits (similarity == 1.0 >= threshold).
    exact = await env.service.chat(ChatRequest(query=Q_REDIS, threshold=1.0))
    assert exact.cache.hit is True and exact.cache.similarity == pytest.approx(1.0)
    assert exact.cache.threshold == 1.0

    # A stricter threshold than the paraphrase similarity rejects the match (and stores the new query).
    strict = await env.service.chat(ChatRequest(query=Q_REDIS_SHORT, threshold=round(similarity + 0.03, 4)))
    assert strict.cache.hit is False and strict.cache.stored is True
    assert strict.cache.threshold == pytest.approx(similarity + 0.03, abs=1e-4)

    # A lower threshold accepts a paraphrase and reports the similarity that was used.
    lenient = await env.service.chat(
        ChatRequest(query="Describe semantic caching with Redis.", threshold=round(similarity - 0.02, 4))
    )
    assert lenient.cache.hit is True
    assert lenient.cache.similarity >= similarity - 0.021
    assert lenient.cache.matched_query in {Q_REDIS, Q_REDIS_SHORT}
    assert len(env.llm.calls) == 2


async def test_default_threshold_comes_from_settings(fake_redis):
    settings = make_settings(similarity_threshold=0.99)
    env = build_service(fake=fake_redis, settings=settings)
    await env.service.chat(ChatRequest(query=Q_REDIS))
    response = await env.service.chat(ChatRequest(query=Q_REDIS_SHORT))
    assert response.cache.hit is False
    assert response.cache.threshold == 0.99
    assert response.cache.stored is True


# ── TTL ──────────────────────────────────────────────────────────────────
async def test_ttl_is_clamped_to_configured_bounds(fake_redis):
    settings = make_settings(cache_ttl_seconds=3600, cache_ttl_min_seconds=10, cache_ttl_max_seconds=100)
    env = build_service(fake=fake_redis, settings=settings)

    await env.service.chat(ChatRequest(query="short ttl", ttl_seconds=1))
    await env.service.chat(ChatRequest(query="long ttl", ttl_seconds=99999))
    await env.service.chat(ChatRequest(query="default ttl"))

    ttl_by_query = {row["query"]: row["ttl_seconds"] for row in await env.cache.list_entries("default")}
    assert ttl_by_query == {"short ttl": 10, "long ttl": 100, "default ttl": 100}

    # Redis key TTL reflects the clamped value (and is not a sliding expiration).
    for row in await env.cache.list_entries("default"):
        redis_ttl = await fake_redis.ttl(f"test:entry:{row['id']}")
        assert 0 < redis_ttl <= row["ttl_seconds"]


async def test_expired_entry_causes_a_fresh_llm_call(fake_redis):
    env = build_service(fake=fake_redis)
    first = await env.service.chat(ChatRequest(query=Q_FRANCE))
    assert first.cache.hit is False and first.cache.stored is True

    entry_id = (await env.cache.list_entries("default"))[0]["id"]
    await fake_redis.pexpire(f"test:entry:{entry_id}", 5)
    await asyncio.sleep(0.05)

    second = await env.service.chat(ChatRequest(query=Q_FRANCE_PARAPHRASE))
    assert second.cache.hit is False and second.cache.stored is True
    assert len(env.llm.calls) == 2

    metrics = await env.analytics.metrics()
    assert metrics["requests"] == 2 and metrics["cache_hits"] == 0 and metrics["cache_misses"] == 2


# ── cache scope (model / temperature / system prompt / embedding space) ──
async def test_model_temperature_and_system_prompt_isolate_cache_entries(fake_redis):
    env = build_service(fake=fake_redis)
    q = Q_FRANCE

    assert (await env.service.chat(ChatRequest(query=q))).cache.hit is False
    assert (await env.service.chat(ChatRequest(query=q, model="gpt-4o"))).cache.hit is False
    assert (await env.service.chat(ChatRequest(query=q, temperature=0.7))).cache.hit is False
    assert (await env.service.chat(ChatRequest(query=q, system_prompt="Answer like a pirate."))).cache.hit is False

    # The original scope is still cached and hits; none of the variants polluted it.
    hit = await env.service.chat(ChatRequest(query=q))
    assert hit.cache.hit is True
    assert len(env.llm.calls) == 4

    metrics = await env.analytics.metrics()
    assert metrics["requests"] == 5
    assert metrics["cache_hits"] == 1 and metrics["cache_misses"] == 4
    assert metrics["hit_rate"] == pytest.approx(0.2)


async def test_changing_embedding_space_invalidates_logical_matches(fake_redis):
    settings = make_settings()
    first_env = build_service(
        fake=fake_redis,
        settings=settings,
        embeddings=MockEmbeddings(dim=384),
    )
    await first_env.service.chat(ChatRequest(query=Q_FRANCE))

    # Same Redis, same query, but a different embedding model/signature -> different scope -> no false hit.
    other_llm = CountingLLM()
    second_service = SemanticCacheService(
        settings=settings,
        embeddings=MockEmbeddings(dim=64),
        llm=other_llm,
        cache=new_cache(fake_redis, settings),
        analytics=AnalyticsStore(None, enabled=False),
        pricing=PricingTable(),
    )
    response = await second_service.chat(ChatRequest(query=Q_FRANCE))
    assert response.cache.hit is False and response.cache.stored is True
    assert len(other_llm.calls) == 1
    # The old-embedding entry is still there but is invisible to the new embedding space.
    assert (await new_cache(fake_redis, settings).stats())["total_entries"] == 2


# ── bypass / fallback behaviour ──────────────────────────────────────────
async def test_cache_false_bypasses_lookup_and_store(fake_redis):
    env = build_service(fake=fake_redis)

    bypassed = await env.service.chat(ChatRequest(query=Q_FRANCE, cache=False))
    assert bypassed.cache.hit is False
    assert bypassed.cache.bypassed is True
    assert bypassed.cache.bypass_reason == "disabled_by_request"
    assert bypassed.cache.stored is False
    assert bypassed.latency.embedding_ms == 0.0
    assert bypassed.usage.total > 0

    # Nothing was stored by the bypassed call, so the next normal call misses and populates the cache.
    normal = await env.service.chat(ChatRequest(query=Q_FRANCE))
    assert normal.cache.hit is False and normal.cache.bypassed is False and normal.cache.stored is True
    hit = await env.service.chat(ChatRequest(query=Q_FRANCE))
    assert hit.cache.hit is True

    assert len(env.llm.calls) == 2
    metrics = await env.analytics.metrics()
    assert metrics["cache_bypasses"] == 1
    assert metrics["cache_hits"] == 1 and metrics["cache_misses"] == 2


async def test_cache_disabled_globally_always_calls_the_llm(fake_redis):
    settings = make_settings(cache_enabled=False)
    env = build_service(fake=fake_redis, settings=settings)

    first = await env.service.chat(ChatRequest(query=Q_FRANCE))
    second = await env.service.chat(ChatRequest(query=Q_FRANCE))
    for response in (first, second):
        assert response.cache.hit is False
        assert response.cache.bypassed is True
        assert response.cache.bypass_reason == "cache_disabled"
        assert response.cache.stored is False
        assert response.latency.embedding_ms == 0.0
        assert response.latency.cache_lookup_ms == 0.0
    assert len(env.llm.calls) == 2
    assert (await env.cache.stats())["total_entries"] == 0
    metrics = await env.analytics.metrics()
    assert metrics["cache_bypasses"] == 2 and metrics["cache_misses"] == 2


async def test_missing_cache_component_bypasses_gracefully(fake_redis):
    settings = make_settings()
    llm = CountingLLM()
    service = SemanticCacheService(
        settings=settings,
        embeddings=MockEmbeddings(),
        llm=llm,
        cache=None,
        analytics=AnalyticsStore(None, enabled=False),
        pricing=PricingTable(),
    )
    response = await service.chat(ChatRequest(query=Q_FRANCE))
    assert response.cache.hit is False
    assert response.cache.bypassed is True and response.cache.bypass_reason == "cache_unavailable"
    assert response.cache.stored is False
    assert len(llm.calls) == 1


async def test_redis_lookup_failure_falls_back_to_the_llm(fake_redis):
    settings = make_settings()
    flaky = FlakyCache(new_cache(fake_redis, settings), fail_lookup=True, fail_store=True)
    env = build_service(fake=fake_redis, settings=settings, cache=flaky)

    response = await env.service.chat(ChatRequest(query=Q_FRANCE))
    assert response.cache.hit is False
    assert response.cache.bypassed is True
    assert response.cache.bypass_reason == "cache_lookup_failed"
    assert response.cache.stored is False
    assert response.answer.startswith("[mock:gpt-4o-mini]")
    assert len(env.llm.calls) == 1

    metrics = await env.analytics.metrics()
    assert metrics["requests"] == 1 and metrics["errors"] == 0
    assert metrics["cache_misses"] == 1 and metrics["cache_bypasses"] == 1
    assert metrics["tokens"]["consumed"] == response.usage.total


async def test_redis_store_failure_still_returns_the_answer(fake_redis):
    settings = make_settings()
    flaky = FlakyCache(new_cache(fake_redis, settings), fail_lookup=False, fail_store=True)
    env = build_service(fake=fake_redis, settings=settings, cache=flaky)

    first = await env.service.chat(ChatRequest(query=Q_FRANCE))
    second = await env.service.chat(ChatRequest(query=Q_FRANCE))
    for response in (first, second):
        assert response.cache.hit is False
        assert response.cache.bypassed is False  # lookup succeeded
        assert response.cache.stored is False  # store failed silently
    assert len(env.llm.calls) == 2
    metrics = await env.analytics.metrics()
    assert metrics["cache_misses"] == 2 and metrics["cache_bypasses"] == 0 and metrics["errors"] == 0


async def test_embedding_failure_bypasses_the_cache(fake_redis):
    embeddings = FailingEmbeddings()
    env = build_service(fake=fake_redis, embeddings=embeddings)

    for _ in range(2):
        response = await env.service.chat(ChatRequest(query=Q_FRANCE))
        assert response.cache.hit is False
        assert response.cache.bypassed is True
        assert response.cache.bypass_reason == "embedding_failed"
        assert response.cache.stored is False
        # The failed embedding attempt is timed, but no cache lookup is performed.
        assert response.latency.embedding_ms >= 0.0
        assert response.latency.cache_lookup_ms == 0.0
        assert response.usage.total > 0
    assert embeddings.calls == 2
    assert len(env.llm.calls) == 2

    metrics = await env.analytics.metrics()
    assert metrics["cache_misses"] == 2 and metrics["cache_bypasses"] == 2 and metrics["errors"] == 0


async def test_llm_failure_records_an_error_and_propagates(fake_redis):
    llm = CountingLLM(exc=LLMProviderError("upstream 503"))
    env = build_service(fake=fake_redis, llm=llm)

    with pytest.raises(LLMProviderError, match="upstream 503"):
        await env.service.chat(ChatRequest(query=Q_FRANCE))

    metrics = await env.analytics.metrics()
    assert metrics["requests"] == 1
    assert metrics["completed"] == 0 and metrics["errors"] == 1
    assert metrics["cache_hits"] == 0 and metrics["cache_misses"] == 0 and metrics["hit_rate"] == 0.0
    assert metrics["tokens"]["consumed"] == 0
    assert (await env.cache.stats())["total_entries"] == 0

    records = list(env.analytics._memory)  # noqa: SLF001 - inspecting the in-memory buffer in a unit test
    assert records[0].status == "error"
    assert "LLMProviderError: upstream 503" in (records[0].error or "")


async def test_unexpected_llm_exception_is_wrapped_as_provider_error(fake_redis):
    env = build_service(fake=fake_redis, llm=CountingLLM(exc=RuntimeError("socket closed")))
    with pytest.raises(LLMProviderError, match="socket closed"):
        await env.service.chat(ChatRequest(query=Q_FRANCE))
    metrics = await env.analytics.metrics()
    assert metrics["errors"] == 1


# ── analytics aggregation ────────────────────────────────────────────────
async def test_metrics_breakdown_by_namespace(fake_redis):
    env = build_service(fake=fake_redis)

    await env.service.chat(ChatRequest(query=Q_FRANCE, namespace="alpha"))
    await env.service.chat(ChatRequest(query=Q_FRANCE_PARAPHRASE, namespace="alpha"))
    await env.service.chat(ChatRequest(query=Q_FRANCE, namespace="beta"))

    everything = await env.analytics.metrics()
    assert everything["requests"] == 3 and everything["cache_hits"] == 1 and everything["cache_misses"] == 2
    assert set(everything["by_namespace"]) == {"alpha", "beta"}

    alpha = everything["by_namespace"]["alpha"]
    assert alpha["requests"] == 2 and alpha["cache_hits"] == 1 and alpha["cache_misses"] == 1
    assert alpha["hit_rate"] == 0.5 and alpha["tokens"]["saved"] > 0 and alpha["cost_usd"]["savings"] > 0

    beta = everything["by_namespace"]["beta"]
    assert beta["requests"] == 1 and beta["cache_hits"] == 0 and beta["cache_misses"] == 1
    assert beta["tokens"]["saved"] == 0 and beta["cost_usd"]["savings"] == 0.0

    only_alpha = await env.analytics.metrics(namespace="alpha")
    assert only_alpha["requests"] == 2
    assert set(only_alpha["by_namespace"]) == {"alpha"}
    assert only_alpha["latency_ms"]["hit"]["avg"] >= 0.0


async def test_metrics_reset_clears_history(fake_redis):
    env = build_service(fake=fake_redis)
    await env.service.chat(ChatRequest(query=Q_FRANCE))
    await env.analytics.reset()
    metrics = await env.analytics.metrics()
    assert metrics["requests"] == 0 and metrics["hit_rate"] == 0.0
    assert metrics["by_namespace"] == {}
    assert metrics["latency_ms"]["total"] == {"avg": 0.0, "p50": 0.0, "p95": 0.0}
