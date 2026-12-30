"""HTTP-level tests driving the real FastAPI app in-process (ASGI) with fake Redis and mocked LLM."""

import pytest

from app.analytics.store import AnalyticsStore
from app.llm.base import LLMProviderError
from tests.helpers import FakeHTTPLLM, api_client

Q_FRANCE = "What is the capital of France?"
Q_FRANCE_PARAPHRASE = "Tell me the capital of France."
Q_UNRELATED = "How do banks calculate compound interest?"


class BrokenCache:
    """Simulates an unreachable Redis while the API stays up."""

    async def ping(self) -> bool:
        return False

    async def lookup(self, **kwargs):
        raise ConnectionError("redis down")

    async def store(self, **kwargs):
        raise ConnectionError("redis down")

    async def stats(self):
        raise ConnectionError("redis down")

    async def list_entries(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def invalidate(self, **kwargs):
        raise ConnectionError("redis down")

    async def aclose(self) -> None:
        return None


# ── health ───────────────────────────────────────────────────────────────
async def test_health_and_openapi():
    async with api_client() as client:
        response = await client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        components = body["components"]
        assert components["redis"] is True
        assert components["postgres"] is False
        assert components["analytics_backend"] == "memory"
        assert components["analytics_enabled"] is False
        assert components["llm_provider"] == "mock"
        assert components["embedding_provider"] == "mock"
        assert components["embedding_signature"] == "mock:384"
        assert components["cache_enabled"] is True
        assert components["analytics_init_error"] is None

        schema = await client.get("/openapi.json")
        assert schema.status_code == 200
        paths = schema.json()["paths"]
        for path in ("/health", "/v1/chat", "/v1/cache/stats", "/v1/cache/entries", "/v1/cache/invalidate", "/v1/metrics", "/v1/metrics/reset"):
            assert path in paths


# ── chat + metrics happy path ────────────────────────────────────────────
async def test_chat_miss_then_paraphrase_hit_and_metrics():
    async with api_client() as client:
        first_resp = await client.post("/v1/chat", json={"query": Q_FRANCE})
        assert first_resp.status_code == 200
        first = first_resp.json()

        assert first["namespace"] == "default"
        assert first["model"] == "gpt-4o-mini"
        assert first["cache"] == {
            "hit": False,
            "similarity": None,
            "matched_query": None,
            "matched_entry_id": None,
            "threshold": 0.85,
            "lookup_ms": first["cache"]["lookup_ms"],
            "bypassed": False,
            "bypass_reason": None,
            "stored": True,
        }
        assert first["usage"]["total"] == first["usage"]["prompt"] + first["usage"]["completion"] > 0
        assert first["usage"]["saved"] == 0
        assert first["estimated_cost_usd"] > 0 and first["estimated_savings_usd"] == 0.0
        assert set(first["latency"]) == {"total_ms", "embedding_ms", "cache_lookup_ms", "llm_ms"}
        assert first["answer"].startswith("[mock:gpt-4o-mini]")
        assert len(first["request_id"]) == 32

        second_resp = await client.post("/v1/chat", json={"query": Q_FRANCE_PARAPHRASE})
        assert second_resp.status_code == 200
        second = second_resp.json()
        assert second["cache"]["hit"] is True
        assert second["cache"]["stored"] is False
        assert second["cache"]["bypassed"] is False
        assert second["cache"]["matched_query"] == Q_FRANCE
        assert second["cache"]["matched_entry_id"]
        assert second["cache"]["similarity"] == pytest.approx(1.0, abs=1e-4)
        assert second["answer"] == first["answer"]
        assert second["usage"] == {"prompt": 0, "completion": 0, "total": 0, "saved": first["usage"]["total"]}
        assert second["estimated_cost_usd"] == 0.0
        assert second["estimated_savings_usd"] == pytest.approx(first["estimated_cost_usd"])
        assert second["latency"]["llm_ms"] == 0.0
        assert second["request_id"] != first["request_id"]

        third = (await client.post("/v1/chat", json={"query": Q_UNRELATED})).json()
        assert third["cache"]["hit"] is False and third["cache"]["stored"] is True

        metrics = (await client.get("/v1/metrics")).json()
        assert metrics["requests"] == 3 and metrics["completed"] == 3 and metrics["errors"] == 0
        assert metrics["cache_hits"] == 1 and metrics["cache_misses"] == 2 and metrics["cache_bypasses"] == 0
        assert metrics["hit_rate"] == pytest.approx(0.3333)
        assert metrics["tokens"]["consumed"] == first["usage"]["total"] + third["usage"]["total"]
        assert metrics["tokens"]["saved"] == first["usage"]["total"]
        assert metrics["tokens"]["baseline_without_cache"] == 2 * first["usage"]["total"] + third["usage"]["total"]
        assert metrics["cost_usd"]["actual"] == pytest.approx(first["estimated_cost_usd"] + third["estimated_cost_usd"])
        assert metrics["cost_usd"]["savings"] == pytest.approx(first["estimated_cost_usd"])
        assert metrics["cost_usd"]["baseline_without_cache"] == pytest.approx(2 * first["estimated_cost_usd"] + third["estimated_cost_usd"])
        for key in ("total", "hit", "miss"):
            assert set(metrics["latency_ms"][key]) == {"avg", "p50", "p95"}
        assert set(metrics["by_namespace"]) == {"default"}
        assert metrics["by_namespace"]["default"]["requests"] == 3

        stats = (await client.get("/v1/cache/stats")).json()
        assert stats["total_entries"] == 2
        assert stats["namespaces"] == {"default": {"entries": 2, "max_entries": 100}}
        assert stats["max_entries_per_namespace"] == 100


# ── validation ───────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "hi", "threshold": 0},
        {"query": "hi", "threshold": -0.5},
        {"query": "hi", "threshold": 1.5},
        {"query": "hi", "unknown_field": 1},
        {"query": "hi", "namespace": "bad namespace!"},
        {"query": "hi", "namespace": ""},
        {"query": "hi", "ttl_seconds": 0},
        {"query": "hi", "temperature": 3},
        {"query": "hi", "model": ""},
        {"query": "hi", "cache": "maybe"},
    ],
)
async def test_chat_validation_rejects_bad_payloads(payload):
    async with api_client() as client:
        response = await client.post("/v1/chat", json=payload)
        assert response.status_code == 422
        assert (await client.get("/v1/metrics")).json()["requests"] == 0


# ── namespaces + metrics filter ──────────────────────────────────────────
async def test_namespaces_are_isolated_and_metrics_can_be_filtered():
    async with api_client() as client:
        r1 = (await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "shop-bot"})).json()
        assert r1["cache"]["hit"] is False and r1["cache"]["stored"] is True and r1["namespace"] == "shop-bot"

        r2 = (await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "hr-bot"})).json()
        assert r2["cache"]["hit"] is False and r2["cache"]["stored"] is True

        r3 = (await client.post("/v1/chat", json={"query": Q_FRANCE_PARAPHRASE, "namespace": "shop-bot"})).json()
        assert r3["cache"]["hit"] is True and r3["namespace"] == "shop-bot"

        everything = (await client.get("/v1/metrics")).json()
        assert everything["requests"] == 3 and everything["cache_hits"] == 1
        assert set(everything["by_namespace"]) == {"shop-bot", "hr-bot"}

        shop = (await client.get("/v1/metrics", params={"namespace": "shop-bot"})).json()
        assert shop["requests"] == 2 and shop["cache_hits"] == 1 and shop["cache_misses"] == 1
        assert set(shop["by_namespace"]) == {"shop-bot"}

        hr = (await client.get("/v1/metrics", params={"namespace": "hr-bot"})).json()
        assert hr["requests"] == 1 and hr["cache_hits"] == 0 and hr["tokens"]["saved"] == 0

        stats = (await client.get("/v1/cache/stats")).json()
        assert stats["namespaces"]["shop-bot"]["entries"] == 1
        assert stats["namespaces"]["hr-bot"]["entries"] == 1
        assert stats["total_entries"] == 2

        assert (await client.get("/v1/metrics", params={"namespace": "bad namespace!"})).status_code == 422


# ── cache introspection + invalidation ───────────────────────────────────
async def test_cache_entries_listing_and_invalidation_endpoints():
    async with api_client() as client:
        first = (await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "docs"})).json()
        second = (await client.post("/v1/chat", json={"query": Q_UNRELATED, "namespace": "docs"})).json()
        other = (await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "other"})).json()
        assert first["cache"]["stored"] and second["cache"]["stored"] and other["cache"]["stored"]

        listing = (await client.get("/v1/cache/entries", params={"namespace": "docs"})).json()
        assert listing["namespace"] == "docs" and listing["count"] == 2
        # Most recently used first: second stored last.
        assert [e["query"] for e in listing["entries"]] == [Q_UNRELATED, Q_FRANCE]
        entry = listing["entries"][0]
        assert set(entry) == {
            "id", "query", "model", "scope", "prompt_tokens", "completion_tokens", "total_tokens",
            "estimated_cost_usd", "ttl_seconds", "created_at", "last_accessed_at",
        }
        assert entry["ttl_seconds"] == 3600 and entry["model"] == "gpt-4o-mini"

        # Touch the France entry via a hit so it becomes the most recently used one.
        hit = (await client.post("/v1/chat", json={"query": Q_FRANCE_PARAPHRASE, "namespace": "docs"})).json()
        assert hit["cache"]["hit"] is True
        listing = (await client.get("/v1/cache/entries", params={"namespace": "docs"})).json()
        assert [e["query"] for e in listing["entries"]] == [Q_FRANCE, Q_UNRELATED]
        france_entry_id = listing["entries"][0]["id"]

        limited = (await client.get("/v1/cache/entries", params={"namespace": "docs", "limit": 1})).json()
        assert limited["count"] == 1 and limited["entries"][0]["id"] == france_entry_id
        assert (await client.get("/v1/cache/entries", params={"limit": 0})).status_code == 422
        assert (await client.get("/v1/cache/entries", params={"limit": 501})).status_code == 422
        assert (await client.get("/v1/cache/entries", params={"namespace": "empty"})).json() == {
            "namespace": "empty", "count": 0, "entries": [],
        }

        # Invalidate one entry.
        response = await client.post("/v1/cache/invalidate", json={"entry_id": france_entry_id})
        assert response.status_code == 200
        assert response.json() == {
            "invalidated_entries": 1, "flush_all": False, "namespace": None,
            "entry_id": france_entry_id, "model": None,
        }
        listing = (await client.get("/v1/cache/entries", params={"namespace": "docs"})).json()
        assert [e["query"] for e in listing["entries"]] == [Q_UNRELATED]

        # Invalidating the same id again reports 0.
        again = (await client.post("/v1/cache/invalidate", json={"entry_id": france_entry_id})).json()
        assert again["invalidated_entries"] == 0

        # Purge the namespace; the other namespace is untouched.
        purged = (await client.post("/v1/cache/invalidate", json={"namespace": "docs"})).json()
        assert purged == {
            "invalidated_entries": 1, "flush_all": False, "namespace": "docs", "entry_id": None, "model": None,
        }
        stats = (await client.get("/v1/cache/stats")).json()
        assert stats["total_entries"] == 1 and set(stats["namespaces"]) == {"other"}

        # Flush everything.
        flushed = (await client.post("/v1/cache/invalidate", json={"flush_all": True})).json()
        assert flushed["invalidated_entries"] == 1 and flushed["flush_all"] is True
        assert (await client.get("/v1/cache/stats")).json()["total_entries"] == 0

        # The France answer is gone, so asking again calls the LLM and stores a fresh entry.
        after = (await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "docs"})).json()
        assert after["cache"]["hit"] is False and after["cache"]["stored"] is True


async def test_invalidation_filtered_by_model():
    async with api_client() as client:
        await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "models", "model": "model-a"})
        await client.post("/v1/chat", json={"query": Q_UNRELATED, "namespace": "models", "model": "model-b"})

        response = await client.post("/v1/cache/invalidate", json={"namespace": "models", "model": "model-a"})
        assert response.status_code == 200
        assert response.json()["invalidated_entries"] == 1
        assert response.json()["model"] == "model-a"

        listing = (await client.get("/v1/cache/entries", params={"namespace": "models"})).json()
        assert [e["model"] for e in listing["entries"]] == ["model-b"]

        response = await client.post("/v1/cache/invalidate", json={"namespace": "models", "model": "model-b"})
        assert response.json()["invalidated_entries"] == 1
        assert (await client.get("/v1/cache/stats")).json()["total_entries"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"flush_all": True, "namespace": "ns"},
        {"flush_all": True, "entry_id": "abc"},
        {"flush_all": True, "model": "gpt-4o-mini"},
        {"entry_id": "abc", "namespace": "ns"},
        {"entry_id": "abc", "model": "gpt-4o-mini"},
        {"namespace": "ns", "bogus": True},
        {"namespace": "bad namespace!"},
        {"entry_id": ""},
        {"namespace": "ns", "model": "   "},
    ],
)
async def test_invalidate_validation(payload):
    async with api_client() as client:
        response = await client.post("/v1/cache/invalidate", json=payload)
        assert response.status_code == 422


# ── metrics reset ────────────────────────────────────────────────────────
async def test_metrics_reset():
    async with api_client() as client:
        await client.post("/v1/chat", json={"query": Q_FRANCE})
        await client.post("/v1/chat", json={"query": Q_FRANCE_PARAPHRASE})
        assert (await client.get("/v1/metrics")).json()["requests"] == 2

        reset = await client.post("/v1/metrics/reset")
        assert reset.status_code == 200
        assert reset.json() == {"reset": True, "analytics_backend": "memory"}

        metrics = (await client.get("/v1/metrics")).json()
        assert metrics["requests"] == 0 and metrics["cache_hits"] == 0 and metrics["by_namespace"] == {}

        # Resetting metrics does not touch the cache: the next paraphrase still hits.
        after = (await client.post("/v1/chat", json={"query": Q_FRANCE_PARAPHRASE})).json()
        assert after["cache"]["hit"] is True
        assert (await client.get("/v1/metrics")).json()["requests"] == 1


# ── bypass and failure handling over HTTP ────────────────────────────────
async def test_cache_false_and_cache_disabled_over_http():
    async with api_client() as client:
        bypassed = (await client.post("/v1/chat", json={"query": Q_FRANCE, "cache": False})).json()
        assert bypassed["cache"]["hit"] is False and bypassed["cache"]["bypassed"] is True
        assert bypassed["cache"]["bypass_reason"] == "disabled_by_request"
        assert bypassed["cache"]["stored"] is False

        normal = (await client.post("/v1/chat", json={"query": Q_FRANCE})).json()
        assert normal["cache"]["hit"] is False and normal["cache"]["stored"] is True

        disabled = (await client.post("/v1/chat", json={"query": Q_FRANCE})).json()
        assert disabled["cache"]["hit"] is True  # cache is enabled for this app

    async with api_client(cache_enabled=False) as client:
        for _ in range(2):
            body = (await client.post("/v1/chat", json={"query": Q_FRANCE})).json()
            assert body["cache"]["hit"] is False and body["cache"]["bypassed"] is True
            assert body["cache"]["bypass_reason"] == "cache_disabled" and body["cache"]["stored"] is False
        assert (await client.get("/v1/cache/stats")).json()["total_entries"] == 0
        assert (await client.get("/v1/metrics")).json()["cache_bypasses"] == 2


async def test_llm_failure_returns_502_and_is_counted_in_metrics():
    llm = FakeHTTPLLM(exc=LLMProviderError("upstream down"))
    async with api_client(llm=llm) as client:
        response = await client.post("/v1/chat", json={"query": Q_FRANCE})
        assert response.status_code == 502
        assert response.json() == {"detail": "LLM provider error: upstream down", "error_type": "llm_provider_error"}
        assert llm.calls == 1

        metrics = (await client.get("/v1/metrics")).json()
        assert metrics["requests"] == 1 and metrics["completed"] == 0 and metrics["errors"] == 1
        assert metrics["cache_hits"] == 0 and metrics["cache_misses"] == 0 and metrics["hit_rate"] == 0.0
        assert (await client.get("/v1/cache/stats")).json()["total_entries"] == 0

        # A healthy retry afterwards still works (the failed call cached nothing).
        healthy = FakeHTTPLLM()
        async with api_client(llm=healthy) as healthy_client:
            ok = await healthy_client.post("/v1/chat", json={"query": Q_FRANCE})
            assert ok.status_code == 200 and ok.json()["cache"]["stored"] is True


async def test_unreachable_redis_degrades_to_llm_fallback_without_breaking_chat():
    async with api_client(cache=BrokenCache()) as client:
        health = (await client.get("/health")).json()
        assert health["status"] == "degraded"
        assert health["components"]["redis"] is False

        response = await client.post("/v1/chat", json={"query": Q_FRANCE})
        assert response.status_code == 200
        body = response.json()
        assert body["cache"]["hit"] is False and body["cache"]["bypassed"] is True
        assert body["cache"]["bypass_reason"] == "cache_lookup_failed"
        assert body["cache"]["stored"] is False
        assert body["answer"].startswith("[mock:gpt-4o-mini]")

        metrics = (await client.get("/v1/metrics")).json()
        assert metrics["requests"] == 1 and metrics["errors"] == 0
        assert metrics["cache_misses"] == 1 and metrics["cache_bypasses"] == 1

        assert (await client.get("/v1/cache/stats")).status_code == 503
        assert (await client.get("/v1/cache/entries")).status_code == 503
        assert (await client.post("/v1/cache/invalidate", json={"namespace": "default"})).status_code == 503


async def test_mock_llm_latency_setting_is_applied():
    import time

    async with api_client(mock_llm_delay_ms=40) as client:
        started = time.perf_counter()
        first = (await client.post("/v1/chat", json={"query": Q_FRANCE})).json()
        elapsed_ms = (time.perf_counter() - started) * 1000
        # Windows timer resolution can wake asyncio.sleep(0.04) a few ms early.
        assert elapsed_ms >= 25
        assert first["latency"]["llm_ms"] >= 25
        second = (await client.post("/v1/chat", json={"query": Q_FRANCE_PARAPHRASE})).json()
        assert second["cache"]["hit"] is True
        assert second["latency"]["llm_ms"] == 0.0
        assert second["latency"]["total_ms"] < first["latency"]["total_ms"]


async def test_metrics_with_injected_memory_analytics_store():
    analytics = AnalyticsStore(None, enabled=False)
    async with api_client(analytics=analytics) as client:
        await client.post("/v1/chat", json={"query": Q_FRANCE, "namespace": "custom"})
        body = (await client.get("/v1/metrics", params={"namespace": "custom"})).json()
        assert body["requests"] == 1 and body["cache_misses"] == 1
        assert set(body["by_namespace"]) == {"custom"}
