"""Shared helpers for tests (not fixtures themselves)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncIterator

import fakeredis.aioredis
import httpx

from app.analytics.store import AnalyticsStore
from app.cache.store import RedisSemanticCache
from app.config import Settings
from app.embeddings.base import EmbeddingProvider
from app.embeddings.mock import MockEmbeddings
from app.llm.base import LLMClient, LLMResult
from app.llm.mock import MockLLM
from app.main import create_app
from app.pricing import PricingTable
from app.service import SemanticCacheService


def make_settings(**overrides: Any) -> Settings:
    """Settings with test-friendly defaults (no .env / environment leakage for these keys)."""
    defaults: dict[str, Any] = {
        "llm_provider": "mock",
        "embedding_provider": "mock",
        "analytics_enabled": False,
        "cache_enabled": True,
        "similarity_threshold": 0.85,
        "cache_ttl_seconds": 3600,
        "cache_ttl_min_seconds": 10,
        "cache_ttl_max_seconds": 604800,
        "cache_max_entries_per_namespace": 100,
        "mock_llm_delay_ms": 0,
        "openai_api_key": "",
        "pricing_json": None,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def new_fake_redis() -> fakeredis.aioredis.FakeRedis:
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


def new_cache(fake_redis: Any, settings: Settings, *, key_prefix: str = "test") -> RedisSemanticCache:
    return RedisSemanticCache(
        "redis://unused:6379/0",
        key_prefix=key_prefix,
        max_entries_per_namespace=settings.cache_max_entries_per_namespace,
        client=fake_redis,
    )


class CountingLLM(LLMClient):
    """Mock LLM that records every call; can also be made to fail."""

    name = "counting"

    def __init__(self, inner: LLMClient | None = None, exc: Exception | None = None) -> None:
        self.inner = inner or MockLLM()
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    async def complete(self, *, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> LLMResult:
        self.calls.append({"model": model, "messages": messages, "temperature": temperature})
        if self.exc is not None:
            raise self.exc
        return await self.inner.complete(model=model, messages=messages, temperature=temperature)

    async def aclose(self) -> None:
        await self.inner.aclose()


class FailingEmbeddings(EmbeddingProvider):
    name = "failing"
    signature = "failing:3"

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        raise RuntimeError("embedding backend unavailable")


class FlakyCache:
    """Wraps a cache and raises on lookup and/or store, simulating a Redis outage."""

    def __init__(self, inner: RedisSemanticCache, *, fail_lookup: bool = True, fail_store: bool = True) -> None:
        self._inner = inner
        self.fail_lookup = fail_lookup
        self.fail_store = fail_store

    async def lookup(self, **kwargs: Any):
        if self.fail_lookup:
            raise ConnectionError("redis down")
        return await self._inner.lookup(**kwargs)

    async def store(self, **kwargs: Any):
        if self.fail_store:
            raise ConnectionError("redis down")
        return await self._inner.store(**kwargs)


class FakeHTTPLLM(LLMClient):
    """Minimal LLM stub for API tests."""

    name = "fake-http"

    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.calls = 0

    async def complete(self, *, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> LLMResult:
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return LLMResult(content="stub answer", model=model, prompt_tokens=10, completion_tokens=5, total_tokens=15)


def build_service(
    *,
    fake: Any | None = None,
    settings: Settings | None = None,
    llm: Any | None = None,
    embeddings: EmbeddingProvider | None = None,
    cache: Any | None = None,
    analytics: AnalyticsStore | None = None,
    pricing: PricingTable | None = None,
) -> SimpleNamespace:
    """Assemble a SemanticCacheService with fakes for direct unit tests."""
    settings = settings or make_settings()
    fake = fake or new_fake_redis()
    if cache is None:
        cache = new_cache(fake, settings)
    if analytics is None:
        analytics = AnalyticsStore(None, enabled=False)
    if llm is None:
        llm = CountingLLM()
    if embeddings is None:
        embeddings = MockEmbeddings(settings.embedding_dim)
    if pricing is None:
        pricing = PricingTable()
    service = SemanticCacheService(
        settings=settings,
        embeddings=embeddings,
        llm=llm,
        cache=cache,
        analytics=analytics,
        pricing=pricing,
    )
    return SimpleNamespace(
        service=service,
        cache=cache,
        analytics=analytics,
        fake=fake,
        llm=llm,
        embeddings=embeddings,
        settings=settings,
        pricing=pricing,
    )


@asynccontextmanager
async def api_client(
    *,
    llm: Any | None = None,
    embeddings: EmbeddingProvider | None = None,
    analytics: AnalyticsStore | None = None,
    cache: Any | None = None,
    fake_redis: Any | None = None,
    **setting_overrides: Any,
) -> AsyncIterator[httpx.AsyncClient]:
    """Run the full FastAPI app in-process (lifespan + fakeredis) and yield an HTTP client."""
    settings = make_settings(**setting_overrides)
    fake = fake_redis or new_fake_redis()
    owns_fake = fake_redis is None
    if cache is None:
        cache = new_cache(fake, settings)
    if analytics is None:
        analytics = AnalyticsStore(None, enabled=False)
    app = create_app(settings, cache=cache, analytics=analytics, llm=llm, embeddings=embeddings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
    if owns_fake:
        await fake.aclose()
