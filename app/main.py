"""FastAPI application entry point (``uvicorn app.main:app``)."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .analytics.store import AnalyticsStore
from .api.routes import router
from .cache.store import RedisSemanticCache
from .config import Settings, get_settings
from .embeddings.base import EmbeddingProvider
from .embeddings.factory import create_embeddings
from .llm.base import LLMClient, LLMProviderError
from .llm.factory import create_llm
from .pricing import PricingTable
from .service import SemanticCacheService

logger = logging.getLogger(__name__)

DESCRIPTION = """
A semantic caching layer that sits in front of any OpenAI-compatible LLM.

* **`POST /v1/chat`** – embed the query, look for a semantically similar cached answer in Redis
  (cosine similarity ≥ threshold), otherwise call the LLM, store the answer and log analytics.
* **`POST /v1/cache/invalidate`** – purge by entry id, namespace, namespace + model, or everything.
* **`GET /v1/cache/stats` / `GET /v1/cache/entries`** – inspect what is cached.
* **`GET /v1/metrics`** – hit rate, latency (avg / p50 / p95), tokens consumed vs saved, estimated cost savings.
* **`GET /health`** – component status (Redis, PostgreSQL, providers).
"""


async def _warmup_embeddings(embeddings: EmbeddingProvider) -> None:
    try:
        await embeddings.warmup()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - warmup is best effort; errors surface later per request
        logger.warning("Embedding warmup failed: %s: %s", type(exc).__name__, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings

    # Fail fast on an invalid PRICING_JSON before creating any clients.
    pricing = PricingTable.from_json(settings.pricing_json)

    cache: RedisSemanticCache | None = app.state.cache_override or RedisSemanticCache(
        settings.redis_url,
        key_prefix=settings.cache_key_prefix,
        max_entries_per_namespace=settings.cache_max_entries_per_namespace,
        timeout_seconds=settings.redis_timeout_seconds,
    )
    embeddings: EmbeddingProvider = app.state.embeddings_override or create_embeddings(settings)
    llm: LLMClient = app.state.llm_override or create_llm(settings)
    analytics: AnalyticsStore = app.state.analytics_override or AnalyticsStore(
        settings.postgres_dsn,
        enabled=settings.analytics_enabled,
    )

    # PostgreSQL is optional: init() degrades to an in-memory analytics buffer on failure.
    await analytics.init()
    warmup_task = asyncio.create_task(_warmup_embeddings(embeddings))

    app.state.cache = cache
    app.state.embeddings = embeddings
    app.state.llm = llm
    app.state.analytics = analytics
    app.state.service = SemanticCacheService(
        settings=settings,
        embeddings=embeddings,
        llm=llm,
        cache=cache,
        analytics=analytics,
        pricing=pricing,
    )

    try:
        yield
    finally:
        warmup_task.cancel()
        with suppress(asyncio.CancelledError):
            await warmup_task
        await llm.aclose()
        await embeddings.aclose()
        await analytics.close()
        if cache is not None:
            await cache.aclose()


def create_app(
    settings: Settings | None = None,
    *,
    cache: RedisSemanticCache | None = None,
    analytics: AnalyticsStore | None = None,
    llm: LLMClient | None = None,
    embeddings: EmbeddingProvider | None = None,
) -> FastAPI:
    """Build the FastAPI app. The keyword overrides exist for tests and embedding the service."""
    settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app = FastAPI(
        title="LLMOps Semantic Cache & Cost Optimization",
        description=DESCRIPTION,
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.cache_override = cache
    app.state.analytics_override = analytics
    app.state.llm_override = llm
    app.state.embeddings_override = embeddings
    app.include_router(router)

    @app.exception_handler(LLMProviderError)
    async def _llm_provider_error_handler(request: Request, exc: LLMProviderError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": f"LLM provider error: {exc}", "error_type": "llm_provider_error"},
        )

    return app


app = create_app()
