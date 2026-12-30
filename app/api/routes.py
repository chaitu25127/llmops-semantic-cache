"""HTTP endpoints: chat, cache introspection/invalidation, metrics and health."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from ..analytics.store import AnalyticsStore
from ..cache.store import RedisSemanticCache
from ..schemas import (
    NAMESPACE_PATTERN,
    CacheEntriesResponse,
    CacheEntrySummary,
    CacheStatsResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    InvalidateRequest,
    InvalidateResponse,
    MetricsResetResponse,
)
from ..service import SemanticCacheService

router = APIRouter()


def _service(request: Request) -> SemanticCacheService:
    return request.app.state.service


def _cache(request: Request) -> RedisSemanticCache:
    return request.app.state.cache


def _analytics(request: Request) -> AnalyticsStore:
    return request.app.state.analytics


# ── Health ───────────────────────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    cache: RedisSemanticCache = request.app.state.cache
    analytics: AnalyticsStore = request.app.state.analytics

    redis_ok = await cache.ping() if cache is not None else False
    return {
        "status": "ok" if redis_ok else "degraded",
        "app": settings.app_name,
        "version": settings.app_version,
        "components": {
            "redis": redis_ok,
            "postgres": analytics.available if analytics is not None else False,
            "analytics_enabled": settings.analytics_enabled,
            "analytics_backend": analytics.backend if analytics is not None else "disabled",
            "analytics_init_error": analytics.init_error if analytics is not None else None,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embedding_provider": settings.embedding_provider,
            "embedding_signature": request.app.state.embeddings.signature,
            "cache_enabled": settings.cache_enabled,
        },
    }


# ── Chat (semantic-cached LLM call) ──────────────────────────────────────
@router.post("/v1/chat", response_model=ChatResponse, tags=["chat"])
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    return await _service(request).chat(payload)


# ── Cache introspection & invalidation ───────────────────────────────────
@router.get("/v1/cache/stats", response_model=CacheStatsResponse, tags=["cache"])
async def cache_stats(request: Request) -> dict[str, Any]:
    cache = _cache(request)
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache is not configured")
    try:
        return await cache.stats()
    except Exception as exc:  # noqa: BLE001 - surface Redis failure as 503
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc


@router.get("/v1/cache/entries", response_model=CacheEntriesResponse, tags=["cache"])
async def list_cache_entries(
    request: Request,
    namespace: str | None = Query(default=None, pattern=NAMESPACE_PATTERN),
    limit: int = Query(default=50, ge=1, le=500),
) -> CacheEntriesResponse:
    cache = _cache(request)
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache is not configured")
    ns = namespace or request.app.state.settings.default_namespace
    try:
        rows = await cache.list_entries(ns, limit=limit)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc
    return CacheEntriesResponse(
        namespace=ns,
        count=len(rows),
        entries=[CacheEntrySummary(**row) for row in rows],
    )


@router.post("/v1/cache/invalidate", response_model=InvalidateResponse, tags=["cache"])
async def invalidate_cache(payload: InvalidateRequest, request: Request) -> InvalidateResponse:
    cache = _cache(request)
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache is not configured")
    try:
        removed = await cache.invalidate(
            namespace=payload.namespace,
            entry_id=payload.entry_id,
            flush_all=payload.flush_all,
            model=payload.model,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc
    return InvalidateResponse(
        invalidated_entries=removed,
        flush_all=payload.flush_all,
        namespace=payload.namespace,
        entry_id=payload.entry_id,
        model=payload.model,
    )


# ── Metrics ──────────────────────────────────────────────────────────────
@router.get("/v1/metrics", tags=["metrics"])
async def metrics(
    request: Request,
    namespace: str | None = Query(default=None, pattern=NAMESPACE_PATTERN),
) -> dict[str, Any]:
    return await _analytics(request).metrics(namespace=namespace)


@router.post("/v1/metrics/reset", response_model=MetricsResetResponse, tags=["metrics"])
async def reset_metrics(request: Request) -> MetricsResetResponse:
    analytics = _analytics(request)
    await analytics.reset()
    return MetricsResetResponse(reset=True, analytics_backend=analytics.backend)
