"""Core semantic-cache orchestration: embed -> lookup -> (hit ? cached answer : LLM -> store)."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid

from .analytics.records import RequestRecord
from .analytics.store import AnalyticsStore
from .cache.store import CacheMatch, RedisSemanticCache
from .config import Settings
from .embeddings.base import EmbeddingProvider
from .llm.base import LLMClient, LLMProviderError
from .pricing import PricingTable
from .schemas import CacheInfo, ChatRequest, ChatResponse, LatencyInfo, TokenUsage

logger = logging.getLogger(__name__)


def build_scope(*, model: str, temperature: float, system_prompt: str, embedding_signature: str) -> str:
    """Cache scope: answers are only reused for the same model, temperature, system prompt and embedding space."""
    sys_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12] if system_prompt else "none"
    scope = f"{model}|t={temperature:.2f}|sys={sys_hash}|emb={embedding_signature}"
    if len(scope) > 250:
        scope = "sha256:" + hashlib.sha256(scope.encode("utf-8")).hexdigest()
    return scope


def clamp_ttl(requested: int | None, settings: Settings) -> int:
    value = settings.cache_ttl_seconds if requested is None else requested
    return max(settings.cache_ttl_min_seconds, min(settings.cache_ttl_max_seconds, value))


class SemanticCacheService:
    def __init__(
        self,
        *,
        settings: Settings,
        embeddings: EmbeddingProvider,
        llm: LLMClient,
        cache: RedisSemanticCache | None,
        analytics: AnalyticsStore,
        pricing: PricingTable,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.llm = llm
        self.cache = cache
        self.analytics = analytics
        self.pricing = pricing

    async def chat(self, req: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        request_id = uuid.uuid4().hex

        namespace = req.namespace or self.settings.default_namespace
        model = req.model or self.settings.llm_model
        temperature = self.settings.llm_temperature if req.temperature is None else req.temperature
        system_prompt = (req.system_prompt or "").strip()
        threshold = self.settings.similarity_threshold if req.threshold is None else req.threshold
        ttl_seconds = clamp_ttl(req.ttl_seconds, self.settings)
        scope = build_scope(
            model=model,
            temperature=temperature,
            system_prompt=system_prompt,
            embedding_signature=self.embeddings.signature,
        )

        # ── 1. Decide whether the cache can be used, and embed the query ──
        embedding: list[float] | None = None
        embedding_ms = 0.0
        bypass_reason: str | None = None
        cache_allowed = True

        if not self.settings.cache_enabled:
            cache_allowed = False
            bypass_reason = "cache_disabled"
        elif not req.cache:
            cache_allowed = False
            bypass_reason = "disabled_by_request"
        elif self.cache is None:
            cache_allowed = False
            bypass_reason = "cache_unavailable"

        if cache_allowed:
            t0 = time.perf_counter()
            try:
                embedding = await self.embeddings.embed(req.query)
            except Exception as exc:  # noqa: BLE001 - fall back to a direct LLM call
                logger.warning("Embedding generation failed; bypassing cache: %s: %s", type(exc).__name__, exc)
                embedding = None
                cache_allowed = False
                bypass_reason = "embedding_failed"
            embedding_ms = (time.perf_counter() - t0) * 1000.0

        # ── 2. Semantic cache lookup ──────────────────────────────────────
        cache_lookup_ms = 0.0
        match: CacheMatch | None = None
        if cache_allowed and embedding is not None and self.cache is not None:
            t0 = time.perf_counter()
            try:
                match = await self.cache.lookup(
                    namespace=namespace,
                    scope=scope,
                    embedding=embedding,
                    threshold=threshold,
                )
            except Exception as exc:  # noqa: BLE001 - cache failures must never break chat
                logger.warning("Cache lookup failed; falling back to LLM: %s: %s", type(exc).__name__, exc)
                match = None
                cache_allowed = False
                bypass_reason = "cache_lookup_failed"
            cache_lookup_ms = (time.perf_counter() - t0) * 1000.0

        # ── 3a. Cache hit: return the reused answer without calling the LLM ─
        if match is not None:
            entry = match.entry
            total_ms = (time.perf_counter() - started) * 1000.0
            await self.analytics.record(
                RequestRecord(
                    request_id=request_id,
                    namespace=namespace,
                    model=model,
                    scope=scope,
                    query=req.query,
                    cache_hit=True,
                    cache_bypassed=False,
                    similarity=match.similarity,
                    matched_entry_id=entry.id,
                    total_tokens=0,
                    saved_tokens=entry.total_tokens,
                    estimated_cost_usd=0.0,
                    estimated_savings_usd=entry.estimated_cost_usd,
                    threshold=threshold,
                    embedding_ms=embedding_ms,
                    cache_lookup_ms=cache_lookup_ms,
                    llm_ms=0.0,
                    total_ms=total_ms,
                )
            )
            return ChatResponse(
                request_id=request_id,
                answer=entry.response,
                model=model,
                namespace=namespace,
                cache=CacheInfo(
                    hit=True,
                    similarity=round(match.similarity, 4),
                    matched_query=entry.query,
                    matched_entry_id=entry.id,
                    threshold=threshold,
                    lookup_ms=round(cache_lookup_ms, 3),
                    bypassed=False,
                    bypass_reason=None,
                    stored=False,
                ),
                usage=TokenUsage(prompt=0, completion=0, total=0, saved=entry.total_tokens),
                estimated_cost_usd=0.0,
                estimated_savings_usd=entry.estimated_cost_usd,
                latency=LatencyInfo(
                    total_ms=round(total_ms, 3),
                    embedding_ms=round(embedding_ms, 3),
                    cache_lookup_ms=round(cache_lookup_ms, 3),
                    llm_ms=0.0,
                ),
            )

        # ── 3b. Cache miss: call the LLM ──────────────────────────────────
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": req.query})

        t0 = time.perf_counter()
        try:
            result = await self.llm.complete(model=model, messages=messages, temperature=temperature)
        except Exception as exc:  # noqa: BLE001 - normalise every provider failure
            llm_ms = (time.perf_counter() - t0) * 1000.0
            total_ms = (time.perf_counter() - started) * 1000.0
            logger.warning("LLM call failed for request %s: %s: %s", request_id, type(exc).__name__, exc)
            await self.analytics.record(
                RequestRecord(
                    request_id=request_id,
                    namespace=namespace,
                    model=model,
                    scope=scope,
                    query=req.query,
                    status="error",
                    cache_hit=False,
                    cache_bypassed=bypass_reason is not None,
                    threshold=threshold,
                    embedding_ms=embedding_ms,
                    cache_lookup_ms=cache_lookup_ms,
                    llm_ms=llm_ms,
                    total_ms=total_ms,
                    error=f"{type(exc).__name__}: {exc}"[:1000],
                )
            )
            if isinstance(exc, LLMProviderError):
                raise
            raise LLMProviderError(f"LLM call failed: {exc}") from exc

        llm_ms = (time.perf_counter() - t0) * 1000.0
        cost = self.pricing.estimate_cost(model, result.prompt_tokens, result.completion_tokens)

        # ── 4. Store the fresh answer in the semantic cache (best effort) ──
        stored = False
        if cache_allowed and embedding is not None and self.cache is not None:
            try:
                await self.cache.store(
                    namespace=namespace,
                    scope=scope,
                    query=req.query,
                    response=result.content,
                    embedding=embedding,
                    model=model,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    total_tokens=result.total_tokens,
                    estimated_cost_usd=cost,
                    ttl_seconds=ttl_seconds,
                )
                stored = True
            except Exception as exc:  # noqa: BLE001 - the answer is still returned on cache write failure
                logger.warning("Failed to store answer in cache: %s: %s", type(exc).__name__, exc)

        total_ms = (time.perf_counter() - started) * 1000.0
        await self.analytics.record(
            RequestRecord(
                request_id=request_id,
                namespace=namespace,
                model=model,
                scope=scope,
                query=req.query,
                cache_hit=False,
                cache_bypassed=bypass_reason is not None,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
                saved_tokens=0,
                estimated_cost_usd=cost,
                estimated_savings_usd=0.0,
                threshold=threshold,
                embedding_ms=embedding_ms,
                cache_lookup_ms=cache_lookup_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
            )
        )
        return ChatResponse(
            request_id=request_id,
            answer=result.content,
            model=model,
            namespace=namespace,
            cache=CacheInfo(
                hit=False,
                threshold=threshold,
                lookup_ms=round(cache_lookup_ms, 3),
                bypassed=bypass_reason is not None,
                bypass_reason=bypass_reason,
                stored=stored,
            ),
            usage=TokenUsage(
                prompt=result.prompt_tokens,
                completion=result.completion_tokens,
                total=result.total_tokens,
                saved=0,
            ),
            estimated_cost_usd=cost,
            estimated_savings_usd=0.0,
            latency=LatencyInfo(
                total_ms=round(total_ms, 3),
                embedding_ms=round(embedding_ms, 3),
                cache_lookup_ms=round(cache_lookup_ms, 3),
                llm_ms=round(llm_ms, 3),
            ),
        )
