"""Pydantic request / response schemas for the public API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NAMESPACE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"


# ── Chat ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "What is the capital of France?",
                "namespace": "support-bot",
                "threshold": 0.85,
                "ttl_seconds": 3600,
            }
        },
    )

    query: str = Field(min_length=1, max_length=8000, description="The user query to answer.")
    namespace: str | None = Field(
        default=None,
        pattern=NAMESPACE_PATTERN,
        description="Logical cache partition (e.g. per app or tenant). Defaults to DEFAULT_NAMESPACE.",
    )
    model: str | None = Field(default=None, min_length=1, max_length=128, description="Model name; defaults to LLM_MODEL.")
    system_prompt: str | None = Field(
        default=None, max_length=4000, description="Optional system prompt. Part of the cache scope."
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Sampling temperature; defaults to LLM_TEMPERATURE. Part of the cache scope.",
    )
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Minimum cosine similarity for a semantic cache hit. Defaults to SIMILARITY_THRESHOLD.",
    )
    ttl_seconds: int | None = Field(
        default=None,
        ge=1,
        description="TTL for a newly stored answer. Clamped to [CACHE_TTL_MIN_SECONDS, CACHE_TTL_MAX_SECONDS].",
    )
    cache: bool = Field(
        default=True,
        description="Set to false to bypass the cache for this request (no lookup and no store).",
    )

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value

    @field_validator("model")
    @classmethod
    def _strip_model(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip()
        if not value:
            raise ValueError("model must not be blank")
        return value


class CacheInfo(BaseModel):
    hit: bool
    similarity: float | None = Field(default=None, description="Cosine similarity of the best match (hits only).")
    matched_query: str | None = Field(default=None, description="Cached query that produced this hit.")
    matched_entry_id: str | None = None
    threshold: float = Field(description="Similarity threshold that was applied to this request.")
    lookup_ms: float = 0.0
    bypassed: bool = Field(default=False, description="True when the cache was not consulted or failed.")
    bypass_reason: str | None = Field(
        default=None,
        description="cache_disabled | disabled_by_request | embedding_failed | cache_lookup_failed | cache_unavailable",
    )
    stored: bool = Field(default=False, description="True when a cache-miss answer was written to the cache.")


class TokenUsage(BaseModel):
    prompt: int = Field(description="Prompt tokens consumed by the LLM for this request (0 on a cache hit).")
    completion: int = Field(description="Completion tokens produced by the LLM (0 on a cache hit).")
    total: int = Field(description="Total LLM tokens consumed by this request (0 on a cache hit).")
    saved: int = Field(description="Tokens avoided thanks to a cache hit (0 on a miss).")


class LatencyInfo(BaseModel):
    total_ms: float
    embedding_ms: float
    cache_lookup_ms: float
    llm_ms: float


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    model: str
    namespace: str
    cache: CacheInfo
    usage: TokenUsage
    estimated_cost_usd: float
    estimated_savings_usd: float
    latency: LatencyInfo


# ── Cache management ─────────────────────────────────────────────────────
class InvalidateRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"namespace": "support-bot"}},
    )

    namespace: str | None = Field(default=None, pattern=NAMESPACE_PATTERN)
    entry_id: str | None = Field(default=None, min_length=1, max_length=64)
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="With namespace: only invalidate entries created for this model.",
    )
    flush_all: bool = Field(default=False, description="Invalidate every entry in every namespace.")

    @field_validator("model")
    @classmethod
    def _strip_model(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip()
        if not value:
            raise ValueError("model must not be blank")
        return value

    @model_validator(mode="after")
    def _exactly_one_target(self) -> "InvalidateRequest":
        if self.flush_all:
            if self.namespace is not None or self.entry_id is not None or self.model is not None:
                raise ValueError("flush_all=true cannot be combined with namespace, entry_id or model")
            return self
        if self.entry_id is not None:
            if self.namespace is not None or self.model is not None:
                raise ValueError("entry_id cannot be combined with namespace or model")
            return self
        if self.namespace is not None:
            return self
        raise ValueError("Provide one of: namespace, entry_id, or flush_all=true")


class InvalidateResponse(BaseModel):
    invalidated_entries: int
    flush_all: bool = False
    namespace: str | None = None
    entry_id: str | None = None
    model: str | None = None


class CacheEntrySummary(BaseModel):
    id: str
    query: str
    model: str
    scope: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    ttl_seconds: int
    created_at: str
    last_accessed_at: str


class CacheEntriesResponse(BaseModel):
    namespace: str
    count: int
    entries: list[CacheEntrySummary]


class CacheStatsResponse(BaseModel):
    total_entries: int
    namespaces: dict[str, dict[str, int]]
    max_entries_per_namespace: int


class MetricsResetResponse(BaseModel):
    reset: bool
    analytics_backend: str


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    components: dict[str, Any]
