"""One analytics record per /v1/chat request."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class RequestRecord:
    request_id: str
    namespace: str
    model: str
    scope: str
    query: str
    status: str = "ok"  # "ok" | "error"
    cache_hit: bool = False
    cache_bypassed: bool = False
    similarity: float | None = None
    matched_entry_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    saved_tokens: int = 0
    estimated_cost_usd: float = 0.0
    estimated_savings_usd: float = 0.0
    threshold: float = 0.0
    embedding_ms: float = 0.0
    cache_lookup_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
