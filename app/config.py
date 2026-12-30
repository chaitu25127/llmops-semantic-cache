"""Application settings loaded from environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── App ──────────────────────────────────────────────────────────────
    app_name: str = "semantic-cache-llmops"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    # ── Redis (semantic cache) ───────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    redis_timeout_seconds: float = Field(default=2.0, gt=0)

    # ── PostgreSQL (analytics) ───────────────────────────────────────────
    postgres_dsn: str = "postgresql+asyncpg://semcache:semcache@localhost:5432/semcache"
    analytics_enabled: bool = True

    # ── Cache behaviour ──────────────────────────────────────────────────
    cache_enabled: bool = True
    cache_key_prefix: str = "semcache"
    default_namespace: str = "default"
    similarity_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_ttl_min_seconds: int = Field(default=10, ge=1)
    cache_ttl_max_seconds: int = Field(default=604800, ge=1)
    cache_max_entries_per_namespace: int = Field(default=1000, ge=1)

    # ── LLM provider (OpenAI-compatible chat completions) ────────────────
    # mock       -> deterministic offline LLM
    # openai     -> any OpenAI-compatible endpoint (OPENAI_BASE_URL / OPENAI_API_KEY)
    # openrouter -> OpenRouter (https://openrouter.ai); defaults to free models
    llm_provider: Literal["mock", "openai", "openrouter"] = "mock"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    # OpenRouter credentials / endpoint (OpenRouter is OpenAI-compatible).
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Optional attribution headers recommended by OpenRouter (HTTP-Referer / X-Title).
    openrouter_site_url: str = ""
    openrouter_app_title: str = "LLMOps Semantic Cache"
    # Model name. Empty/unset resolves to "openrouter/free" for llm_provider=openrouter
    # (auto-router across free models) and "gpt-4o-mini" for mock/openai.
    llm_model: str = Field(default="", validate_default=True)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=1, ge=0, le=5)
    mock_llm_delay_ms: int = Field(default=0, ge=0, le=60000)

    @field_validator("llm_model", mode="before")
    @classmethod
    def _default_llm_model(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            provider = info.data.get("llm_provider")
            return "openrouter/free" if provider == "openrouter" else "gpt-4o-mini"
        return value.strip() if isinstance(value, str) else value

    # ── Embedding provider ───────────────────────────────────────────────
    embedding_provider: Literal["mock", "sentence_transformers", "openai"] = "mock"
    # Vector size used by the mock embedder only.
    embedding_dim: int = Field(default=384, ge=8, le=8192)
    # Model id used when embedding_provider=sentence_transformers.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Model id used when embedding_provider=openai.
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_timeout_seconds: float = Field(default=15.0, gt=0)

    # ── Cost model ───────────────────────────────────────────────────────
    # JSON overrides, USD per 1M tokens: {"model": [input, output], ...}
    pricing_json: str | None = None

    @model_validator(mode="after")
    def _validate_ranges(self) -> "Settings":
        if self.cache_ttl_min_seconds > self.cache_ttl_max_seconds:
            raise ValueError("CACHE_TTL_MIN_SECONDS must be <= CACHE_TTL_MAX_SECONDS")
        if not self.default_namespace or len(self.default_namespace) > 64:
            raise ValueError("DEFAULT_NAMESPACE must be 1-64 characters")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
