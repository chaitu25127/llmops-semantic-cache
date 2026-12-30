"""LLM provider factory driven by Settings.llm_provider."""

from __future__ import annotations

from ..config import Settings
from .base import LLMClient
from .mock import MockLLM
from .openai_client import OpenAICompatibleLLM


def create_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider
    if provider == "mock":
        return MockLLM(delay_ms=settings.mock_llm_delay_ms)
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=openai requires OPENAI_API_KEY to be set "
                "(use LLM_PROVIDER=mock for the offline demo)."
            )
        return OpenAICompatibleLLM(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY to be set "
                "(create a free key at https://openrouter.ai/keys; use LLM_PROVIDER=mock for the offline demo)."
            )
        extra_headers: dict[str, str] = {}
        if settings.openrouter_site_url.strip():
            extra_headers["HTTP-Referer"] = settings.openrouter_site_url.strip()
        if settings.openrouter_app_title.strip():
            extra_headers["X-Title"] = settings.openrouter_app_title.strip()
        return OpenAICompatibleLLM(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            extra_headers=extra_headers,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
