"""Embedding provider factory driven by Settings.embedding_provider."""

from __future__ import annotations

from ..config import Settings
from .base import EmbeddingProvider
from .mock import MockEmbeddings
from .openai_provider import OpenAIEmbeddings
from .sentence_transformer import SentenceTransformerEmbeddings


def create_embeddings(settings: Settings) -> EmbeddingProvider:
    provider = settings.embedding_provider
    if provider == "mock":
        return MockEmbeddings(dim=settings.embedding_dim)
    if provider == "sentence_transformers":
        return SentenceTransformerEmbeddings(model_name=settings.embedding_model)
    if provider == "openai":
        return OpenAIEmbeddings(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_embedding_model,
            timeout=settings.embedding_timeout_seconds,
        )
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider!r}")
