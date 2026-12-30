"""Embedding provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Turns text into a vector used for semantic similarity.

    ``signature`` identifies the exact embedding space (provider + model +
    dimension). It is part of the cache scope so vectors from different
    embedding models are never compared with each other.
    """

    name: str = "base"
    signature: str = "base"

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Return the embedding for ``text``."""

    async def warmup(self) -> None:
        """Optional: preload models / connections."""
        return None

    async def aclose(self) -> None:
        """Optional: release network clients."""
        return None
