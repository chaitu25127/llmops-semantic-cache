"""OpenAI-compatible /embeddings provider."""

from __future__ import annotations

import httpx

from ..cache.similarity import normalize_vector
from .base import EmbeddingProvider


class OpenAIEmbeddings(EmbeddingProvider):
    name = "openai"

    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 15.0) -> None:
        if not api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY to be set")
        self.model = model
        self.signature = f"openai:{model}"
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._client = httpx.AsyncClient(timeout=timeout)

    async def embed(self, text: str) -> list[float]:
        response = await self._client.post(
            self._url,
            headers=self._headers,
            json={"model": self.model, "input": text},
        )
        response.raise_for_status()
        payload = response.json()
        try:
            vector = payload["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Embedding response did not contain data[0].embedding") from exc
        return normalize_vector([float(x) for x in vector])

    async def aclose(self) -> None:
        await self._client.aclose()
