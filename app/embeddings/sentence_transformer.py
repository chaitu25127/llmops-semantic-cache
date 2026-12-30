"""Local sentence-transformers embeddings (e.g. all-MiniLM-L6-v2)."""

from __future__ import annotations

import asyncio
import importlib.util
import threading

from .base import EmbeddingProvider


class SentenceTransformerEmbeddings(EmbeddingProvider):
    name = "sentence_transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        if importlib.util.find_spec("sentence_transformers") is None:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=sentence_transformers requires the optional ML dependencies. "
                "Install them with: pip install -r requirements-ml.txt "
                "(or use EMBEDDING_PROVIDER=mock for the offline demo)."
            )
        self.model_name = model_name
        self.signature = f"sentence_transformers:{model_name}"
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode_sync(self, text: str) -> list[float]:
        model = self._get_model()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(x) for x in vector.tolist()]

    async def embed(self, text: str) -> list[float]:
        # Encoding is CPU-bound; keep the event loop free for other requests.
        return await asyncio.to_thread(self._encode_sync, text)

    async def warmup(self) -> None:
        await asyncio.to_thread(self._get_model)
