"""Deterministic offline embeddings for demos, tests and zero-dependency runs.

This is a *lexical* hashed bag-of-features embedder:

* stopwords are removed,
* each remaining word contributes a unigram feature and its character 4-grams
  (so "cache" / "caching" still overlap),
* features are signed-hashed into ``dim`` buckets and the vector is L2-normalized.

It handles word reordering and function-word paraphrases well, but it does NOT
understand synonyms the way a transformer does. Use
``EMBEDDING_PROVIDER=sentence_transformers`` for production-quality semantic
matching.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from .base import EmbeddingProvider

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Function words and common instruction verbs: they add noise but no topic signal.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an the is are was were be been being am do does did doing have has had having
    i me my mine myself we our ours us you your yours yourself it its itself this that these those
    of in on at to for with about from by as and or but if then than so not no nor
    can could should would will shall may might must
    what whats which who whom whose when where why how hows
    tell explain describe give name show please help want need know let lets
    there here also just very really some any into over after before between during
    without within again more most other such only own same too
    s t d ll m re ve y o use using used via versus vs compared
    """.split()
)


class MockEmbeddings(EmbeddingProvider):
    name = "mock"

    def __init__(self, dim: int = 384) -> None:
        if dim < 8:
            raise ValueError("embedding_dim must be >= 8")
        self.dim = dim
        self.signature = f"mock:{dim}"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]

    @staticmethod
    def _features(text: str) -> list[tuple[str, float]]:
        features: list[tuple[str, float]] = []
        for token in MockEmbeddings._tokenize(text):
            features.append((f"w:{token}", 1.0))
            if len(token) >= 4:
                padded = f"<{token}>"
                for i in range(len(padded) - 3):
                    features.append((f"c:{padded[i : i + 4]}", 1.0))
        return features

    def _embed_sync(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        features = self._features(text)
        if not features:
            # Query made only of stopwords/empty: fall back to a hash of the raw text.
            digest = hashlib.blake2b(text.strip().lower().encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] = 1.0
        else:
            for feature, weight in features:
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    async def embed(self, text: str) -> list[float]:
        return self._embed_sync(text)
