"""Vector normalization and cosine similarity helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def normalize_vector(values: Sequence[float]) -> list[float]:
    """Return the L2-normalized vector. A zero vector stays a zero vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("embedding must be a non-empty list of finite numbers")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return [0.0] * int(arr.size)
    return (arr / norm).tolist()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]. Returns 0.0 if either vector has zero norm."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"embedding dimensions differ: {va.shape[0]} vs {vb.shape[0]}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    similarity = float(np.dot(va, vb) / (na * nb))
    return max(-1.0, min(1.0, similarity))
