"""Pure functions that turn request records into the /v1/metrics summary."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from .records import RequestRecord


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(values, q)), 3)


def _avg(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 3)


def _latency_block(values: list[float]) -> dict[str, float]:
    return {"avg": _avg(values), "p50": _percentile(values, 50), "p95": _percentile(values, 95)}


def _core(records: list[RequestRecord]) -> dict[str, Any]:
    ok = [r for r in records if r.status == "ok"]
    hits = [r for r in ok if r.cache_hit]
    misses = [r for r in ok if not r.cache_hit]
    errors = len(records) - len(ok)

    # Tokens/cost actually paid for vs. what an uncached system would have paid.
    consumed_tokens = sum(r.total_tokens for r in ok)
    saved_tokens = sum(r.saved_tokens for r in hits)
    baseline_tokens = consumed_tokens + saved_tokens

    actual_cost = sum(r.estimated_cost_usd for r in ok)
    savings = sum(r.estimated_savings_usd for r in hits)
    baseline_cost = actual_cost + savings

    return {
        "requests": len(records),
        "completed": len(ok),
        "errors": errors,
        "cache_hits": len(hits),
        "cache_misses": len(misses),
        "cache_bypasses": sum(1 for r in ok if r.cache_bypassed),
        "hit_rate": round(len(hits) / len(ok), 4) if ok else 0.0,
        "tokens": {
            "consumed": consumed_tokens,
            "saved": saved_tokens,
            "baseline_without_cache": baseline_tokens,
            "saved_pct": round(saved_tokens / baseline_tokens * 100, 2) if baseline_tokens else 0.0,
        },
        "cost_usd": {
            "actual": round(actual_cost, 10),
            "baseline_without_cache": round(baseline_cost, 10),
            "savings": round(savings, 10),
            "savings_pct": round(savings / baseline_cost * 100, 2) if baseline_cost > 0 else 0.0,
        },
        "latency_ms": {
            "total": _latency_block([r.total_ms for r in ok]),
            "hit": _latency_block([r.total_ms for r in hits]),
            "miss": _latency_block([r.total_ms for r in misses]),
        },
    }


def summarize(records: Iterable[RequestRecord]) -> dict[str, Any]:
    records = list(records)
    summary = _core(records)
    by_namespace: dict[str, Any] = {}
    for ns in sorted({r.namespace for r in records}):
        by_namespace[ns] = _core([r for r in records if r.namespace == ns])
    summary["by_namespace"] = by_namespace
    return summary
