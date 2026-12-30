"""Human-readable formatting for /v1/metrics payloads (used by CLI and scripts)."""

from __future__ import annotations

from typing import Any


def _money(value: float) -> str:
    value = float(value)
    if value == 0:
        return "$0.00"
    if abs(value) < 1:
        return f"${value:.6f}"
    return f"${value:,.2f}"


def _pct(value: float) -> str:
    return f"{float(value):.2f}%"


def format_metrics(metrics: dict[str, Any], *, title: str | None = None, include_namespaces: bool = True) -> str:
    lines: list[str] = []
    if title:
        lines.append(title)

    tokens = metrics["tokens"]
    cost = metrics["cost_usd"]
    latency = metrics["latency_ms"]
    hit_rate = float(metrics["hit_rate"]) * 100.0

    lines.append(
        f"Requests            : {metrics['requests']} "
        f"(completed {metrics['completed']}, errors {metrics['errors']})"
    )
    lines.append(
        f"Cache               : {metrics['cache_hits']} hits / {metrics['cache_misses']} misses / "
        f"{metrics['cache_bypasses']} bypassed  ->  hit rate {hit_rate:.2f}%"
    )
    lines.append(
        f"Tokens              : consumed {tokens['consumed']:,} | saved {tokens['saved']:,} | "
        f"baseline {tokens['baseline_without_cache']:,}  ->  avoided {_pct(tokens['saved_pct'])}"
    )
    lines.append(
        f"Estimated cost (USD): actual {_money(cost['actual'])} | baseline {_money(cost['baseline_without_cache'])} | "
        f"savings {_money(cost['savings'])}  ->  saved {_pct(cost['savings_pct'])}"
    )

    total = latency["total"]
    lines.append(f"Latency total (ms)  : avg {total['avg']:.2f} | p50 {total['p50']:.2f} | p95 {total['p95']:.2f}")
    for key, label in (("hit", "hits  "), ("miss", "misses")):
        block = latency[key]
        lines.append(
            f"Latency {label} (ms) : avg {block['avg']:.2f} | p50 {block['p50']:.2f} | p95 {block['p95']:.2f}"
        )

    by_ns = metrics.get("by_namespace") or {}
    if include_namespaces and by_ns:
        lines.append("By namespace:")
        lines.append(f"  {'namespace':<20} {'req':>6} {'hits':>6} {'hit%':>8} {'tokens saved':>13} {'cost saved':>12}")
        for name, ns in by_ns.items():
            lines.append(
                f"  {name:<20} {ns['requests']:>6} {ns['cache_hits']:>6} "
                f"{float(ns['hit_rate']) * 100:>7.2f}% {ns['tokens']['saved']:>13,} "
                f"{_money(ns['cost_usd']['savings']):>12}"
            )
    return "\n".join(lines)
