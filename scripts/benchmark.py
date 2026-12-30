#!/usr/bin/env python3
"""Benchmark the semantic cache: hit rate, matching quality, latency, tokens and cost savings.

The script drives the running API over HTTP, so it works identically against the
offline mock providers and real ones (OpenAI-compatible LLM + sentence-transformers).

For every group in the dataset it sends:
  1. the canonical query  -> expected MISS (populates the cache)
  2. each paraphrase      -> expected HIT  (semantically equivalent)
Unrelated queries are expected to MISS.

Usage (with the API running):
    python scripts/benchmark.py --base-url http://localhost:8000
    python scripts/benchmark.py --base-url http://localhost:8000 --json-out results/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdk import SemanticCacheClient, SemanticCacheError  # noqa: E402
from sdk.reporting import format_metrics  # noqa: E402


# ── small stats helpers ──────────────────────────────────────────────────
def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (same method as numpy's default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[int(position)])
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def latency_block(values: list[float]) -> dict[str, float]:
    return {
        "avg": round(sum(values) / len(values), 3) if values else 0.0,
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "min": round(min(values), 3) if values else 0.0,
        "max": round(max(values), 3) if values else 0.0,
    }


def _rate(numerator: float, denominator: float, *, empty: float = 0.0) -> float:
    return round(numerator / denominator, 4) if denominator else empty


def _money(value: float) -> str:
    if value == 0:
        return "$0.000000"
    return f"${value:.6f}" if abs(value) < 1 else f"${value:,.2f}"


# ── dataset -> ordered cases ─────────────────────────────────────────────
def build_cases(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for group in dataset.get("groups", []):
        group_id = group["id"]
        cases.append({"group": group_id, "kind": "canonical", "query": group["canonical"], "expected_hit": False})
        for i, paraphrase in enumerate(group.get("paraphrases", []), start=1):
            cases.append(
                {"group": group_id, "kind": f"paraphrase-{i}", "query": paraphrase, "expected_hit": True}
            )
    for i, query in enumerate(dataset.get("unrelated", []), start=1):
        cases.append({"group": f"unrelated-{i}", "kind": "unrelated", "query": query, "expected_hit": False})
    return cases


# ── independent summary computed from the raw responses ──────────────────
def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    hits = [r for r in results if r["cache_hit"]]
    misses = [r for r in results if not r["cache_hit"]]
    expected_hits = [r for r in results if r["expected_hit"]]
    true_hits = [r for r in hits if r["expected_hit"]]
    false_hits = [r for r in hits if not r["expected_hit"]]
    missed_hits = [r for r in misses if r["expected_hit"]]
    matches = [r for r in results if r["expectation_met"]]

    consumed_tokens = sum(r["usage"]["total"] for r in results)
    saved_tokens = sum(r["usage"]["saved"] for r in hits)
    baseline_tokens = consumed_tokens + saved_tokens

    actual_cost = sum(r["estimated_cost_usd"] for r in results)
    savings_cost = sum(r["estimated_savings_usd"] for r in hits)
    baseline_cost = actual_cost + savings_cost

    hit_lat = latency_block([r["latency"]["total_ms"] for r in hits])
    miss_lat = latency_block([r["latency"]["total_ms"] for r in misses])
    all_lat = latency_block([r["latency"]["total_ms"] for r in results])
    latency_reduction_pct = (
        round((miss_lat["avg"] - hit_lat["avg"]) / miss_lat["avg"] * 100, 2)
        if hits and misses and miss_lat["avg"] > 0
        else 0.0
    )

    return {
        "total_queries": total,
        "hits": len(hits),
        "misses": len(misses),
        "hit_rate": _rate(len(hits), total),
        "expected_hits": len(expected_hits),
        "true_hits": len(true_hits),
        "false_hits": len(false_hits),
        "missed_expected_hits": len(missed_hits),
        "precision": _rate(len(true_hits), len(hits), empty=1.0),
        "recall": _rate(len(true_hits), len(expected_hits), empty=1.0),
        "expectation_accuracy": _rate(len(matches), total, empty=1.0),
        "expectations_met": len(matches),
        "tokens": {
            "consumed": consumed_tokens,
            "saved": saved_tokens,
            "baseline_without_cache": baseline_tokens,
            "saved_pct": round(_rate(saved_tokens, baseline_tokens) * 100, 2),
        },
        "cost_usd": {
            "actual": round(actual_cost, 10),
            "baseline_without_cache": round(baseline_cost, 10),
            "savings": round(savings_cost, 10),
            "savings_pct": round(_rate(savings_cost, baseline_cost) * 100, 2),
        },
        "latency_ms": {
            "all": all_lat,
            "hit": hit_lat,
            "miss": miss_lat,
            "avg_reduction_pct": latency_reduction_pct,
        },
        "mismatches": [
            {
                "group": r["group"],
                "kind": r["kind"],
                "query": r["query"],
                "expected_hit": r["expected_hit"],
                "cache_hit": r["cache_hit"],
                "similarity": r["similarity"],
                "matched_query": r["matched_query"],
            }
            for r in results
            if not r["expectation_met"]
        ],
    }


def cross_check(api_metrics: dict[str, Any], summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "requests_logged": api_metrics["requests"] == summary["total_queries"],
        "hits_logged": api_metrics["cache_hits"] == summary["hits"],
        "tokens_saved_logged": api_metrics["tokens"]["saved"] == summary["tokens"]["saved"],
        "cost_savings_logged": abs(api_metrics["cost_usd"]["savings"] - summary["cost_usd"]["savings"]) < 1e-6,
    }


# ── main ─────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark the semantic cache (hit rate, latency, tokens, estimated cost savings).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SEMCACHE_BASE_URL", "http://localhost:8000"),
        help="Base URL of the running API (default: env SEMCACHE_BASE_URL or http://localhost:8000)",
    )
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "data" / "benchmark_queries.json"),
        help="Path to the benchmark dataset JSON",
    )
    parser.add_argument("--namespace", default=None, help="Override the dataset's namespace")
    parser.add_argument(
        "--threshold", type=float, default=None, help="Per-request similarity threshold (default: server setting)"
    )
    parser.add_argument("--model", default=None, help="Model to request (default: server's LLM_MODEL)")
    parser.add_argument("--json-out", default=None, help="Write detailed results to this JSON file")
    parser.add_argument("--keep-cache", action="store_true", help="Do not purge the benchmark namespace first")
    parser.add_argument("--keep-metrics", action="store_true", help="Do not reset metrics before running")
    parser.add_argument("--quiet", action="store_true", help="Skip the per-query result lines")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    namespace = args.namespace or dataset.get("namespace") or "benchmark"
    cases = build_cases(dataset)
    if not cases:
        print("Dataset contains no queries.", file=sys.stderr)
        return 1

    with SemanticCacheClient(args.base_url, timeout=args.timeout) as client:
        try:
            health = client.health()
        except SemanticCacheError as exc:
            print(f"Cannot reach the API at {args.base_url}: {exc}", file=sys.stderr)
            print("Start it first, e.g. `docker compose up --build -d`.", file=sys.stderr)
            return 1

        components = health.get("components", {})
        started_at = datetime.now(timezone.utc).isoformat()

        print("=" * 78)
        print(" Semantic Cache Benchmark")
        print("=" * 78)
        print(f" Base URL          : {args.base_url}")
        print(f" API status        : {health.get('status')} (version {health.get('version')})")
        print(f" LLM provider      : {components.get('llm_provider')}")
        print(f" Embedding         : {components.get('embedding_signature')}")
        print(f" Analytics backend : {components.get('analytics_backend')}")
        print(f" Namespace         : {namespace}")
        print(f" Dataset           : {args.dataset} ({len(cases)} queries)")
        if args.threshold is not None:
            print(f" Threshold         : {args.threshold} (per request)")
        else:
            print(" Threshold         : server default")

        if not args.keep_metrics:
            client.reset_metrics()
        if not args.keep_cache:
            purged = client.invalidate(namespace=namespace)
            print(f" Purged            : {purged['invalidated_entries']} stale entries in '{namespace}'")
        print()

        results: list[dict[str, Any]] = []
        for index, case in enumerate(cases, start=1):
            payload: dict[str, Any] = {"query": case["query"], "namespace": namespace}
            if args.threshold is not None:
                payload["threshold"] = args.threshold
            if args.model is not None:
                payload["model"] = args.model

            t0 = time.perf_counter()
            try:
                response = client.chat(**payload)
            except SemanticCacheError as exc:
                print(f"\nBenchmark aborted at query {index}/{len(cases)}: {exc}", file=sys.stderr)
                if results:
                    print("Partial results were collected but not summarized.", file=sys.stderr)
                return 1
            wall_ms = (time.perf_counter() - t0) * 1000.0

            cache = response["cache"]
            actual_hit = bool(cache["hit"])
            expectation_met = actual_hit == case["expected_hit"]
            record = {
                **case,
                "index": index,
                "cache_hit": actual_hit,
                "expectation_met": expectation_met,
                "similarity": cache.get("similarity"),
                "matched_query": cache.get("matched_query"),
                "matched_entry_id": cache.get("matched_entry_id"),
                "stored": cache.get("stored"),
                "bypassed": cache.get("bypassed"),
                "bypass_reason": cache.get("bypass_reason"),
                "threshold": cache.get("threshold"),
                "usage": response["usage"],
                "estimated_cost_usd": response["estimated_cost_usd"],
                "estimated_savings_usd": response["estimated_savings_usd"],
                "latency": response["latency"],
                "client_wall_ms": round(wall_ms, 3),
                "model": response.get("model"),
                "request_id": response.get("request_id"),
            }
            results.append(record)

            if not args.quiet:
                flag = "OK  " if expectation_met else "DIFF"
                sim = f"{record['similarity']:.3f}" if record["similarity"] is not None else "  -  "
                print(
                    f"[{index:>2}/{len(cases)}] {flag} "
                    f"{'HIT ' if actual_hit else 'MISS'} (expected {'HIT ' if case['expected_hit'] else 'MISS'}) "
                    f"sim={sim} {record['latency']['total_ms']:>8.2f}ms  {case['query']}"
                )

        summary = summarize_results(results)

        try:
            api_metrics = client.metrics(namespace=namespace)
        except SemanticCacheError as exc:
            print(f"\nWarning: could not fetch /v1/metrics: {exc}", file=sys.stderr)
            api_metrics = None
        checks = cross_check(api_metrics, summary) if api_metrics is not None else {}
        finished_at = datetime.now(timezone.utc).isoformat()

    # ── report ───────────────────────────────────────────────────────────
    tokens = summary["tokens"]
    cost = summary["cost_usd"]
    latency = summary["latency_ms"]

    print()
    print("-" * 78)
    print(" Results")
    print("-" * 78)
    print(f" Total queries                : {summary['total_queries']}")
    print(f" Cache hits / misses          : {summary['hits']} / {summary['misses']}  (hit rate {summary['hit_rate'] * 100:.2f}%)")
    print(f" Expected hits caught         : {summary['true_hits']}/{summary['expected_hits']}  (recall {summary['recall'] * 100:.2f}%)")
    print(f" Hit precision                : {summary['precision'] * 100:.2f}%  (false hits: {summary['false_hits']})")
    print(f" Expectation accuracy         : {summary['expectation_accuracy'] * 100:.2f}%  ({summary['expectations_met']}/{summary['total_queries']})")
    if summary["missed_expected_hits"]:
        print(f" Missed expected hits         : {summary['missed_expected_hits']}")
    if summary["mismatches"]:
        print(" Mismatches:")
        for item in summary["mismatches"]:
            print(
                f"   - [{item['kind']}] expected {'HIT' if item['expected_hit'] else 'MISS'}, "
                f"got {'HIT' if item['cache_hit'] else 'MISS'} (sim={item['similarity']}): {item['query']}"
            )
            if item["matched_query"]:
                print(f"       matched cached query: {item['matched_query']}")

    print()
    print("-" * 78)
    print(" Response Latency (server-side, ms)")
    print("-" * 78)
    print(f" All    : avg {latency['all']['avg']:>8.2f} | p50 {latency['all']['p50']:>8.2f} | p95 {latency['all']['p95']:>8.2f}")
    print(f" Hits   : avg {latency['hit']['avg']:>8.2f} | p50 {latency['hit']['p50']:>8.2f} | p95 {latency['hit']['p95']:>8.2f}")
    print(f" Misses : avg {latency['miss']['avg']:>8.2f} | p50 {latency['miss']['p50']:>8.2f} | p95 {latency['miss']['p95']:>8.2f}")
    print(f" Average latency reduction on hits: {latency['avg_reduction_pct']:.2f}%")

    print()
    print("-" * 78)
    print(" Token Consumption")
    print("-" * 78)
    print(f" Consumed by actual LLM calls : {tokens['consumed']:,}")
    print(f" Saved by cache hits          : {tokens['saved']:,}")
    print(f" Baseline without cache       : {tokens['baseline_without_cache']:,}")
    print(f" Tokens avoided               : {tokens['saved_pct']:.2f}%")

    print()
    print("-" * 78)
    print(" Estimated Cost (USD, configured price table)")
    print("-" * 78)
    print(f" Actual spend                 : {_money(cost['actual'])}")
    print(f" Baseline without cache       : {_money(cost['baseline_without_cache'])}")
    print(f" Estimated savings            : {_money(cost['savings'])}  ({cost['savings_pct']:.2f}%)")
    print(" Note: cost figures are estimates from the configured per-model price table.")

    if api_metrics is not None:
        print()
        print("-" * 78)
        print(" Cross-check: API /v1/metrics vs. independent calculation")
        print("-" * 78)
        for name, passed in checks.items():
            print(f" {name:<24}: {'OK' if passed else 'MISMATCH'}")
        print()
        print(format_metrics(api_metrics, title=f" /v1/metrics (namespace={namespace})", include_namespaces=False))

    api_ok = all(checks.values()) if checks else False

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload_out = {
            "started_at": started_at,
            "finished_at": finished_at,
            "base_url": args.base_url,
            "namespace": namespace,
            "dataset": str(args.dataset),
            "requested_threshold": args.threshold,
            "requested_model": args.model,
            "health": health,
            "summary": summary,
            "api_metrics": api_metrics,
            "cross_check": checks,
            "queries": results,
        }
        out_path.write_text(json.dumps(payload_out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n Detailed results written to {out_path}")

    return 0 if api_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
