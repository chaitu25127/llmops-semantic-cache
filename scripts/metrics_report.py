#!/usr/bin/env python3
"""Print cache metrics, cache statistics and component health from a running API.

Usage:
    python scripts/metrics_report.py --base-url http://localhost:8000
    python scripts/metrics_report.py --namespace benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdk import SemanticCacheClient, SemanticCacheError  # noqa: E402
from sdk.reporting import format_metrics  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show semantic cache metrics and cache statistics.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SEMCACHE_BASE_URL", "http://localhost:8000"),
        help="Base URL of the running API",
    )
    parser.add_argument("--namespace", default=None, help="Only include requests from this namespace")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print raw JSON")
    args = parser.parse_args(argv)

    try:
        with SemanticCacheClient(args.base_url) as client:
            metrics = client.metrics(namespace=args.namespace)
            stats = client.cache_stats()
            health = client.health()
    except SemanticCacheError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps({"health": health, "cache_stats": stats, "metrics": metrics}, indent=2))
        return 0

    scope = f"namespace={args.namespace}" if args.namespace else "all namespaces"
    print(format_metrics(metrics, title=f"Metrics ({scope})"))

    print()
    print(f"Cache entries: {stats['total_entries']} total (max {stats['max_entries_per_namespace']} per namespace)")
    for name, info in stats["namespaces"].items():
        print(f"  {name:<24} {info['entries']:>5} / {info['max_entries']} entries")

    components = health.get("components", {})
    print()
    print(
        "Health: "
        f"status={health['status']} redis={components.get('redis')} postgres={components.get('postgres')} "
        f"analytics={components.get('analytics_backend')} llm={components.get('llm_provider')} "
        f"embeddings={components.get('embedding_signature')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
