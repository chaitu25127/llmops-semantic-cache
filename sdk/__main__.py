"""CLI for the semantic cache API: ``python -m sdk <command> ...``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .client import DEFAULT_BASE_URL, SemanticCacheClient, SemanticCacheError
from .reporting import format_metrics


def _add_base_url(parser: argparse.ArgumentParser, dest: str, *, top_level: bool) -> None:
    kwargs: dict[str, Any] = {"dest": dest, "default": None, "help": "Base URL of the semantic cache API"}
    if top_level:
        kwargs["default"] = None
    parser.add_argument("--base-url", **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sdk", description="CLI for the LLM semantic cache service")
    _add_base_url(parser, "base_url", top_level=True)
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="Send a query through the semantic cache")
    _add_base_url(chat, "sub_base_url", top_level=False)
    chat.add_argument("query")
    chat.add_argument("--namespace")
    chat.add_argument("--model")
    chat.add_argument("--system-prompt")
    chat.add_argument("--temperature", type=float)
    chat.add_argument("--threshold", type=float)
    chat.add_argument("--ttl", type=int, dest="ttl_seconds", help="Cache TTL in seconds")
    chat.add_argument("--no-cache", action="store_true", help="Bypass the cache for this request")
    chat.add_argument("--json", action="store_true", dest="as_json", help="Print the raw JSON response")

    metrics = sub.add_parser("metrics", help="Show aggregated metrics")
    _add_base_url(metrics, "sub_base_url", top_level=False)
    metrics.add_argument("--namespace")
    metrics.add_argument("--json", action="store_true", dest="as_json")

    stats = sub.add_parser("stats", help="Show cache entry counts per namespace")
    _add_base_url(stats, "sub_base_url", top_level=False)
    stats.add_argument("--json", action="store_true", dest="as_json")

    entries = sub.add_parser("entries", help="List cached entries of a namespace")
    _add_base_url(entries, "sub_base_url", top_level=False)
    entries.add_argument("--namespace")
    entries.add_argument("--limit", type=int, default=20)
    entries.add_argument("--json", action="store_true", dest="as_json")

    invalidate = sub.add_parser("invalidate", help="Invalidate cached entries")
    _add_base_url(invalidate, "sub_base_url", top_level=False)
    invalidate.add_argument("--namespace", help="Purge a namespace (optionally only one model with --model)")
    invalidate.add_argument("--entry-id", dest="entry_id", help="Purge a single entry")
    invalidate.add_argument("--model", help="With --namespace: only purge entries of this model")
    invalidate.add_argument("--flush-all", action="store_true", dest="flush_all", help="Purge every namespace")

    reset = sub.add_parser("reset-metrics", help="Reset recorded metrics")
    _add_base_url(reset, "sub_base_url", top_level=False)

    health = sub.add_parser("health", help="Show component health")
    _add_base_url(health, "sub_base_url", top_level=False)

    return parser


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base_url = (
        getattr(args, "sub_base_url", None)
        or getattr(args, "base_url", None)
        or os.environ.get("SEMCACHE_BASE_URL")
        or DEFAULT_BASE_URL
    )

    try:
        with SemanticCacheClient(base_url) as client:
            if args.command == "chat":
                payload: dict[str, Any] = {"query": args.query, "cache": not args.no_cache}
                optional = {
                    "namespace": args.namespace,
                    "model": args.model,
                    "system_prompt": args.system_prompt,
                    "temperature": args.temperature,
                    "threshold": args.threshold,
                    "ttl_seconds": args.ttl_seconds,
                }
                payload.update({k: v for k, v in optional.items() if v is not None})
                response = client.chat(**payload)
                if args.as_json:
                    _print_json(response)
                    return 0
                print(response["answer"])
                cache = response["cache"]
                latency = response["latency"]
                if cache["hit"]:
                    print(
                        f"\n[cache HIT] similarity={cache['similarity']:.4f} "
                        f"matched='{cache['matched_query']}' "
                        f"saved_tokens={response['usage']['saved']} "
                        f"total_ms={latency['total_ms']:.2f}"
                    )
                elif cache["bypassed"]:
                    print(
                        f"\n[cache BYPASSED: {cache['bypass_reason']}] "
                        f"tokens={response['usage']['total']} total_ms={latency['total_ms']:.2f}"
                    )
                else:
                    print(
                        f"\n[cache MISS] stored={cache['stored']} tokens={response['usage']['total']} "
                        f"cost=${response['estimated_cost_usd']:.8f} total_ms={latency['total_ms']:.2f}"
                    )
                return 0

            if args.command == "metrics":
                metrics = client.metrics(namespace=args.namespace)
                if args.as_json:
                    _print_json(metrics)
                else:
                    scope = f"namespace={args.namespace}" if args.namespace else "all namespaces"
                    print(format_metrics(metrics, title=f"Metrics ({scope})"))
                return 0

            if args.command == "stats":
                stats = client.cache_stats()
                if args.as_json:
                    _print_json(stats)
                else:
                    print(f"Total cached entries: {stats['total_entries']} (max {stats['max_entries_per_namespace']} per namespace)")
                    for name, info in stats["namespaces"].items():
                        print(f"  {name:<24} {info['entries']:>5} / {info['max_entries']} entries")
                return 0

            if args.command == "entries":
                listing = client.cache_entries(namespace=args.namespace, limit=args.limit)
                if args.as_json:
                    _print_json(listing)
                else:
                    print(f"Namespace '{listing['namespace']}': {listing['count']} entries (most recently used first)")
                    for entry in listing["entries"]:
                        print(
                            f"  {entry['id']}  sim-source='{entry['query']}'  model={entry['model']}  "
                            f"tokens={entry['total_tokens']}  ttl={entry['ttl_seconds']}s"
                        )
                return 0

            if args.command == "invalidate":
                result = client.invalidate(
                    namespace=args.namespace,
                    entry_id=args.entry_id,
                    model=args.model,
                    flush_all=args.flush_all,
                )
                print(json.dumps(result, indent=2))
                return 0

            if args.command == "reset-metrics":
                print(json.dumps(client.reset_metrics(), indent=2))
                return 0

            if args.command == "health":
                print(json.dumps(client.health(), indent=2))
                return 0

            parser.error(f"Unknown command: {args.command}")
            return 2
    except SemanticCacheError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
