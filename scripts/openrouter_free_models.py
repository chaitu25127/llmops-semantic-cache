#!/usr/bin/env python3
"""List the free text chat models currently available on OpenRouter.

OpenRouter's catalogue changes frequently; this script queries the public
models API (no API key needed) and shows every text-in / text-out model whose
prompt and completion prices are $0. Use the printed ids as ``LLM_MODEL``.

Usage:
    python scripts/openrouter_free_models.py
    python scripts/openrouter_free_models.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import httpx

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
ROUTER_MODEL_ID = "openrouter/free"
ROUTER_DESCRIPTION = "auto-router: picks any available free model"


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_free_chat_model(model: dict[str, Any]) -> bool:
    """True for a text chat model whose prompt and completion prices are both zero."""
    pricing = model.get("pricing") or {}
    if _to_float(pricing.get("prompt")) != 0.0 or _to_float(pricing.get("completion")) != 0.0:
        return False
    architecture = model.get("architecture") or {}
    inputs = architecture.get("input_modalities") or []
    outputs = architecture.get("output_modalities") or []
    return "text" in inputs and outputs == ["text"]


def select_free_models(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the free chat models from an OpenRouter ``/models`` response.

    The ``openrouter/free`` router is listed first; the rest are sorted by id.
    """
    rows: list[dict[str, Any]] = []
    for model in payload.get("data") or []:
        if not isinstance(model, dict) or not model.get("id"):
            continue
        if not is_free_chat_model(model):
            continue
        architecture = model.get("architecture") or {}
        rows.append(
            {
                "id": str(model["id"]),
                "name": str(model.get("name") or model["id"]),
                "context_length": model.get("context_length"),
                "input_modalities": list(architecture.get("input_modalities") or []),
            }
        )
    rows.sort(key=lambda row: (row["id"] != ROUTER_MODEL_ID, row["id"]))
    return rows


def fetch_free_models(url: str = OPENROUTER_MODELS_URL, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    response = httpx.get(url, timeout=timeout, headers={"Accept": "application/json"})
    response.raise_for_status()
    return select_free_models(response.json())


def format_table(models: list[dict[str, Any]]) -> str:
    if not models:
        return "No free text chat models are currently listed by OpenRouter."

    def context_label(value: Any) -> str:
        if not isinstance(value, (int, float)) or value <= 0:
            return "-"
        if value >= 1_000_000:
            return f"{value / 1_000_000:.1f}M"
        return f"{value / 1_000:.0f}K"

    rows: list[tuple[str, str, str]] = []
    for model in models:
        note = ROUTER_DESCRIPTION if model["id"] == ROUTER_MODEL_ID else model["name"]
        if not model["id"].endswith(":free") and model["id"] != ROUTER_MODEL_ID:
            note = f"{note} (no :free suffix)"
        rows.append((model["id"], context_label(model.get("context_length")), note))

    id_width = max(len("MODEL ID"), *(len(row[0]) for row in rows))
    ctx_width = max(len("CONTEXT"), *(len(row[1]) for row in rows))
    lines = [f"{'MODEL ID':<{id_width}}  {'CONTEXT':<{ctx_width}}  NAME", f"{'-' * id_width}  {'-' * ctx_width}  {'-' * 24}"]
    lines.extend(f"{row[0]:<{id_width}}  {row[1]:<{ctx_width}}  {row[2]}" for row in rows)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List free text chat models currently available on OpenRouter.")
    parser.add_argument("--url", default=OPENROUTER_MODELS_URL, help="OpenRouter models API URL")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print raw JSON")
    args = parser.parse_args(argv)

    try:
        models = fetch_free_models(args.url, timeout=args.timeout)
    except (httpx.HTTPError, ValueError) as exc:
        print(f"Error: could not fetch OpenRouter models: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(models, indent=2))
        return 0
    print("Free text chat models on OpenRouter (pricing.prompt = pricing.completion = 0):")
    print()
    print(format_table(models))
    print()
    print('Use in .env:  LLM_PROVIDER=openrouter  +  OPENROUTER_API_KEY=sk-or-v1-...  +  LLM_MODEL=<model id above>')
    print(f"Tip: LLM_MODEL={ROUTER_MODEL_ID} (default for LLM_PROVIDER=openrouter) auto-selects any free model.")
    print("Free tier rate limits apply (50 requests/day, or 1000/day with >= 10 credits purchased).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
