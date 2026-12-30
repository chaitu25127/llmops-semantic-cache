"""Token cost estimation from a configurable per-model price table.

Prices are expressed in USD per 1,000,000 tokens and are *estimates* meant for
tracking savings. Update them (or pass PRICING_JSON) to match your provider.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_1m: float
    output_per_1m: float


# Default list prices (USD / 1M tokens). Override via PRICING_JSON.
DEFAULT_PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4.1": ModelPrice(2.00, 8.00),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40),
    "gpt-3.5-turbo": ModelPrice(0.50, 1.50),
    # Fallback for models not listed above.
    "default": ModelPrice(0.15, 0.60),
}


class PricingTable:
    def __init__(self, prices: dict[str, ModelPrice] | None = None) -> None:
        merged: dict[str, ModelPrice] = dict(DEFAULT_PRICES)
        if prices:
            for name, price in prices.items():
                merged[name.strip().lower()] = price
        self._prices = merged
        self._default = merged["default"]
        # Free models cost $0 by default: OpenRouter's free model suffix ":free" and its
        # auto-router "openrouter/free". An explicit PRICING_JSON entry still overrides this
        # (useful for imputing a paid-equivalent baseline when reporting savings).
        self._free = ModelPrice(0.0, 0.0)
        # Longest key first so "gpt-4o-mini-2024-07-18" matches "gpt-4o-mini" before "gpt-4o".
        self._model_keys = sorted((k for k in merged if k != "default"), key=len, reverse=True)

    @classmethod
    def from_json(cls, raw: str | None) -> "PricingTable":
        if raw is None or not raw.strip():
            return cls()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"PRICING_JSON is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError('PRICING_JSON must be a JSON object like {"model": [input, output]}')

        prices: dict[str, ModelPrice] = {}
        for model, value in data.items():
            if isinstance(value, dict):
                try:
                    input_price = float(value["input"])
                    output_price = float(value["output"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f'PRICING_JSON entry for "{model}" must be [input, output] or {{"input": x, "output": y}}'
                    ) from exc
            elif isinstance(value, (list, tuple)) and len(value) == 2:
                try:
                    input_price, output_price = float(value[0]), float(value[1])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'PRICING_JSON entry for "{model}" must contain two numbers') from exc
            else:
                raise ValueError(
                    f'PRICING_JSON entry for "{model}" must be [input, output] or {{"input": x, "output": y}}'
                )
            if input_price < 0 or output_price < 0:
                raise ValueError(f'PRICING_JSON entry for "{model}" must not be negative')
            prices[str(model)] = ModelPrice(input_price, output_price)
        return cls(prices)

    def price_for(self, model: str) -> ModelPrice:
        key = (model or "").strip().lower()
        if key in self._prices and key != "default":
            return self._prices[key]
        if key == "openrouter/free" or key.endswith(":free"):
            return self._free
        for base in self._model_keys:
            if key.startswith(base):
                return self._prices[base]
        return self._default

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        price = self.price_for(model)
        return (
            max(prompt_tokens, 0) / 1_000_000 * price.input_per_1m
            + max(completion_tokens, 0) / 1_000_000 * price.output_per_1m
        )
