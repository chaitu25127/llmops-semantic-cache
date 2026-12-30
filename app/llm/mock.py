"""Deterministic offline LLM used for demos, tests and benchmarking.

No network calls are made. The answer echoes the prompt and token counts are
approximated from text length (roughly 4 characters per token). An optional
delay simulates provider latency so offline latency comparisons are meaningful.
"""

from __future__ import annotations

import asyncio
import math

from .base import LLMClient, LLMResult


def approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class MockLLM(LLMClient):
    name = "mock"

    def __init__(self, delay_ms: int = 0) -> None:
        self.delay_ms = max(0, int(delay_ms))

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> LLMResult:
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000.0)

        user_text = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        content = (
            f"[mock:{model}] {user_text}\n\n"
            "This is a deterministic simulated answer generated offline "
            "(no external LLM call was made)."
        )
        prompt_tokens = sum(approx_tokens(m.get("content", "")) + 3 for m in messages)
        completion_tokens = approx_tokens(content)
        return LLMResult(
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
