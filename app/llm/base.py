"""LLM client interface and shared result type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMProviderError(RuntimeError):
    """Raised when the upstream LLM cannot produce a completion."""


class LLMClient(ABC):
    name: str = "base"

    @abstractmethod
    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> LLMResult:
        """Return a chat completion for ``messages``."""

    async def aclose(self) -> None:
        return None
