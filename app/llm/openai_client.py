"""Client for any OpenAI-compatible ``/chat/completions`` endpoint.

Works with OpenAI, Azure OpenAI compatible gateways, Groq, OpenRouter, Together,
Ollama's OpenAI endpoint, vLLM, LM Studio, etc. Set ``OPENAI_BASE_URL``,
``OPENAI_API_KEY`` and ``LLM_MODEL`` accordingly.

Transient failures (network errors, timeouts, 408/409/429/5xx) are retried
``llm_max_retries`` times with exponential backoff before raising
:class:`LLMProviderError`; other 4xx errors fail immediately.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx

from .base import LLMClient, LLMProviderError, LLMResult

logger = logging.getLogger(__name__)


class OpenAICompatibleLLM(LLMClient):
    name = "openai"

    _RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        max_retries: int = 1,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._max_retries = max(0, int(max_retries))
        # Extra headers (e.g. OpenRouter's HTTP-Referer / X-Title attribution headers).
        self._extra_headers = {str(k): str(v) for k, v in (extra_headers or {}).items() if v}
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> LLMResult:
        payload = {"model": model, "messages": messages, "temperature": temperature}
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        attempts = self._max_retries + 1
        last_error = "unknown error"

        for attempt in range(1, attempts + 1):
            try:
                response = await self._client.post(self._url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("LLM request attempt %d/%d failed: %s", attempt, attempts, last_error)
            else:
                if response.status_code < 400:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise LLMProviderError("LLM provider returned a non-JSON response") from exc
                    return self._parse(data, requested_model=model)

                body = response.text[:500]
                last_error = f"HTTP {response.status_code}: {body}"
                if response.status_code not in self._RETRYABLE_STATUS:
                    raise LLMProviderError(f"LLM request failed: {last_error}")
                logger.warning("LLM request attempt %d/%d failed: %s", attempt, attempts, last_error)

            if attempt < attempts:
                await asyncio.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))

        raise LLMProviderError(f"LLM request failed after {attempts} attempt(s): {last_error}")

    @staticmethod
    def _parse(data: dict, requested_model: str) -> LLMResult:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("LLM response did not contain choices[0].message.content") from exc

        if content is None:
            content = ""
        elif not isinstance(content, str):
            # Some providers return structured content parts; keep it readable.
            content = json.dumps(content, ensure_ascii=False)

        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        return LLMResult(
            content=content,
            model=str(data.get("model") or requested_model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
