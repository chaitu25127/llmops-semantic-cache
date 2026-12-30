"""Synchronous thin client for the semantic cache HTTP API."""

from __future__ import annotations

from typing import Any

import httpx

DEFAULT_BASE_URL = "http://localhost:8000"


class SemanticCacheError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class SemanticCacheClient:
    """Small wrapper around the REST API.

    >>> client = SemanticCacheClient("http://localhost:8000")
    >>> first = client.chat("What is the capital of France?")
    >>> second = client.chat("Tell me the capital of France.")
    >>> second["cache"]["hit"]
    True
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    # ── internals ────────────────────────────────────────────────────────
    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise SemanticCacheError(f"{method} {path} failed: {exc}") from exc
        if response.status_code >= 400:
            try:
                payload = response.json()
                detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
            except ValueError:
                payload, detail = response.text, response.text
            raise SemanticCacheError(
                f"{method} {path} failed with HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                payload=payload,
            )
        return response.json()

    # ── chat ─────────────────────────────────────────────────────────────
    def chat(
        self,
        query: str,
        *,
        namespace: str | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        threshold: float | None = None,
        ttl_seconds: int | None = None,
        cache: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "cache": cache}
        optional = {
            "namespace": namespace,
            "model": model,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "threshold": threshold,
            "ttl_seconds": ttl_seconds,
        }
        payload.update({key: value for key, value in optional.items() if value is not None})
        return self._request("POST", "/v1/chat", json=payload)

    # ── cache management ─────────────────────────────────────────────────
    def invalidate(
        self,
        *,
        namespace: str | None = None,
        entry_id: str | None = None,
        model: str | None = None,
        flush_all: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"flush_all": flush_all}
        if namespace is not None:
            payload["namespace"] = namespace
        if entry_id is not None:
            payload["entry_id"] = entry_id
        if model is not None:
            payload["model"] = model
        return self._request("POST", "/v1/cache/invalidate", json=payload)

    def cache_stats(self) -> dict[str, Any]:
        return self._request("GET", "/v1/cache/stats")

    def cache_entries(self, namespace: str | None = None, limit: int = 50) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if namespace is not None:
            params["namespace"] = namespace
        return self._request("GET", "/v1/cache/entries", params=params)

    # ── metrics & health ─────────────────────────────────────────────────
    def metrics(self, namespace: str | None = None) -> dict[str, Any]:
        params = {"namespace": namespace} if namespace is not None else None
        return self._request("GET", "/v1/metrics", params=params)

    def reset_metrics(self) -> dict[str, Any]:
        return self._request("POST", "/v1/metrics/reset")

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    # ── lifecycle ────────────────────────────────────────────────────────
    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "SemanticCacheClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
