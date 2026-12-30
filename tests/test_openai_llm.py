"""Tests for the OpenAI-compatible LLM client using httpx.MockTransport (no network)."""

import json

import httpx
import pytest

from app.llm.base import LLMProviderError
from app.llm.openai_client import OpenAICompatibleLLM


def ok_payload(content="Paris", prompt=10, completion=2, model="gpt-4o-mini-2024-07-18"):
    return {
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
    }


def make_llm(handler, *, api_key="test-key", base_url="https://llm.example/v1/", max_retries=1, requests_log=None):
    def wrapped(request: httpx.Request) -> httpx.Response:
        if requests_log is not None:
            requests_log.append(request)
        return handler(request)

    return OpenAICompatibleLLM(
        api_key=api_key,
        base_url=base_url,
        timeout=5.0,
        max_retries=max_retries,
        transport=httpx.MockTransport(wrapped),
    )


@pytest.fixture
def no_sleep(monkeypatch):
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("app.llm.openai_client.asyncio.sleep", fake_sleep)
    return delays


async def test_successful_completion_sends_expected_request_and_parses_usage():
    requests_log: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=ok_payload())

    llm = make_llm(handler, requests_log=requests_log)
    try:
        result = await llm.complete(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Capital of France?"}],
            temperature=0.2,
        )
    finally:
        await llm.aclose()

    assert result.content == "Paris"
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (10, 2, 12)

    assert len(requests_log) == 1
    sent = requests_log[0]
    assert str(sent.url) == "https://llm.example/v1/chat/completions"
    assert sent.method == "POST"
    assert sent.headers["authorization"] == "Bearer test-key"
    assert sent.headers["content-type"] == "application/json"
    body = json.loads(sent.content)
    assert body == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Capital of France?"}],
        "temperature": 0.2,
    }


async def test_empty_api_key_omits_authorization_header():
    requests_log: list[httpx.Request] = []
    llm = make_llm(lambda request: httpx.Response(200, json=ok_payload()), api_key="", requests_log=requests_log)
    try:
        await llm.complete(model="local-model", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()
    assert requests_log[0].url == httpx.URL("https://llm.example/v1/chat/completions")
    assert "authorization" not in {key.lower() for key in requests_log[0].headers}


async def test_retries_transient_503_then_succeeds(no_sleep):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json=ok_payload(content="recovered"))

    llm = make_llm(handler, max_retries=2)
    try:
        result = await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()

    assert result.content == "recovered"
    assert calls["count"] == 2
    assert no_sleep == [0.5]


async def test_rate_limit_is_retried_then_reported_after_exhausting_attempts(no_sleep):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(429, text="rate limited")

    llm = make_llm(handler, max_retries=1)
    try:
        with pytest.raises(LLMProviderError, match="after 2 attempt"):
            await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()

    assert calls["count"] == 2
    assert no_sleep == [0.5]


async def test_connection_errors_are_retried(no_sleep):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json=ok_payload(content="back online"))

    llm = make_llm(handler, max_retries=1)
    try:
        result = await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()

    assert result.content == "back online"
    assert calls["count"] == 2


async def test_non_retryable_client_error_fails_fast(no_sleep):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    llm = make_llm(handler, max_retries=3)
    try:
        with pytest.raises(LLMProviderError, match="HTTP 401"):
            await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()

    assert calls["count"] == 1
    assert no_sleep == []


async def test_zero_retries_means_single_attempt(no_sleep):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(500, text="boom")

    llm = make_llm(handler, max_retries=0)
    try:
        with pytest.raises(LLMProviderError, match="after 1 attempt"):
            await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()
    assert calls["count"] == 1


async def test_malformed_json_body_raises_provider_error():
    llm = make_llm(lambda request: httpx.Response(200, content=b"<html>not json</html>"))
    try:
        with pytest.raises(LLMProviderError, match="non-JSON"):
            await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": "not-a-list"},
        {"unexpected": True},
    ],
)
async def test_malformed_or_incomplete_payloads_raise_provider_error(payload):
    llm = make_llm(lambda request: httpx.Response(200, json=payload))
    try:
        with pytest.raises(LLMProviderError):
            await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()


async def test_missing_usage_defaults_to_zero_and_null_content_becomes_empty_string():
    payload = {"choices": [{"message": {"role": "assistant", "content": None}}]}
    llm = make_llm(lambda request: httpx.Response(200, json=payload))
    try:
        result = await llm.complete(model="my-model", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()

    assert result.content == ""
    assert result.model == "my-model"  # falls back to the requested model
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (0, 0, 0)


async def test_non_string_content_is_serialized_as_json_text():
    payload = {"choices": [{"message": {"content": [{"type": "text", "text": "Paris"}]}}]}
    llm = make_llm(lambda request: httpx.Response(200, json=payload))
    try:
        result = await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()
    assert json.loads(result.content) == [{"type": "text", "text": "Paris"}]


async def test_non_dict_usage_is_treated_as_missing():
    payload = {"choices": [{"message": {"content": "hi"}}], "usage": "not-a-dict"}
    llm = make_llm(lambda request: httpx.Response(200, json=payload))
    try:
        result = await llm.complete(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    finally:
        await llm.aclose()
    assert result.content == "hi"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (0, 0, 0)
