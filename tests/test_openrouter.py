"""OpenRouter free-model support: settings defaults, factory, client headers, listing script."""

import json

import httpx
import pytest

from app.config import Settings
from app.llm.factory import create_llm
from app.llm.openai_client import OpenAICompatibleLLM
from scripts.openrouter_free_models import format_table, is_free_chat_model, select_free_models
from tests.helpers import FakeHTTPLLM, api_client

SAMPLE_MODELS = {
    "data": [
        {
            "id": "openrouter/free",
            "name": "Free Models Router",
            "context_length": 200000,
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
        },
        {
            "id": "z-ai/glm-5.3:free",
            "name": "Z.ai: GLM 5.3 (free)",
            "context_length": 1048576,
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        },
        {
            "id": "google/gemma-4-31b-it:free",
            "name": "Google: Gemma 4 31B (free)",
            "context_length": 262144,
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["image", "text", "video"], "output_modalities": ["text"]},
        },
        {
            "id": "z-ai/glm-5.3",
            "name": "Z.ai: GLM 5.3 (paid)",
            "pricing": {"prompt": "0.0000006", "completion": "0.0000022"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        },
        {
            "id": "google/lyria-4",
            "name": "Lyria 4 (audio)",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text", "audio"], "output_modalities": ["text", "audio"]},
        },
        {
            "id": "half-free",
            "pricing": {"prompt": "0", "completion": "0.000001"},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        },
        {"id": "no-pricing"},
        "not-a-dict",
    ]
}


# ── settings: free model is the OpenRouter default ───────────────────────
def test_openrouter_defaults_to_the_free_router_model():
    settings = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="sk-or-test")
    assert settings.llm_model == "openrouter/free"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_app_title == "LLMOps Semantic Cache"


def test_openrouter_explicit_model_is_preserved():
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_model="  z-ai/glm-5.3:free  ",
    )
    assert settings.llm_model == "z-ai/glm-5.3:free"


def test_empty_or_missing_llm_model_uses_provider_default():
    assert Settings(_env_file=None, llm_provider="mock", llm_model="  ").llm_model == "gpt-4o-mini"
    assert (
        Settings(_env_file=None, llm_provider="openai", openai_api_key="k", llm_model="").llm_model
        == "gpt-4o-mini"
    )
    assert (
        Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="k", llm_model="").llm_model
        == "openrouter/free"
    )


# ── factory ──────────────────────────────────────────────────────────────
async def test_factory_requires_openrouter_api_key():
    settings = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        create_llm(settings)


async def test_factory_builds_openrouter_client_with_attribution_headers():
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_site_url="https://example.com/app",
        openrouter_app_title="My Cache App",
    )
    llm = create_llm(settings)
    try:
        assert isinstance(llm, OpenAICompatibleLLM)
        assert llm._url == "https://openrouter.ai/api/v1/chat/completions"
        assert llm._api_key == "sk-or-test"
        assert llm._extra_headers == {"HTTP-Referer": "https://example.com/app", "X-Title": "My Cache App"}
    finally:
        await llm.aclose()


async def test_factory_omits_blank_openrouter_headers_and_honors_custom_base_url():
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_base_url="https://gateway.example/openrouter/",
        openrouter_site_url="   ",
        openrouter_app_title="",
    )
    llm = create_llm(settings)
    try:
        assert llm._url == "https://gateway.example/openrouter/chat/completions"
        assert llm._extra_headers == {}
    finally:
        await llm.aclose()


# ── client request with mocked OpenRouter response ───────────────────────
async def test_openrouter_chat_completion_roundtrip_with_mocked_transport():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = {key.lower(): value for key, value in request.headers.items()}
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "gen-test",
                "model": "z-ai/glm-5.3:free",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    llm = OpenAICompatibleLLM(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        extra_headers={"HTTP-Referer": "https://example.com/app", "X-Title": "LLMOps Semantic Cache"},
        transport=httpx.MockTransport(handler),
    )
    try:
        result = await llm.complete(
            model="z-ai/glm-5.3:free",
            messages=[{"role": "user", "content": "Capital of France?"}],
        )
    finally:
        await llm.aclose()

    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer sk-or-test"
    assert captured["headers"]["http-referer"] == "https://example.com/app"
    assert captured["headers"]["x-title"] == "LLMOps Semantic Cache"
    assert captured["body"] == {
        "model": "z-ai/glm-5.3:free",
        "messages": [{"role": "user", "content": "Capital of France?"}],
        "temperature": 0.0,
    }
    assert result.content == "Paris"
    assert result.model == "z-ai/glm-5.3:free"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (12, 3, 15)


async def test_health_reports_openrouter_provider_and_free_default_model():
    async with api_client(
        llm=FakeHTTPLLM(),
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
    ) as client:
        health = (await client.get("/health")).json()
        components = health["components"]
        assert components["llm_provider"] == "openrouter"
        assert components["llm_model"] == "openrouter/free"

        # Injected LLM override means no network call is made; the rest of the stack works normally.
        chat = (await client.post("/v1/chat", json={"query": "What is the capital of France?"})).json()
        assert chat["answer"] == "stub answer"
        assert chat["model"] == "openrouter/free"


# ── free-model listing helper ────────────────────────────────────────────
def test_is_free_chat_model_requires_zero_prices_and_text_output():
    free_chat = SAMPLE_MODELS["data"][1]
    assert is_free_chat_model(free_chat) is True
    assert is_free_chat_model(SAMPLE_MODELS["data"][0]) is True  # router (text output, image input ok)
    assert is_free_chat_model(SAMPLE_MODELS["data"][3]) is False  # paid
    assert is_free_chat_model(SAMPLE_MODELS["data"][4]) is False  # audio output
    assert is_free_chat_model(SAMPLE_MODELS["data"][5]) is False  # only prompt is free
    assert is_free_chat_model(SAMPLE_MODELS["data"][6]) is False  # missing pricing


def test_select_free_models_lists_router_first_then_sorted_ids():
    rows = select_free_models(SAMPLE_MODELS)
    assert [row["id"] for row in rows] == [
        "openrouter/free",
        "google/gemma-4-31b-it:free",
        "z-ai/glm-5.3:free",
    ]
    assert rows[0]["context_length"] == 200000
    assert rows[0]["input_modalities"] == ["text", "image"]
    assert rows[1]["name"] == "Google: Gemma 4 31B (free)"


def test_select_free_models_tolerates_empty_payload():
    assert select_free_models({}) == []
    assert select_free_models({"data": []}) == []
    assert select_free_models({"data": None}) == []


def test_format_table_contains_ids_context_and_empty_message():
    table = format_table(select_free_models(SAMPLE_MODELS))
    assert "openrouter/free" in table and "auto-router" in table
    assert "z-ai/glm-5.3:free" in table and "1.0M" in table
    assert "google/gemma-4-31b-it:free" in table and "262K" in table
    assert "200K" in table
    assert "No free text chat models" in format_table([])
