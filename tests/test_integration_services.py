"""Integration test against real Redis + PostgreSQL (skipped by default).

Run with services up (e.g. ``docker compose up -d redis postgres``) and:

    RUN_INTEGRATION_TESTS=1 pytest tests/test_integration_services.py -v

Defaults target the host ports published by docker-compose (6380 / 5433).
Environment overrides: REDIS_URL, POSTGRES_DSN.
"""

import os

import httpx
import pytest

from app.config import Settings
from app.main import create_app

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_TESTS") != "1",
    reason="Set RUN_INTEGRATION_TESTS=1 (requires a reachable Redis + PostgreSQL, e.g. docker compose up -d redis postgres)",
)


async def test_real_redis_and_postgres_roundtrip():
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="mock",
        mock_llm_delay_ms=0,
        analytics_enabled=True,
        redis_url=os.environ.get("REDIS_URL", "redis://127.0.0.1:6380/0"),
        postgres_dsn=os.environ.get(
            "POSTGRES_DSN", "postgresql+asyncpg://semcache:semcache@127.0.0.1:5433/semcache"
        ),
        cache_key_prefix="semcache-itest",
        default_namespace="itest",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        assert app.state.analytics.available is True, app.state.analytics.init_error
        assert app.state.analytics.backend == "postgres"
        assert await app.state.cache.ping() is True

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://itest") as client:
            # Clean state for this namespace.
            await client.post("/v1/cache/invalidate", json={"namespace": "itest"})
            await client.post("/v1/metrics/reset")

            first = (await client.post("/v1/chat", json={"query": "What is the capital of France?", "namespace": "itest"})).json()
            assert first["cache"]["hit"] is False and first["cache"]["stored"] is True

            second = (
                await client.post("/v1/chat", json={"query": "Tell me the capital of France.", "namespace": "itest"})
            ).json()
            assert second["cache"]["hit"] is True
            assert second["usage"]["saved"] == first["usage"]["total"]

            metrics = (await client.get("/v1/metrics", params={"namespace": "itest"})).json()
            assert metrics["requests"] == 2
            assert metrics["cache_hits"] == 1 and metrics["cache_misses"] == 1
            assert metrics["tokens"]["saved"] == first["usage"]["total"]
            assert metrics["cost_usd"]["savings"] == pytest.approx(first["estimated_cost_usd"])
            assert metrics["by_namespace"]["itest"]["requests"] == 2

            stats = (await client.get("/v1/cache/stats")).json()
            assert stats["namespaces"]["itest"]["entries"] == 1

            listing = (await client.get("/v1/cache/entries", params={"namespace": "itest"})).json()
            assert listing["count"] == 1
            assert listing["entries"][0]["query"] == "What is the capital of France?"

            entry_id = listing["entries"][0]["id"]
            removed = (await client.post("/v1/cache/invalidate", json={"entry_id": entry_id})).json()
            assert removed["invalidated_entries"] == 1
            assert (await client.get("/v1/cache/stats")).json()["total_entries"] == 0

            # Metrics are persisted in PostgreSQL: reading them back uses the postgres backend.
            assert (await client.get("/v1/metrics")).json()["requests"] == 2
            reset = (await client.post("/v1/metrics/reset")).json()
            assert reset == {"reset": True, "analytics_backend": "postgres"}
            assert (await client.get("/v1/metrics")).json()["requests"] == 0
