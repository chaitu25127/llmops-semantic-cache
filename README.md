# LLMOps — Semantic Caching & Cost Optimization

A production-style **semantic caching layer** that sits in front of any OpenAI-compatible LLM.
It embeds every incoming query, looks for a semantically similar cached answer in **Redis** using
cosine similarity, and returns the cached answer when similarity clears a configurable threshold —
avoiding redundant LLM API calls. On a miss it calls the LLM, caches the answer with a TTL, and
records full analytics in **PostgreSQL** so you can evaluate hit rate, latency, token consumption
and estimated cost savings.

Built with **Python, FastAPI, Redis, PostgreSQL and Docker**. Runs completely offline in mock mode
(zero API keys) and switches to real providers through environment variables — including
**OpenRouter's free models**, which need only a free OpenRouter API key.

---

## Feature Checklist

| Requirement | How it is implemented |
|---|---|
| Semantic caching layer in Redis that reuses LLM responses for semantically similar queries | `app/cache/store.py` (`RedisSemanticCache`) stores answer + embedding in Redis and returns the best match when `cosine_similarity ≥ threshold` |
| Embedding-based similarity matching | `app/embeddings/`: `mock` (deterministic hashed lexical vectors), `sentence_transformers` (local `all-MiniLM-L6-v2`), `openai` (`/embeddings`) |
| Configurable similarity thresholds | Global `SIMILARITY_THRESHOLD` (default **0.85**) + per-request `threshold` field on `POST /v1/chat` |
| Cache expiration policies | Per-entry TTL (`CACHE_TTL_SECONDS` default 3600 s, per-request `ttl_seconds`, clamped to `[CACHE_TTL_MIN_SECONDS, CACHE_TTL_MAX_SECONDS]`), fixed (non-sliding) expiry via Redis `EX` |
| Cache invalidation | `POST /v1/cache/invalidate` by `entry_id`, `namespace`, `namespace + model`, or `flush_all`; cache is also scoped by **model + temperature + system prompt + embedding model** so stale answers are never reused across scopes |
| Fallback mechanisms & reliable cache-miss handling | Redis unreachable/failing → bypass cache and call the LLM; embedding failure → bypass cache; cache write failure → answer still returned; PostgreSQL unavailable/disabled → in-memory analytics fallback; LLM transient errors retried with backoff, then HTTP 502 with error metrics |
| Cache-miss handling | Miss → LLM call → cost + token accounting → best-effort cache store → response; `cache: false` lets a client explicitly bypass lookup + store |
| Evaluate hit rate, latency, token consumption and estimated API cost savings | `scripts/benchmark.py` (expected-hit precision/recall, hit rate, latency avg/p50/p95 hit vs miss, tokens consumed/saved, cost savings, cross-checked against `/v1/metrics`), `GET /v1/metrics`, `scripts/metrics_report.py`, `python -m sdk metrics` |
| FastAPI + Redis + PostgreSQL + Docker | `app/main.py` / `app/api/routes.py`, `docker-compose.yml` (api + redis + postgres, healthchecks), `Dockerfile` |
| Real LLM with zero paid credits | `LLM_PROVIDER=openrouter` uses OpenRouter's free models (`openrouter/free` auto-router by default, or pin any `:free` model) — see [OpenRouter free models](#1-openrouter-free-models-recommended) |

Beyond the resume bullets: namespaces (per app/tenant), LRU eviction per namespace, thin Python SDK + CLI,
auto-generated Swagger docs, 138 automated tests (137 offline + 1 real-services integration test), graceful degradation everywhere.

---

## Architecture

```mermaid
flowchart LR
    C[Client / SDK] -->|POST /v1/chat| API[FastAPI service]
    API --> E[Embedding provider]
    E -->|query vector| CACHE[(Redis<br/>entries + embeddings + LRU index)]
    CACHE -->|best match, cosine >= threshold| HIT[Cache HIT: return stored answer]
    CACHE -->|no match / bypass| LLM[OpenAI-compatible LLM]
    LLM -->|answer + usage| STORE[Store answer + vector with TTL]
    STORE --> CACHE
    API -->|one record per request| PG[(PostgreSQL<br/>request_logs)]
    PG --> M[GET /v1/metrics<br/>benchmark reports]
    API -->|metrics fallback| MEM[In-memory ring buffer]
```

**Request flow** (`app/service.py::SemanticCacheService.chat`):

1. Resolve `namespace`, `model`, `temperature`, `system_prompt`, `threshold`, `ttl_seconds`
   and build a **scope** key: `model | t=temperature | sys=sha256(system_prompt) | emb=embedding_signature`.
2. Embed the query (timed).
3. Ask Redis for the most similar entry in the same `namespace` + `scope`:
   - **Hit** if `similarity ≥ threshold` → refresh LRU position, return the cached answer.
     LLM tokens consumed = 0; `usage.saved` = the tokens the original call used;
     `estimated_savings_usd` = its original estimated cost.
   - **Miss** → call the LLM → compute tokens/cost → store the answer with TTL → enforce
     `CACHE_MAX_ENTRIES_PER_NAMESPACE` with LRU eviction → return the fresh answer.
4. Record one analytics row (hit/miss, bypass, similarity, latency breakdown, tokens, cost, savings)
   in PostgreSQL (or the in-memory fallback).
5. Any infrastructure failure degrades gracefully instead of failing the chat request
   (see [Reliability & fallbacks](#reliability--fallbacks)).

---

## Quick Start (Docker, no API keys needed)

Prerequisites: Docker Desktop / Docker Engine with Compose v2.

```bash
# 1. (Optional) create a local config file — every default already works offline
cp .env.example .env

# 2. Build and start API + Redis + PostgreSQL
docker compose up --build -d

# 3. Check health (Redis + PostgreSQL should both be true)
docker compose ps
curl -s http://localhost:8000/health
```

Default mode is **offline mock mode**:

- `LLM_PROVIDER=mock` — deterministic fake LLM with a simulated 120 ms latency (`MOCK_LLM_DELAY_MS`),
- `EMBEDDING_PROVIDER=mock` — zero-dependency hashed lexical embeddings (`mock:384`),
- PostgreSQL and Redis are real, so the complete flow is exercised.

> **Want a real LLM without paying?** Jump to [OpenRouter free models](#1-openrouter-free-models-recommended):
> set `LLM_PROVIDER=openrouter`, paste a free key from <https://openrouter.ai/keys>, and run
> `docker compose up -d`. With `LLM_MODEL` empty the app uses `openrouter/free` (auto-selects any
> available free model); the Redis + PostgreSQL stack, benchmark and cache behaviour stay the same.

Swagger UI: <http://localhost:8000/docs> · ReDoc: <http://localhost:8000/redoc>

### Try it

```bash
# First query -> cache MISS (calls the "LLM", stored in Redis with a 1 hour TTL)
curl -s -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?"}'

# Semantically equivalent query -> cache HIT (LLM not called, cost 0, tokens saved)
curl -s -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me the capital of France."}'

# Metrics, cache stats, cached entries
curl -s http://localhost:8000/v1/metrics
curl -s http://localhost:8000/v1/cache/stats
curl -s "http://localhost:8000/v1/cache/entries?namespace=default"
```

> On Windows PowerShell use `curl.exe` (not the `curl` alias), or use the Python CLI/SDK shown below.

### Run the evaluation benchmark

```bash
docker compose exec api python scripts/benchmark.py --base-url http://localhost:8000
```

Or with the Makefile shortcuts: `make up`, `make benchmark`, `make report`, `make test`, `make down`, `make clean`.

The benchmark resets metrics, purges its own namespace (`benchmark`), sends canonical queries
(expected miss), paraphrases (expected hit) and unrelated queries (expected miss), then prints
hit rate, precision/recall of semantic hits, latency, tokens and cost savings and cross-checks
the API's `/v1/metrics`. Sample output is in [Evaluation](#evaluation-benchmark--metrics).

### Use the Python SDK / CLI (optional, from the host)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m sdk --base-url http://localhost:8000 chat "What is the capital of France?"
python -m sdk --base-url http://localhost:8000 chat "Tell me the capital of France."
python -m sdk --base-url http://localhost:8000 metrics
python -m sdk --base-url http://localhost:8000 stats
python -m sdk --base-url http://localhost:8000 invalidate --namespace default
```

```python
from sdk import SemanticCacheClient

with SemanticCacheClient("http://localhost:8000") as client:
    first = client.chat("What is the capital of France?", namespace="support-bot")
    second = client.chat("Tell me the capital of France.", namespace="support-bot")
    print(first["cache"]["hit"], second["cache"]["hit"])  # False True
    print(second["usage"]["saved"], second["estimated_savings_usd"])
    print(client.metrics(namespace="support-bot")["hit_rate"])
```

### Stop

```bash
docker compose down        # keeps the PostgreSQL volume
docker compose down -v     # also deletes the PostgreSQL volume (clean slate)
```

---

## Using Real Providers

Everything is driven by environment variables (put them in `.env` next to `docker-compose.yml`;
Compose interpolates `.env` into the `api` container, and the host process reads it too).

### 1. OpenRouter free models (recommended)

[OpenRouter](https://openrouter.ai) exposes an OpenAI-compatible API with a rotating catalogue of
**free models** (ids ending in `:free`, plus the `openrouter/free` auto-router). This project has
first-class support for it: set `LLM_PROVIDER=openrouter` and provide a free API key.

1. Create a free key at <https://openrouter.ai/keys>.
2. Set these values in `.env`:

```dotenv
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-or-v1-...    # paste your free OpenRouter key here
# Leave LLM_MODEL empty to use "openrouter/free" (auto-router across available free models),
# or pin a specific free model:
# LLM_MODEL=z-ai/glm-5.3:free
LLM_TIMEOUT_SECONDS=60
```

3. Recreate the API container and check health:

```bash
docker compose up -d
curl -s http://localhost:8000/health
# -> components.llm_provider = "openrouter", components.llm_model = "openrouter/free"
```

The first (miss) request calls OpenRouter and stores the answer + embedding in Redis; a paraphrased
query is then served from Redis without another OpenRouter call. `/v1/chat` responses carry the
`model` (`openrouter/free` or your pinned id), OpenRouter's reported token usage and the request id.
The container fails fast with a clear message if `OPENROUTER_API_KEY` is missing.

**Free models listed by OpenRouter at the time of writing (checked 2026-12-30).** The catalogue
changes often — run the helper to get the live list from OpenRouter's public models API (no key needed):

```bash
python scripts/openrouter_free_models.py     # or: docker compose exec api python scripts/openrouter_free_models.py
```

```text
MODEL ID                                            CONTEXT  NAME
--------------------------------------------------  -------  ------------------------
openrouter/free                                     200K     auto-router: picks any available free model
google/gemma-4-26b-a4b-it:free                      262K     Google: Gemma 4 26B A4B  (free)
google/gemma-4-31b-it:free                          262K     Google: Gemma 4 31B (free)
liquid/lfm-3-1.7b:free                              262K     LiquidAI: LFM3-1.7B (free)
nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free  256K     NVIDIA: Nemotron 3 Nano Omni (free)
nvidia/nemotron-3-ultra-550b-a55b:free              1.0M     NVIDIA: Nemotron 3 Ultra (free)
nvidia/nemotron-3.5-lightning:free                  1.0M     NVIDIA: Nemotron 3.5 Lightning (free)
nvidia/nemotron-3.5-super-vl:free                   1.0M     NVIDIA: Nemotron 3.5 Super VL (free)
particle-ai/particle-1:free                         1.0M     Particle AI: Particle-1 (free)
prime-intellect/intellect-4:free                    1.0M     Prime Intellect: INTELLECT-4 (free)
recursive/flint-v1.1:free                           262K     Recursive: Flint 1.1 (free)
scaledown/toolcall:free                             1.0M     ScaleDown: Toolcall (free)
z-ai/glm-5.3:free                                   1.0M     Z.ai: GLM 5.3 (free)
~recursive/flint-latest:free                        262K     Recursive: Flint Latest (free)
~z-ai/glm-latest:free                               1.0M     Z.ai: GLM Latest (free)
```

Things to know about OpenRouter free models:

- **Rate limits:** 50 free-model requests/day on a new account, or 1,000/day after purchasing at
  least 10 credits (per OpenRouter's FAQ). The benchmark needs only 19 LLM calls for its 46 queries
  (the other 27 are cache hits), so it fits in the 50/day tier — and the cache means repeated or
  paraphrased queries never consume your daily quota.
- **Timeouts:** free reasoning models (GLM 5.3, Nemotron Ultra, …) can be slow; `LLM_TIMEOUT_SECONDS=60`
  is the default in `.env.example` and Compose. Raise it if you hit timeouts.
- **Availability:** free endpoints come and go and can return `429` (rate-limited) or `404` (model
  offline). Transient `429`/5xx errors are retried (`LLM_MAX_RETRIES`). If a pinned `:free` model is
  unavailable, pin another id from the live list or leave `LLM_MODEL` empty to use `openrouter/free`.
- **Pricing / savings:** `:free` models and `openrouter/free` are priced at **$0**, so
  `estimated_cost_usd` and `estimated_savings_usd` are `0.0` while **token savings are still
  recorded**. To express savings against a paid equivalent, override that model's price — e.g.
  `PRICING_JSON={"openrouter/free": [0.15, 0.60]}` — or use a paid model.
- **Privacy:** free endpoints may log prompts for training (OpenRouter asks you to opt in to free
  endpoints in its privacy settings). Don't send sensitive data; use paid/ZDR models for that.
- **Cache scope:** the model id is part of the cache scope, so answers cached under
  `openrouter/free` are not served to a request pinned to `z-ai/glm-5.3:free`.
- **Embeddings are separate:** they stay local/mock unless you set `EMBEDDING_PROVIDER=openai`.

### 2. Any other OpenAI-compatible API

Works with OpenAI, Azure-compatible gateways, Groq, Together, vLLM, LM Studio, Ollama's OpenAI
endpoint, … Set `OPENAI_BASE_URL` for non-OpenAI endpoints:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini                      # or your provider's model name
OPENAI_BASE_URL=https://api.openai.com/v1  # e.g. http://host.docker.internal:11434/v1 for local Ollama
```

```bash
docker compose up -d            # recreates the api container with the new env
curl -s http://localhost:8000/health   # components.llm_provider should be "openai"
```

`LLM_MODEL` must exist in the price table for accurate cost estimates — otherwise the `default`
price is used. Update prices with `PRICING_JSON` (see [Cost model](#cost-model)).

### 3. Real semantic embeddings — local sentence-transformers

`EMBEDDING_PROVIDER=sentence_transformers` runs `all-MiniLM-L6-v2` locally (no embedding API
costs, true semantic matching of synonyms and rephrasings).

**Docker** (bakes PyTorch CPU + sentence-transformers into the image; large download on first build,
the Hugging Face model is cached in the `hf_cache` volume):

```dotenv
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
INSTALL_ML=true
```

```bash
docker compose up --build -d    # rebuild needed because INSTALL_ML changed
# first request(s) or the background warmup download the model (~90 MB)
```

**Local dev** (faster iteration): `pip install -r requirements-ml.txt`, set
`EMBEDDING_PROVIDER=sentence_transformers` in `.env`, start the API locally.

> Switching embedding models changes the embedding signature inside the cache scope, so old
> entries written with another embedder are never compared with new vectors. Purge them with
> `python -m sdk invalidate --flush-all` or let their TTL expire.

### 4. Real embeddings via API (optional)

```dotenv
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=sk-...
```

Note: embeddings are generated for every request, hits included; local sentence-transformers has
no per-query API cost.

### Cost model

Default list prices (USD per 1M tokens, **estimates** — verify current prices with your provider):

| Model | Input | Output |
|---|---|---|
| `gpt-4o-mini` | 0.15 | 0.60 |
| `gpt-4o` | 2.50 | 10.00 |
| `gpt-4.1` | 2.00 | 8.00 |
| `gpt-4.1-mini` | 0.40 | 1.60 |
| `gpt-4.1-nano` | 0.10 | 0.40 |
| `gpt-3.5-turbo` | 0.50 | 1.50 |
| `default` (fallback, also used by unknown models) | 0.15 | 0.60 |
| OpenRouter free models (`*:free`, `openrouter/free`) | 0.00 | 0.00 |

Model lookup is exact first, then free-model patterns (`*:free`, `openrouter/free` → $0), then
longest-prefix (so `gpt-4o-mini-2024-07-18` maps to `gpt-4o-mini`), then `default`. Override or
extend with `PRICING_JSON` (explicit entries also override the $0 default for free model ids):

```dotenv
PRICING_JSON={"gpt-4o-mini": [0.15, 0.60], "my-model": [0.50, 1.50], "default": [0.20, 0.80]}
# or: {"my-model": {"input": 0.50, "output": 1.50}}
```

Cost = `prompt_tokens / 1e6 * input_price + completion_tokens / 1e6 * output_price`.
Savings on a hit = the original call's estimated cost (stored with the cache entry); the baseline
("without cache") = actual spend + savings. In mock mode token counts are approximated from text
length, so numbers are illustrative.

---

## Local Development (without Docker for the API)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

docker compose up -d redis postgres     # only the dependencies
cp .env.example .env                    # defaults: mock providers, 127.0.0.1:6380 (Redis) / 127.0.0.1:5433 (Postgres)

uvicorn app.main:app --reload --port 8000
# open http://localhost:8000/docs
```

> Compose publishes Redis on host port **6380** and PostgreSQL on host port **5433** (bound to
> `127.0.0.1`) so they do not collide with a Redis/PostgreSQL already running on the default
> 6379/5432 ports. Inside the Compose network the API still uses `redis:6379` and `postgres:5432`.
> Override with `REDIS_HOST_PORT` / `POSTGRES_HOST_PORT` if needed.

### Tests

```bash
pytest                                   # 138 collected: 137 pass, 1 gated integration test skipped
```

- Unit tests: vector similarity, mock embeddings, pricing, Redis cache store (via `fakeredis`:
  threshold boundary, scope isolation, TTL expiry, LRU eviction, invalidation modes, stats/listing),
  service orchestration with fallbacks, OpenAI-compatible client via `httpx.MockTransport`
  (retries, 4xx, malformed payloads), OpenRouter defaults / headers / factory validation and the
  free-model listing helper.
- API tests: the real FastAPI app in-process via ASGI + `fakeredis` + mocked LLM (chat flow,
  validation, namespaces, cache endpoints, metrics, 502 errors, Redis outage degradation).
- Gated integration test against **real Redis + PostgreSQL** (run after `docker compose up -d redis postgres`; it defaults to `127.0.0.1:6380` and `127.0.0.1:5433`, override with `REDIS_URL` / `POSTGRES_DSN`):

```bash
# bash
RUN_INTEGRATION_TESTS=1 pytest tests/test_integration_services.py -v
# PowerShell
$env:RUN_INTEGRATION_TESTS="1"; .\.venv\Scripts\python.exe -m pytest tests/test_integration_services.py -v
```

Verified locally: `137 passed, 1 skipped` without services, and `138 passed` with `RUN_INTEGRATION_TESTS=1` against the running Compose stack.

---

## Configuration Reference

All settings are environment variables (or `.env`), case-insensitive. Invalid values fail fast at startup.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` (offline), `openai` (any OpenAI-compatible `/chat/completions`), or `openrouter` (OpenRouter free models) |
| `OPENAI_API_KEY` | *(empty)* | Required for `LLM_PROVIDER=openai` (also used by `EMBEDDING_PROVIDER=openai`) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL for `LLM_PROVIDER=openai` chat completions and `EMBEDDING_PROVIDER=openai` embeddings |
| `OPENROUTER_API_KEY` | *(empty)* | Required for `LLM_PROVIDER=openrouter`; create a free key at <https://openrouter.ai/keys> |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API base URL |
| `OPENROUTER_SITE_URL` | *(empty)* | Optional OpenRouter attribution header (`HTTP-Referer`) |
| `OPENROUTER_APP_TITLE` | `LLMOps Semantic Cache` | Optional OpenRouter attribution header (`X-Title`) |
| `LLM_MODEL` | `openrouter/free` for `openrouter`; `gpt-4o-mini` for `mock`/`openai` | Default model when a request omits `model`. Empty/unset → provider default; pin e.g. `z-ai/glm-5.3:free` |
| `LLM_TEMPERATURE` | `0.0` | Default sampling temperature; part of the cache scope |
| `LLM_TIMEOUT_SECONDS` | `60` | Upstream request timeout |
| `LLM_MAX_RETRIES` | `1` | Extra attempts for network errors / 408 / 409 / 429 / 5xx (exponential backoff) |
| `MOCK_LLM_DELAY_MS` | `0` (`120` in `.env.example`/Compose) | Simulated latency of the mock LLM; makes offline latency comparisons meaningful |
| `EMBEDDING_PROVIDER` | `mock` | `mock`, `sentence_transformers`, or `openai` |
| `EMBEDDING_DIM` | `384` | Vector size for **mock** embeddings only |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local model id for `sentence_transformers` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Model id for `openai` embeddings |
| `EMBEDDING_TIMEOUT_SECONDS` | `15` | Timeout for OpenAI embeddings |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL (Compose overrides to `redis://redis:6379/0`; `.env.example` points host-local dev at `redis://127.0.0.1:6380/0`) |
| `REDIS_TIMEOUT_SECONDS` | `2` | Connect / socket timeout so a dead Redis fails over quickly |
| `POSTGRES_DSN` | `postgresql+asyncpg://semcache:semcache@localhost:5432/semcache` | Async SQLAlchemy DSN (Compose overrides to `...@postgres:5432/semcache`; `.env.example` uses `127.0.0.1:5433` for host-local dev) |
| `ANALYTICS_ENABLED` | `true` | `false` → skip PostgreSQL entirely, use in-memory metrics |
| `CACHE_ENABLED` | `true` | Global kill-switch; `false` bypasses the cache for every request |
| `SIMILARITY_THRESHOLD` | `0.85` | Default minimum cosine similarity for a hit (0 < x ≤ 1) |
| `CACHE_TTL_SECONDS` | `3600` | Default TTL for stored answers |
| `CACHE_TTL_MIN_SECONDS` | `10` | Lower clamp for `ttl_seconds` |
| `CACHE_TTL_MAX_SECONDS` | `604800` (7 days) | Upper clamp for `ttl_seconds` |
| `CACHE_MAX_ENTRIES_PER_NAMESPACE` | `1000` | Live entries kept per namespace; least-recently-used entries are evicted |
| `CACHE_KEY_PREFIX` | `semcache` | Redis key prefix |
| `DEFAULT_NAMESPACE` | `default` | Namespace used when a request omits `namespace` |
| `PRICING_JSON` | *(none)* | JSON overrides for the price table (also overrides the $0 price of free models, e.g. to impute a paid-equivalent baseline) |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `INSTALL_ML` | `false` | **Build-time** Docker arg: install CPU PyTorch + sentence-transformers |

---

## API Reference

Base URL in Compose: `http://localhost:8000`. Interactive docs at `/docs`.

### `POST /v1/chat` — answer a query through the semantic cache

Request fields (unknown fields are rejected with `422`):

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string, 1–8000 chars | required | Leading/trailing whitespace is trimmed; blank queries are rejected |
| `namespace` | string `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$` | `DEFAULT_NAMESPACE` | Cache partition per app/tenant |
| `model` | string | `LLM_MODEL` | Overrides the model; part of the cache scope |
| `system_prompt` | string ≤ 4000 | none | Part of the cache scope |
| `temperature` | float 0–2 | `LLM_TEMPERATURE` | Part of the cache scope |
| `threshold` | float (0, 1] | `SIMILARITY_THRESHOLD` | Per-request similarity threshold |
| `ttl_seconds` | int ≥ 1 | `CACHE_TTL_SECONDS` | Clamped to `[CACHE_TTL_MIN_SECONDS, CACHE_TTL_MAX_SECONDS]` |
| `cache` | bool | `true` | `false` → bypass lookup and store for this request |

```bash
curl -s -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me the capital of France.", "namespace": "support-bot", "threshold": 0.85, "ttl_seconds": 600}'
```

Example response (second, paraphrased request → cache hit):

```json
{
  "request_id": "b7defb300b7647b2ad86d52a914f1498",
  "answer": "[mock:gpt-4o-mini] What is the capital of France?\n\nThis is a deterministic simulated answer generated offline (no external LLM call was made).",
  "model": "gpt-4o-mini",
  "namespace": "default",
  "cache": {
    "hit": true,
    "similarity": 1.0,
    "matched_query": "What is the capital of France?",
    "matched_entry_id": "dc5aba46740248a2b93f444669e5e74b",
    "threshold": 0.85,
    "lookup_ms": 2.61,
    "bypassed": false,
    "bypass_reason": null,
    "stored": false
  },
  "usage": { "prompt": 0, "completion": 0, "total": 0, "saved": 47 },
  "estimated_cost_usd": 0.0,
  "estimated_savings_usd": 0.00002325,
  "latency": { "total_ms": 2.78, "embedding_ms": 0.13, "cache_lookup_ms": 2.61, "llm_ms": 0.0 }
}
```

Key response fields:

- `cache.hit`, `cache.similarity` (cosine similarity of the best match), `cache.matched_query`,
  `cache.matched_entry_id`, `cache.threshold`, `cache.lookup_ms`
- `cache.bypassed` + `cache.bypass_reason` (`cache_disabled`, `disabled_by_request`,
  `embedding_failed`, `cache_lookup_failed`, `cache_unavailable`)
- `cache.stored` — whether a miss answer was written to Redis
- `usage`: `prompt` / `completion` / `total` tokens consumed by this request (0 on a hit) and
  `saved` tokens avoided on a hit
- `estimated_cost_usd` (0 on a hit), `estimated_savings_usd` (0 on a miss)
- `latency`: `total_ms`, `embedding_ms`, `cache_lookup_ms`, `llm_ms`

Errors: `422` validation error · `502` LLM provider failure
(`{"detail": "LLM provider error: ...", "error_type": "llm_provider_error"}`).

### `POST /v1/cache/invalidate` — remove cached entries

Provide **exactly one** target:

```bash
# one entry
curl -s -X POST http://localhost:8000/v1/cache/invalidate -H "Content-Type: application/json" \
  -d '{"entry_id": "<id from /v1/cache/entries>"}'
# an entire namespace
curl -s -X POST http://localhost:8000/v1/cache/invalidate -H "Content-Type: application/json" \
  -d '{"namespace": "support-bot"}'
# only entries of one model inside a namespace (case-insensitive)
curl -s -X POST http://localhost:8000/v1/cache/invalidate -H "Content-Type: application/json" \
  -d '{"namespace": "support-bot", "model": "gpt-4o-mini"}'
# everything
curl -s -X POST http://localhost:8000/v1/cache/invalidate -H "Content-Type: application/json" \
  -d '{"flush_all": true}'
```

Response: `{"invalidated_entries": 3, "flush_all": false, "namespace": "support-bot", "entry_id": null, "model": null}`
(`invalidated_entries` counts live entries actually removed; already-expired entries count as 0).

### `GET /v1/cache/stats` — live entry counts

```json
{"total_entries": 2, "namespaces": {"default": {"entries": 2, "max_entries": 1000}}, "max_entries_per_namespace": 1000}
```

### `GET /v1/cache/entries?namespace=default&limit=50` — inspect cached entries

Most recently used first, without embeddings or answer text. `limit` is 1–500.

### `GET /v1/metrics?namespace=...` — aggregated analytics

Aggregated from PostgreSQL when available, otherwise from the in-memory fallback
(`requests` includes errored ones; `hit_rate = cache_hits / (cache_hits + cache_misses)`, i.e. over
completed requests; bypassed requests count as misses and in `cache_bypasses`).

```json
{
  "requests": 3, "completed": 3, "errors": 0,
  "cache_hits": 1, "cache_misses": 2, "cache_bypasses": 0, "hit_rate": 0.3333,
  "tokens": {"consumed": 241, "saved": 118, "baseline_without_cache": 359, "saved_pct": 32.87},
  "cost_usd": {"actual": 0.00004444, "baseline_without_cache": 0.00006406, "savings": 0.00001962, "savings_pct": 30.63},
  "latency_ms": {
    "total": {"avg": 41.2, "p50": 2.1, "p95": 121.5},
    "hit":   {"avg": 2.1, "p50": 2.1, "p95": 2.3},
    "miss":  {"avg": 60.7, "p50": 120.4, "p95": 121.0}
  },
  "by_namespace": {"default": { "...": "same shape, without by_namespace" }}
}
```

(Values above are illustrative; latency is server-side and includes embedding + cache lookup + LLM.)

### `POST /v1/metrics/reset` — clear analytics (demo/benchmark helper; does not touch the cache)

### `GET /health` — component status

`200` with `status: "ok"` when Redis answers, `"degraded"` otherwise. `components` reports
`redis`, `postgres`, `analytics_backend` (`postgres` | `memory`), `analytics_init_error`,
`llm_provider`, `llm_model`, `embedding_provider`, `embedding_signature`, `cache_enabled`.

---

## Evaluation: Benchmark & Metrics

`scripts/benchmark.py` drives the running API over HTTP and measures what the resume bullet asks for:

**Dataset** (`data/benchmark_queries.json`, synthetic):
- 9 topic groups; each group sends its **canonical** query (expected **miss**, populates the cache)
  followed by 3 **paraphrases** (expected **hit**) → 36 queries, 27 expected hits.
- 10 **unrelated** queries (expected **miss**): overlapping-topic traps such as
  *"What is the capital of Japan?"* vs *"What is the capital of France?"* and
  *"How do I install Docker on Ubuntu?"* vs the Docker Compose group.
- Total: **46 queries** (19 expected misses, 27 expected hits).

**Metrics computed** (independently from the raw responses, then cross-checked against `/v1/metrics`):

- **Hit rate** = hits / total queries.
- **Matching quality**: *recall* = expected hits captured / expected hits;
  *precision* = true hits / all hits (any hit on an unrelated query is a false hit);
  *expectation accuracy* = queries where actual hit/miss matched the expectation.
- **Latency**: avg / p50 / p95 of server-side `latency.total_ms`, separately for hits and misses,
  plus average latency reduction on hits.
- **Tokens**: consumed by actual LLM calls, saved by cache hits, baseline (= consumed + saved),
  and % avoided.
- **Cost**: actual spend, baseline without cache, estimated savings and savings %.

**Options**:

```bash
python scripts/benchmark.py --help
python scripts/benchmark.py --base-url http://localhost:8000 --threshold 0.9
python scripts/benchmark.py --base-url http://localhost:8000 --json-out results/benchmark.json
python scripts/benchmark.py --base-url http://localhost:8000 --keep-metrics --keep-cache
```

By default it resets metrics and purges the `benchmark` namespace so runs are reproducible.
Exit code `0` = success, `2` = the `/v1/metrics` cross-check did not match, `1` = API unreachable / request failed.

### Sample benchmark output (offline mock mode, Docker Compose)

Actual run against the Docker Compose stack (mock providers, real Redis + PostgreSQL, `SIMILARITY_THRESHOLD=0.85`, `MOCK_LLM_DELAY_MS=120`):

```text
==============================================================================
 Semantic Cache Benchmark
==============================================================================
 Base URL          : http://localhost:8000
 API status        : ok (version 1.0.0)
 LLM provider      : mock
 Embedding         : mock:384
 Analytics backend : postgres
 Namespace         : benchmark
 Dataset           : /app/data/benchmark_queries.json (46 queries)
 Threshold         : server default
 Purged            : 0 stale entries in 'benchmark'

[ 1/46] OK   MISS (expected MISS) sim=  -     124.88ms  What is the capital of France?
[ 2/46] OK   HIT  (expected HIT ) sim=1.000     4.82ms  Tell me the capital of France.
[ 3/46] OK   HIT  (expected HIT ) sim=1.000     3.70ms  Name the capital of France.
[ 4/46] OK   HIT  (expected HIT ) sim=1.000     3.66ms  What's the capital of France?
[ 5/46] OK   MISS (expected MISS) sim=  -     125.26ms  How do I reverse a list in Python?
[ 6/46] OK   HIT  (expected HIT ) sim=1.000     2.48ms  Reverse a list in Python.
[ 7/46] OK   HIT  (expected HIT ) sim=1.000     2.78ms  How can I reverse a list in Python?
[ 8/46] OK   HIT  (expected HIT ) sim=1.000     2.56ms  How do you reverse a list in Python?
[ 9/46] OK   MISS (expected MISS) sim=  -     125.76ms  How does semantic caching with Redis work?
[10/46] OK   HIT  (expected HIT ) sim=0.921     4.10ms  Explain semantic caching with Redis.
[11/46] OK   HIT  (expected HIT ) sim=0.921     4.42ms  What is semantic caching with Redis?
[12/46] OK   HIT  (expected HIT ) sim=0.921     4.81ms  Describe semantic caching with Redis.
[13/46] OK   MISS (expected MISS) sim=  -     125.74ms  How do I start containers with Docker Compose?
[14/46] OK   HIT  (expected HIT ) sim=1.000     4.34ms  Start containers with Docker Compose.
[15/46] OK   HIT  (expected HIT ) sim=1.000     3.93ms  How can I start containers using Docker Compose?
[16/46] OK   HIT  (expected HIT ) sim=1.000     3.92ms  How do you start containers with Docker Compose?
[17/46] OK   MISS (expected MISS) sim=  -     126.05ms  What is the difference between an INNER JOIN and a LEFT JOIN in SQL?
[18/46] OK   HIT  (expected HIT ) sim=1.000     3.67ms  Explain the difference between INNER JOIN and LEFT JOIN in SQL.
[19/46] OK   HIT  (expected HIT ) sim=1.000     3.71ms  What's the difference between INNER JOIN and LEFT JOIN in SQL?
[20/46] OK   HIT  (expected HIT ) sim=1.000     2.63ms  Difference between INNER JOIN and LEFT JOIN in SQL?
[21/46] OK   MISS (expected MISS) sim=  -     124.81ms  How does JWT authentication work?
[22/46] OK   HIT  (expected HIT ) sim=0.888     4.82ms  Explain JWT authentication.
[23/46] OK   HIT  (expected HIT ) sim=0.888     3.88ms  What is JWT authentication?
[24/46] OK   HIT  (expected HIT ) sim=0.888     3.27ms  Describe JWT authentication.
[25/46] OK   MISS (expected MISS) sim=  -     124.77ms  What is the difference between HTTP and HTTPS?
[26/46] OK   HIT  (expected HIT ) sim=1.000     4.69ms  Explain the difference between HTTP and HTTPS.
[27/46] OK   HIT  (expected HIT ) sim=1.000     4.55ms  What's the difference between HTTP and HTTPS?
[28/46] OK   HIT  (expected HIT ) sim=1.000     3.32ms  Difference between HTTP and HTTPS?
[29/46] OK   MISS (expected MISS) sim=  -     125.55ms  What are the advantages of GraphQL over REST?
[30/46] OK   HIT  (expected HIT ) sim=0.916     4.01ms  List the advantages of GraphQL over REST.
[31/46] OK   HIT  (expected HIT ) sim=1.000     3.88ms  Explain the advantages of GraphQL over REST.
[32/46] OK   HIT  (expected HIT ) sim=1.000     3.22ms  What are the advantages of GraphQL compared to REST?
[33/46] OK   MISS (expected MISS) sim=  -     127.20ms  How do I undo the last commit in Git?
[34/46] OK   HIT  (expected HIT ) sim=1.000     5.97ms  Undo the last commit in Git.
[35/46] OK   HIT  (expected HIT ) sim=1.000     5.39ms  How can I undo the last commit in Git?
[36/46] OK   HIT  (expected HIT ) sim=1.000     6.46ms  How do you undo the last commit in Git?
[37/46] OK   MISS (expected MISS) sim=  -     127.93ms  Write a Python function that merges two sorted lists.
[38/46] OK   MISS (expected MISS) sim=  -     130.03ms  What is the weather forecast for Paris tomorrow?
[39/46] OK   MISS (expected MISS) sim=  -     128.85ms  Explain how the TCP three-way handshake works.
[40/46] OK   MISS (expected MISS) sim=  -     129.11ms  What is the capital of Japan?
[41/46] OK   MISS (expected MISS) sim=  -     127.66ms  How do I install Docker on Ubuntu?
[42/46] OK   MISS (expected MISS) sim=  -     128.70ms  Give me a recipe for vegetarian lasagna.
[43/46] OK   MISS (expected MISS) sim=  -     127.10ms  Who painted the Mona Lisa?
[44/46] OK   MISS (expected MISS) sim=  -     128.47ms  How do I convert a JSON string to a dictionary in Python?
[45/46] OK   MISS (expected MISS) sim=  -     128.33ms  What is the boiling point of water at sea level?
[46/46] OK   MISS (expected MISS) sim=  -     129.49ms  How do banks calculate compound interest?

------------------------------------------------------------------------------
 Results
------------------------------------------------------------------------------
 Total queries                : 46
 Cache hits / misses          : 27 / 19  (hit rate 58.70%)
 Expected hits caught         : 27/27  (recall 100.00%)
 Hit precision                : 100.00%  (false hits: 0)
 Expectation accuracy         : 100.00%  (46/46)

------------------------------------------------------------------------------
 Response Latency (server-side, ms)
------------------------------------------------------------------------------
 All    : avg    54.88 | p50     4.82 | p95   129.04
 Hits   : avg     4.04 | p50     3.92 | p95     5.80
 Misses : avg   127.14 | p50   127.20 | p95   129.54
 Average latency reduction on hits: 96.83%

------------------------------------------------------------------------------
 Token Consumption
------------------------------------------------------------------------------
 Consumed by actual LLM calls : 1,009
 Saved by cache hits          : 1,437
 Baseline without cache       : 2,446
 Tokens avoided               : 58.75%

------------------------------------------------------------------------------
 Estimated Cost (USD, configured price table)
------------------------------------------------------------------------------
 Actual spend                 : $0.000485
 Baseline without cache       : $0.001176
 Estimated savings            : $0.000691  (58.74%)
 Note: cost figures are estimates from the configured per-model price table.

------------------------------------------------------------------------------
 Cross-check: API /v1/metrics vs. independent calculation
------------------------------------------------------------------------------
 requests_logged         : OK
 hits_logged             : OK
 tokens_saved_logged     : OK
 cost_savings_logged     : OK

 /v1/metrics (namespace=benchmark)
Requests            : 46 (completed 46, errors 0)
Cache               : 27 hits / 19 misses / 0 bypassed  ->  hit rate 58.70%
Tokens              : consumed 1,009 | saved 1,437 | baseline 2,446  ->  avoided 58.75%
Estimated cost (USD): actual $0.000485 | baseline $0.001176 | savings $0.000691  ->  saved 58.74%
Latency total (ms)  : avg 54.88 | p50 4.82 | p95 129.04
Latency hits   (ms) : avg 4.04 | p50 3.92 | p95 5.80
Latency misses (ms) : avg 127.14 | p50 127.20 | p95 129.54

 Detailed results written to results/benchmark.json
```

### Reading the numbers

- **In mock mode** the 120 ms `MOCK_LLM_DELAY_MS` simulates provider latency, and mock embeddings are
  *lexical* (stopword removal + hashed word/character n-gram features), so paraphrases are built from
  function-word / instruction-verb variations that share the same content words. That keeps the
  offline demo deterministic and key-free; it is not a measure of transformer embedding quality.
- **With real providers** (`sentence_transformers` + an OpenAI-compatible LLM) the same script and
  dataset work unchanged, and you can add harder paraphrases / your own traffic. Hit rate then
  depends on your query distribution and threshold.
- **With OpenRouter free models** the benchmark still measures hit rate, latency and token savings,
  and every cache hit saves a free-tier request from your daily quota (50/day, or 1,000/day with ≥10
  credits). Because `:free` models cost $0, `estimated_cost_usd` / `estimated_savings_usd` report
  `$0.00`; set `PRICING_JSON={"openrouter/free": [0.15, 0.60]}` (or your pinned model id) if you want
  to value the saved tokens at a paid model's price.
- **Savings** are estimated from the configured price table and the real token counts reported by
  your provider: `saved tokens` are the tokens the avoided call would have used, and
  `savings %` = savings / baseline without cache. Examples with illustrative pricing: saving 45% of
  10M `gpt-4o-mini` tokens/month ≈ 4.5M tokens × ($0.15–$0.60)/1M ≈ **$0.68–$2.70/month**;
  the same hit rate on `gpt-4o` ($2.50–$10/1M) ≈ **$11–$45/month**; the benefit scales with
  traffic, model price and hit rate.
- With real embeddings there is also an embedding step on every request. Local
  `sentence-transformers` has no API cost; OpenAI embeddings add a small per-query cost.

The live API exposes the same aggregates in `GET /v1/metrics` (optionally filtered by namespace) and
the `scripts/metrics_report.py` / `python -m sdk metrics` helpers print them with cache stats.

---

## How the Cache Works

**Redis data model** (all keys under `CACHE_KEY_PREFIX`, default `semcache`):

| Key | Type | Purpose |
|---|---|---|
| `{prefix}:entry:{entry_id}` | string + TTL | JSON entry: query, response, embedding, model, scope, token counts, cost, created_at, ttl |
| `{prefix}:ns:{namespace}:lru` | sorted set | entry ids scored by a monotonic access sequence (`{prefix}:seq`) → strict LRU ordering across workers even within one clock tick |
| `{prefix}:ns:{namespace}:accessed` | hash | entry id → epoch seconds of last access (display only) |
| `{prefix}:namespaces` | set | known namespaces for stats / flush |

**Lookup**: newest-first scan of the namespace index → best cosine similarity among entries in the
same scope → hit when `best_similarity ≥ threshold` (inclusive). Hits bump LRU position; entry TTL
is fixed from creation and never extended by hits.

**Scope isolation** — entries are only compared when `model`, `temperature`, `system_prompt` hash and
embedding signature all match. A query cached for `gpt-4o-mini` at temperature 0 with no system
prompt will never answer a `gpt-4o` / temperature 0.7 / pirate-system-prompt request, and vectors
from different embedding models are never mixed.

**Expiration & eviction**:
- Redis `EX` removes entries after the (clamped) TTL; expired ids are cleaned lazily from the
  index during lookups, stores and stats.
- After each store, if a namespace exceeds `CACHE_MAX_ENTRIES_PER_NAMESPACE`, expired ids are
  dropped first and then the least-recently-used live entries are evicted (`ZPOPMIN`).

**Why brute force instead of a vector index?** Plain Redis 7 (no Redis Stack/RediSearch module)
keeps the Docker setup minimal and works with every managed Redis. Each lookup reads the namespace
entries (bounded by the max-entries setting) and compares vectors in NumPy. For large caches, swap
`lookup` for a RediSearch KNN / `VECTOR` index, Redis 8 vector sets, or a dedicated vector DB — the
scope/namespace/TTL design carries over.

### Reliability & fallbacks

| Failure | Behaviour |
|---|---|
| Redis unreachable / lookup raises | Log warning, `cache.bypassed=true`, `bypass_reason="cache_lookup_failed"`, call the LLM normally, return `200`; stored=`false` (store is best effort) |
| Redis lookup works but store fails | Answer still returned with `stored=false`, no exception |
| Embedding provider fails | Bypass cache (`embedding_failed`), call the LLM; request succeeds |
| Cache disabled (`CACHE_ENABLED=false`) | Every request bypasses with `cache_disabled` |
| Request sets `"cache": false` | No embedding, no lookup, no store for that request (`disabled_by_request`) |
| PostgreSQL down at startup | Retries briefly, then falls back to an in-memory ring buffer for `/v1/metrics`; `/health` reports `postgres:false`, `analytics_backend:"memory"`; chat and cache keep working |
| PostgreSQL fails while logging | Warning logged, the chat response is unaffected |
| LLM network error / timeout / 408 / 409 / 429 / 5xx | Retried `LLM_MAX_RETRIES` times with exponential backoff (0.5 s, 1 s, … capped at 4 s) |
| LLM still failing / non-retryable 4xx / malformed response | `502` with `{"detail": "LLM provider error: ...", "error_type": "llm_provider_error"}`; recorded as an error in metrics (`requests` +1, `errors` +1) |

---

## Design Notes, Limits & Production Roadmap

- **No auth / rate limiting** (chosen for portfolio scope). Add an API-key dependency and per-key
  limits before exposing it publicly.
- **Similarity is brute force O(entries in namespace)** per lookup with 384–1536-dim embeddings
  stored as JSON. Fine up to the low thousands per namespace; for web-scale use a vector index
  (RediSearch KNN, Redis 8 vector sets, pgvector, Qdrant, …) and store embeddings in binary form.
- **Threshold trade-off**: lower threshold → more hits but higher risk of answering a subtly
  different question with a cached answer (precision/recall in the benchmark makes this visible).
  Keep the default conservative (0.85), scope caches tightly, and raise it for factual/high-stakes
  namespaces.
- **No single-flight**: concurrent identical misses can both call the LLM before the first stores
  its answer. A per-key lock (e.g. Redis `SET NX`) would remove that duplicate spend.
- **Non-deterministic generations**: `temperature > 0` requests are cached in their own scope;
  use `"cache": false` for requests that must never be served from cache.
- **Schema management**: tables are created at startup with SQLAlchemy `create_all` (no Alembic
  migrations) — fine for a demo, add Alembic for evolving production schemas.
- **Metrics reads** load all `request_logs` rows into memory to aggregate (simple, exact, fine for
  demo scale). For large volumes roll up into hourly counters or query SQL aggregates.
- **Privacy**: queries and answers are stored in Redis and PostgreSQL. Use per-tenant namespaces,
  short TTLs, and avoid caching PII/secrets (add redaction or disable caching for those namespaces).
- **Multi-worker**: LRU ordering uses an atomic Redis counter, so eviction order is correct across
  workers/processes; invalidation and eviction are best-effort pipelines, not distributed
  transactions.
- **Observability**: structured request logs; a Prometheus `/metrics` exporter or a small web
  dashboard would be natural next additions.
- **Not included**: streaming responses (caching would need chunk buffering), tool/function calling,
  conversation history (each query is cached independently).

---

## Project Structure

```text
.
├── app/
│   ├── main.py                  # FastAPI app factory, lifespan, LLM error handler
│   ├── config.py                # typed settings (env / .env)
│   ├── schemas.py               # request / response models + validation
│   ├── service.py               # embed → lookup → hit / LLM miss → store → analytics
│   ├── pricing.py               # price table, prefix lookup, cost estimation
│   ├── api/routes.py            # /v1/chat, cache, metrics, health endpoints
│   ├── cache/
│   │   ├── store.py             # RedisSemanticCache (entries, scope, LRU, TTL, invalidation)
│   │   └── similarity.py        # cosine similarity + normalization
│   ├── embeddings/              # base, mock, sentence_transformers, openai, factory
│   ├── llm/                     # base, mock, openai_client (retries), factory
│   └── analytics/               # RequestLog model, records, summarize(), AnalyticsStore
├── sdk/                         # SemanticCacheClient, reporting, `python -m sdk` CLI
├── scripts/
│   ├── benchmark.py             # evaluation / benchmark runner
│   ├── metrics_report.py        # print metrics + cache stats + health
│   └── openrouter_free_models.py # list OpenRouter's currently free chat models
├── data/benchmark_queries.json  # synthetic evaluation dataset
├── tests/                       # pytest suite (unit, API, gated integration)
├── docker-compose.yml           # api + redis + postgres with healthchecks
├── Dockerfile                   # python:3.12-slim API image (optional ML extras)
├── requirements.txt             # runtime dependencies
├── requirements-ml.txt          # optional sentence-transformers
├── requirements-dev.txt         # runtime + test dependencies
├── .env.example                 # documented configuration template
├── Makefile                     # convenience targets
└── pyproject.toml               # pytest / ruff config
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/health` shows `"status": "degraded"`, `redis: false` | Redis container not running yet (`docker compose ps`, `docker compose logs redis`). Chats still work via LLM fallback. |
| `/health` shows `postgres: false` and `analytics_backend: "memory"` | PostgreSQL was unreachable at startup (`analytics_init_error` has the reason). Metrics work in-memory per process; restart the API after fixing Postgres (`docker compose restart api`). |
| `LLM_PROVIDER=openai requires OPENAI_API_KEY` at startup | Set `OPENAI_API_KEY` in `.env` (or switch back to `LLM_PROVIDER=mock`). |
| `LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY` at startup | Create a free key at <https://openrouter.ai/keys>, put it in `.env` as `OPENROUTER_API_KEY=sk-or-v1-...`, then `docker compose up -d`. |
| OpenRouter returns `429` / API returns `502` with a rate-limit message | Free-model quota reached (50 requests/day, or 1,000/day with ≥10 credits) or a transient per-minute limit. Wait for the reset, purchase credits, pin another free model, or use `LLM_PROVIDER=mock`. Cache hits don't consume quota. |
| OpenRouter returns `404` / `No endpoints found for <model>` | The pinned free model is temporarily/currently unavailable. Run `python scripts/openrouter_free_models.py`, pick another id, or leave `LLM_MODEL=` empty to use `openrouter/free`. |
| Chat through OpenRouter shows `estimated_cost_usd: 0` / `estimated_savings_usd: 0` | Expected for `:free` models and `openrouter/free` (price is $0). Token savings are still reported; set `PRICING_JSON` to impute a paid-equivalent price if you want a dollar figure. |
| OpenRouter `401` / `User not found` | `OPENROUTER_API_KEY` is missing, mistyped, or revoked — issue a new key at <https://openrouter.ai/keys> and recreate the container. |
| `EMBEDDING_PROVIDER=sentence_transformers requires the optional ML dependencies` | Local: `pip install -r requirements-ml.txt`. Docker: set `INSTALL_ML=true` and `docker compose up --build -d` (first build is slow; model is downloaded on first use/warmup). |
| Docker build with `INSTALL_ML=true` is huge/slow | Expected: PyTorch CPU wheel + sentence-transformers. Use mock embeddings for the lightweight demo, or run the API locally with ML extras while Redis/Postgres stay in Docker. |
| Port already in use (8000 / 6380 / 5433) | Redis and PostgreSQL are published on host ports **6380** and **5433** by default to avoid clashing with a local 6379/5432. Change `REDIS_HOST_PORT` / `POSTGRES_HOST_PORT` in `.env` (and the matching `REDIS_URL` / `POSTGRES_DSN` for host-local dev) or free port 8000. |
| Changing `.env` has no effect in Docker | Compose reads `.env` at container creation: `docker compose up -d` (recreate). Code or `INSTALL_ML` changes need `--build`. |
| Need to wipe all data (Postgres logs + Redis cache) | `docker compose down -v && docker compose up --build -d`. |
| PowerShell `curl` errors on JSON quotes | Use `curl.exe`, or the CLI/SDK, or `Invoke-RestMethod`. |
| Benchmark reports `DIFF` on some paraphrases with mock embeddings | Mock embeddings are lexical; rephrase with shared content words or switch to `EMBEDDING_PROVIDER=sentence_transformers` for true semantic matching (or pass a lower `--threshold`). |

---

## License

MIT — use it freely in your own portfolio or projects.
