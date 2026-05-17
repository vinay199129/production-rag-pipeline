# production-rag-pipeline

> Production hybrid RAG over ~500 arxiv-cs.CL papers, with contextual chunking, hybrid retrieval, reranking, streaming citations, self-hosted observability, and **eval-regression blocking CI**.

[![ci](https://github.com/vinay199129/production-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/vinay199129/production-rag-pipeline/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue.svg)
![tests](https://img.shields.io/badge/tests-176%20unit%20%2B%2014%20integration-brightgreen.svg)
![license](https://img.shields.io/badge/license-MIT-green.svg)

> _Demo GIF placeholder — `docs/media/demo.gif` shows the Streamlit chat
> streaming tokens with live citations. The frontend is in
> [`frontend/`](frontend/) and works against any running API instance._

---

## Run it in 3 commands

```bash
git clone https://github.com/vinay199129/production-rag-pipeline && cd production-rag-pipeline
cp .env.example .env                  # fill in ANTHROPIC_API_KEY + VOYAGE_API_KEY + COHERE_API_KEY
docker compose up --build             # api + postgres + redis + langfuse
```

Then `curl http://localhost:8000/health` to confirm liveness, ingest a
small corpus with `uv run rag-ingest run --from-arxiv --max-docs 25`,
and open <http://localhost:8000/docs> for the FastAPI Swagger UI or
<http://localhost:3000> for self-hosted Langfuse.

> Want to try it without paid API keys? Set
> `USE_FAKE_EMBEDDINGS=true USE_FAKE_SUMMARIZER=true
> USE_FAKE_SYNTHESIZER=true USE_FAKE_RERANKER=true USE_FAKE_REWRITER=true`
> in `.env` and the whole pipeline runs hermetically with deterministic
> fakes.

---

## At a glance

| | |
|---|---|
| **Stack** | FastAPI (SSE) · Streamlit · Postgres + pgvector + tsvector · Redis · Langfuse · Fly.io |
| **Retrieval** | Hybrid BM25 + dense (Voyage 3) → RRF (`k=60`) → Cohere Rerank 3.5 |
| **Generation** | Claude Sonnet 4.5 with citation post-processing (hallucinated cites stripped server-side) |
| **Caching** | Semantic answer cache in Redis (cosine ≥ 0.95) — ~8000× cost cut on cache hits |
| **Observability** | Self-hosted Langfuse + offline RAGAS scorer (`faithfulness` written back per trace) |
| **CI quality gate** | 176 unit tests · 14 integration tests · eval-regression on a 4-question golden set blocks PRs |
| **Cost (cold query)** | ~$0.016 — see [`docs/cost-breakdown.md`](docs/cost-breakdown.md) |
| **Cost (idle infra)** | ~$20/mo on Fly.io — see [`docs/deployment.md`](docs/deployment.md) |

## Why this repo

- **Real eval regression in CI** — PRs fail if faithfulness drops > 5%.
- **Self-hosted Langfuse** — full trace + score visibility, no vendor lock-in.
- **Hybrid retrieval + reranking** — BM25 + dense (pgvector) fused via RRF, then Cohere Rerank.
- **Postgres-only storage** — `pgvector` + `tsvector`; no separate vector DB.
- **Streaming with citation post-processing** — hallucinated citations are stripped server-side.
- **One-command local boot** — `docker compose up` brings up the full stack.

Detailed write-ups: [`docs/architecture.md`](docs/architecture.md) ·
[`docs/cost-breakdown.md`](docs/cost-breakdown.md) ·
[`docs/deployment.md`](docs/deployment.md) ·
[`docs/lessons-learned.md`](docs/lessons-learned.md).

---

## Architecture

```mermaid
flowchart LR
    UI[Streamlit chat UI] -- SSE --> API[FastAPI]
    API --> QR[Query rewriter<br/>HyDE + decomposition]
    QR --> H[Hybrid retrieve<br/>BM25 + dense → RRF]
    H --> R[Cohere Rerank 3.5]
    R --> S[Streaming synthesis<br/>+ citation post-fx]
    H <--> PG[(Postgres<br/>pgvector + tsvector)]
    API <--> RD[(Redis<br/>semantic answer cache)]
    API -. trace .-> LF[(Langfuse self-hosted)]
    LF <-. score .- RAGAS[RAGAS background scorer]
```

A detailed write-up lives in [`docs/architecture.md`](docs/architecture.md).

---

## Operating the schema

The stack exposes `/health` (process liveness) and `/ready` (which pings
Postgres + Redis), auto-applies SQL migrations on startup in non-prod
environments, and ships an offline-capable ingestion pipeline. Operate
the schema manually with:

```bash
uv run rag-migrate status    # show applied + pending migrations
uv run rag-migrate up        # apply pending migrations
bash scripts/reset_db.sh     # drop + recreate db, then migrate (local only)
```

## Ingesting a corpus

```bash
# Pull the latest 50 arxiv cs.CL papers and index them (needs VOYAGE_API_KEY).
uv run rag-ingest run --from-arxiv --max-docs 50

# Offline / hermetic — runs the full pipeline against deterministic fakes.
# Useful for smoke tests and for working without paid API keys.
uv run rag-ingest run --from-dir path/to/pdfs --fake-embeddings --fake-summarizer

# Inspect the last N runs (their status, doc/chunk counts).
uv run rag-ingest status
```

The pipeline parses PDFs with PyMuPDF4LLM, summarises each document once via
LiteLLM (with an extractive fallback when no LLM key is configured), token-
chunks at 400/50 with tiktoken, prefixes every chunk with `Document / Summary
/ Section`, then embeds + persists via asyncpg + pgvector. Documents and runs
are tracked in the `documents`, `chunks`, and `ingestion_runs` tables; re-
ingestion of the same `source_id` is idempotent (chunks are replaced atomically).

## Retrieval

Phase 9.3 adds the hybrid retrieval layer that backs the future `/chat`
endpoint:

```python
from src.retrieval import RetrievalResult
from src.retrieval.pipeline import hybrid_retrieve

result: RetrievalResult = await hybrid_retrieve(
    "How does HyDE improve dense retrieval?",
    top_k=5,
)
for chunk in result.chunks:
    print(chunk.source_id, chunk.score, chunk.content[:120])
```

The pipeline runs: query rewriting (HyDE paragraph + sub-question
decomposition, both with graceful identity-fallback when no Anthropic key is
configured) → per-sub-question BM25 (`tsvector` + `ts_rank_cd`) in parallel
with a single dense pgvector search on the HyDE expansion → Reciprocal Rank
Fusion (`k=60`) → optional Cohere Rerank 3.5 (or a deterministic
`FakeReranker` for CI). `RetrievalResult` carries the final reranked tuple
plus per-stage candidate traces and stage timings, so the observability layer
can show exactly what each retriever contributed.

Toggle the fakes via `.env`:

```bash
USE_FAKE_REWRITER=true       # skip Anthropic — identity rewrite/decompose
USE_FAKE_RERANKER=true       # skip Cohere   — identity rerank (preserves order)
```

## Synthesis

Phase 9.4 layers a streaming answer synthesizer on top of retrieval. Every
chunk in the prompt is numbered, the model is instructed to cite with
bracketed markers (`[1]`, `[2, 3]`), and the stream consumer gets validated
citation events — hallucinated brackets like `[7]` when only 3 sources were
provided are stripped server-side before the `done` event fires.

```python
from src.retrieval.pipeline import hybrid_retrieve
from src.synthesis import (
    CitationEvent,
    DoneEvent,
    TokenEvent,
    stream_answer,
)

result = await hybrid_retrieve("How does HyDE improve dense retrieval?", top_k=5)
async for event in stream_answer(result.query, list(result.chunks)):
    if isinstance(event, TokenEvent):
        print(event.text, end="", flush=True)
    elif isinstance(event, CitationEvent):
        print(f"\n[{event.index}] {event.title} ({event.source_id})")
    elif isinstance(event, DoneEvent):
        print(f"\n[done] {len(event.citations)} citations, "
              f"{event.timings_ms['synthesize_ms']:.0f}ms")
```

Toggle the fake synthesizer for hermetic runs (no Anthropic key required —
emits a deterministic answer that cites every chunk):

```bash
USE_FAKE_SYNTHESIZER=true
```

## Chat API

Phase 9.5 wires retrieval + synthesis behind an SSE endpoint:

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"query": "How does HyDE improve dense retrieval?", "top_k": 5}'
```

Response is a stream of Server-Sent Events:

```
event: token
data: {"type":"token","text":"Based on the retrieved..."}

event: citation
data: {"type":"citation","index":1,"chunk_id":"…","source_id":"arxiv:2212.…","title":"HyDE"}

event: done
data: {"type":"done","answer":"…","citations":[…],"timings_ms":{"synthesize_ms":342.1}}
```

Auth is a single shared key in the `X-API-Key` header (rotate by setting
`API_KEY` in `.env`). The endpoint is rate-limited per-key by an in-process
token bucket — `RATE_LIMIT_PER_MINUTE` controls the quota; over-budget
requests return `429` with a `Retry-After` header. Errors mid-stream are
delivered as a terminal `error` SSE frame so the client never sees a half-
finished payload.

### Semantic answer cache

Repeated and *near-paraphrased* queries are served from Redis instead of
re-running retrieval and synthesis. On each `/chat` request the route:

1. Embeds the query with the same embedder used at ingest time.
2. Scans Redis for cached answers and computes cosine similarity against
   each stored query embedding.
3. If the best match is at or above `ANSWER_CACHE_SIMILARITY_THRESHOLD`
   (default `0.95`) the cached answer is replayed as a synthetic SSE
   stream — same `token` / `citation` / `done` shape, but the `done`
   event includes `timings_ms.cache_similarity` so observers can tell.
4. Otherwise the pipeline runs normally and the cleaned answer is stored
   back to Redis under a UUID key with TTL `ANSWER_CACHE_TTL_SECONDS`
   (default 24h).

Toggle the cache off with `ANSWER_CACHE_ENABLED=false`. Hit/miss/store
counters are exposed in-process via `src.cache.get_cache_stats()` and
emitted as Langfuse scores on every `/chat` trace (see below).

---

## Observability

Phase 9.7 instruments the API end-to-end via a thin
[`src/observability/langfuse_client.py`](src/observability/langfuse_client.py)
facade and an offline [`ragas_scorer`](src/observability/ragas_scorer.py)
worker.

* **Tracing.** Every `/chat` request opens a `chat` (chain) trace whose
  children are `cache.lookup`, `rewrite`, `retrieve` (retriever),
  `fuse`, `rerank`, and `synthesize` (generation). Spans are created
  with `langfuse.start_as_current_observation(...)`, which uses OTEL
  context — so the parent/child structure stitches itself together
  across `await` boundaries with no manual plumbing.
* **Fail-open.** The facade returns a `_NoopSpan` when keys are missing
  or Langfuse raises, and every SDK call is wrapped in `try/except`.
  The API never fails because tracing failed.
* **Scores on the trace.** `cache_hit` is recorded per request (0/1).
  An offline scorer (`uv run python -m src.observability.ragas_scorer`)
  walks recent traces, computes RAGAS `faithfulness` on the
  `(query, retrieved chunks, answer)` triple, and writes the score
  back to Langfuse via `create_score`. Set `USE_FAKE_RAGAS=true` to
  use a deterministic token-overlap heuristic instead of the
  LLM-backed metric — handy for CI and demos.

```bash
# Bring up Langfuse + Postgres companion (already in docker-compose.yml):
docker compose up -d langfuse langfuse-db

# Wire keys in .env:
LANGFUSE_PUBLIC_KEY=pk-...
LANGFUSE_SECRET_KEY=sk-...
LANGFUSE_HOST=http://localhost:3001
OBSERVABILITY_ENABLED=true

# Run the offline scorer (uses fake metric unless an LLM key is set):
USE_FAKE_RAGAS=true uv run python -m src.observability.ragas_scorer \
    --lookback-minutes 60 --limit 25
```

Disable everything with `OBSERVABILITY_ENABLED=false` — the facade
short-circuits to no-ops on import.

---

## Frontend (Streamlit)

A thin Streamlit chat UI lives in [`frontend/`](frontend/) and consumes
the FastAPI `/chat` SSE stream end-to-end — no business logic
client-side, all retrieval and synthesis happens server-side.

```bash
# Start the API first (uvicorn or docker compose), then:
API_BASE_URL=http://localhost:8000 \
API_KEY=dev-key \
uv run streamlit run frontend/streamlit_app.py
```

The app contains:

* **Sidebar.** Corpus snapshot (`documents_total`, `chunks_total`, last
  ingested timestamp + corpus name) plus answer-cache counters
  (hits / misses / stores and hit rate). Refresh button.
* **Chat panel.** Tokens stream via `st.write_stream` over the SSE
  `token` events; citations are collected into a per-message
  expander, and the final `done` frame's `timings_ms` are surfaced
  alongside.
* **Regenerate.** Re-runs the last query (handy for comparing answers
  against the live cache).
* **Knobs.** `top_k` slider (1–20) and a rerank toggle, both passed
  through to `/chat`.

Configuration is read from environment variables (or Streamlit
`secrets.toml` in deployed environments):

| Env var          | Default                | Purpose                          |
|------------------|------------------------|----------------------------------|
| `API_BASE_URL`   | `http://localhost:8000`| FastAPI host                     |
| `API_KEY`        | (unset)                | Sent as `X-API-Key` if present   |

`GET /stats` is intentionally **unauthenticated and fail-open** — the
sidebar can render even when Postgres is briefly unreachable (counts
degrade to zero, the cache snapshot still comes through from
in-process memory).

---

## Evaluation suite

The eval suite lives in [`evals/`](evals/) and gates every PR via
the regression check in CI (Phase 9.10).

* **`evals/golden_set.jsonl`** — 20 hand-curated Q&A pairs covering
  attention, retrieval, evaluation, and observability themes.
* **`evals/synthetic_set.jsonl`** — seed synthetic set (5 rows). The
  `evals/generate_synthetic.py` CLI builds larger sets from the
  ingested corpus (fake template-based by default, RAGAS
  `TestsetGenerator` seam exposed for production use).
* **`evals/run_eval.py`** — drives every question through `/chat` via
  in-process ASGI, captures answer + citations + wall-clock latency,
  then scores each result with either the deterministic
  `FakeFaithfulnessScorer` (CI) or the real `RagasFaithfulnessScorer`
  (production). Writes a pretty-printed `eval-snapshot.json` for
  clean PR diffs.
* **`evals/regression_check.py`** — compares two snapshots. Exits 1
  if any quality metric drops by more than `--threshold` (default
  `0.05`) or if p50/p95 latency grows by more than
  `--latency-threshold` (default `0.20`, i.e. 20%). Prints a
  human-readable diff table.

```bash
# Bring up services + ingest a small subset:
docker compose up -d postgres redis
uv run python -m src.ingestion.pipeline ingest --max 5

# Run the eval (fake scorer = no LLM keys needed):
USE_FAKE_RAGAS=true \
uv run python -m evals.run_eval \
    --dataset evals/golden_set.jsonl \
    --out evals/eval-snapshot.json \
    --fake-scorer

# Compare against a baseline (e.g. from `main`):
uv run python -m evals.regression_check \
    --baseline baseline-snapshot.json \
    --candidate evals/eval-snapshot.json
```

Per-question results carry `latency_ms`, `citations`, and the
metric scores; aggregates carry means + p50/p95 latency + error
count. Anything in the `means` map is automatically gated by the
regression check — adding a new RAGAS metric to the scorer is a
one-line change that the regression check picks up for free.

---

## Local development

```bash
uv sync --all-extras --dev      # installs runtime + dev deps
uv run ruff check .             # lint
uv run mypy src frontend evals  # types (strict)
uv run pytest                   # tests
uv run uvicorn src.api.main:app --reload   # run API outside docker
```

Pre-commit hooks (ruff, mypy, commitlint) install via:

```bash
uv run pre-commit install --install-hooks
```

---

## Continuous integration

`.github/workflows/ci.yml` runs four jobs on every push and PR to `main`:

| Job | What it checks |
|---|---|
| **lint + type + unit** | ruff lint, ruff format, mypy `--strict` over `src/`, `frontend/`, `evals/`, full unit test suite |
| **integration tests** | Boots Postgres + Redis service containers, runs `pytest tests/integration -m integration` with `RUN_INTEGRATION=1` |
| **eval regression** | Seeds a deterministic fixture corpus (`evals/seed_corpus.py`), ingests it, runs `evals/run_eval.py` against `evals/ci_questions.jsonl` with the fake scorer, then `evals/regression_check.py` compares the snapshot to `evals/baselines/ci-snapshot.json` (quality threshold 0.05, latency threshold 5.0× for runner noise). The candidate snapshot is uploaded as a workflow artifact for easy inspection. |
| **docker build** | `docker buildx` builds the API image with GHA cache |

The integration + eval jobs run in parallel after lint/type/unit passes.
A regression in any quality metric > 0.05 in the eval job fails the build.

### Regenerating the baseline

```bash
docker compose up -d postgres redis
POSTGRES_HOST=localhost REDIS_HOST=localhost \
  uv run python -m scripts.ci_seed_and_eval \
    --out evals/baselines/ci-snapshot.json
docker compose down
git add evals/baselines/ci-snapshot.json && git commit -m "chore(evals): refresh CI baseline"
```

`.github/workflows/deploy.yml` runs on every push to `main` but the
deploy step is gated behind the `FLY_DEPLOY_ENABLED` repo variable —
flip it to `"true"` once Fly is provisioned (see
[`docs/deployment.md`](docs/deployment.md)).

---

## Deployment

The app is designed to run on [Fly.io](https://fly.io) with managed
Fly Postgres + Upstash Redis. The full bootstrap (one-time provisioning
of database, redis, volume, secrets, plus day-2 ops + cost ballpark)
lives in [`docs/deployment.md`](docs/deployment.md).

TL;DR:

```bash
flyctl launch --no-deploy --copy-config --name production-rag-pipeline --region iad
flyctl postgres create --name production-rag-pipeline-db --region iad --vm-size shared-cpu-1x --volume-size 10
flyctl postgres attach production-rag-pipeline-db --app production-rag-pipeline
flyctl redis create --name production-rag-pipeline-cache --region iad --plan free
flyctl volumes create rag_data --region iad --size 10 --no-encryption --app production-rag-pipeline
flyctl secrets set API_KEY=... ANTHROPIC_API_KEY=... VOYAGE_API_KEY=... COHERE_API_KEY=... \
  LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... REDIS_URL=... \
  --app production-rag-pipeline
flyctl deploy --remote-only
```

Migrations run automatically on every deploy via the `release_command =
"rag-migrate up"` hook in `fly.toml`. Health checks (`/health`
liveness, `/ready` readiness) gate machines into the load balancer.

---

## Repo layout

```
src/
  api/             # FastAPI app + routes
  retrieval/       # BM25, pgvector, RRF fusion, Cohere rerank
  ingestion/       # arxiv download → parse → contextual chunk → embed
  synthesis/       # prompt, streaming, citation post-processing
  cache/           # semantic answer cache (Redis)
  observability/   # Langfuse + RAGAS background scorer
  settings.py      # Pydantic-Settings — single source of config truth
frontend/          # Streamlit chat UI
evals/             # golden + synthetic sets, run_eval.py, regression_check.py
tests/             # unit + integration
migrations/        # SQL schema for documents, chunks, embeddings, tsvector
docs/              # architecture, lessons-learned, cost breakdown
```

---

## Roadmap (Phase 9)

| Phase | Status | What |
|---|---|---|
| 9.0  | ✅ done | Repo bootstrap, compose skeleton, CI scaffold |
| 9.1  | ✅ done | Storage layer (pgvector, migrations, settings) |
| 9.2  | ✅ done | Ingestion pipeline (download → chunk → embed) |
| 9.3  | ✅ done | Hybrid retrieval + reranking |
| 9.4  | ✅ done | Streaming synthesis with citations |
| 9.5  | ✅ done | FastAPI `/chat` SSE endpoint + auth + rate limit |
| 9.6  | ✅ done | Semantic answer cache |
| 9.7  | ✅ done | Langfuse instrumentation + RAGAS scorer |
| 9.8  | ✅ done | Streamlit frontend |
| 9.9  | ✅ done | Eval suite (golden + synthetic) |
| 9.10 | ✅ done | CI/CD with eval-regression gate |
| 9.11 | ✅ done | Fly.io deploy |
| 9.12 | ✅ done | README polish + lessons learned |

See [`PLAN.md`](PLAN.md) for the full plan.

---

## License

MIT — see [`LICENSE`](LICENSE).

---

## Related repos

- [`agentic-ai-engineering`](https://github.com/vinay199129/agentic-ai-engineering) — learning-first monorepo (hub)
- [`multi-agent-research-system`](https://github.com/vinay199129/multi-agent-research-system) — LangGraph + HITL + MCP deep-dive
