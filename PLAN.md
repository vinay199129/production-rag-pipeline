# PLAN — `production-rag-pipeline` (Deep-Dive Repo #1)

> Production-grade hybrid RAG over a real corpus with continuous evaluation. The flagship "I can ship this for money" proof point.

---

## Portfolio Context (all 3 repos)

| # | Repo | Role | Folder |
|---|---|---|---|
| 1 | `agentic-ai-engineering` | Hub: learning-first monorepo | `C:\Project Files\agentic-ai-engineering\` |
| 2 | **`production-rag-pipeline`** *(this one)* | Deep-dive: production hybrid RAG | `C:\Project Files\production-rag-pipeline\` |
| 3 | `multi-agent-research-system` | Deep-dive: LangGraph + HITL + MCP | `C:\Project Files\multi-agent-research-system\` |

---

## One-Liner

Production hybrid RAG over an arxiv-cs.CL corpus (~500 ML papers, last 2 years) with **contextual chunking, hybrid retrieval, reranking, streaming citations, self-hosted observability, and eval regression blocking deploys**. One-command local boot via `docker compose up`; live demo on Fly.io.

---

## Why This Repo (Recruiter Pitch)

- **Real eval regression in CI** — not just a notebook; a PR fails if faithfulness drops > 5%
- **Self-hosted Langfuse** — proves observability competency without vendor lock-in
- **Hybrid retrieval + reranking** — every modern RAG technique stacked correctly
- **Postgres single-store** — pgvector + tsvector; no separate vector DB needed
- **Streaming with citation post-processing** — UX detail that signals production thinking
- **One-command local boot** — recruiter clones, runs, sees it work in 5 min

---

## Architecture

```
                          ┌─────────────────────┐
                          │  Streamlit Frontend │  (chat + citation highlighting)
                          └──────────┬──────────┘
                                     │  SSE
                                     ▼
                          ┌─────────────────────┐
                          │   FastAPI Backend   │
                          │  (auth, rate limit) │
                          └──────────┬──────────┘
                                     │
                ┌────────────────────┼────────────────────┐
                ▼                    ▼                    ▼
     ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
     │  Query Rewriter  │  │  Hybrid Retrieve │  │   Reranker       │
     │  (HyDE + decomp) │  │  (BM25 + dense)  │  │ (Cohere Rerank)  │
     └──────────────────┘  └────────┬─────────┘  └────────┬─────────┘
                                    │  RRF fusion          │
                                    ▼                      ▼
                          ┌─────────────────────────────────────┐
                          │  Postgres (pgvector + tsvector)     │
                          │  Redis (semantic answer cache)      │
                          └─────────────────────────────────────┘
                                     │
                                     ▼
                          ┌─────────────────────┐
                          │ Streaming Synthesis │  (Anthropic / OpenAI)
                          │  + citation post-fx │
                          └──────────┬──────────┘
                                     │ trace
                                     ▼
                          ┌─────────────────────┐
                          │  Langfuse (self-hosted)              │
                          │  + RAGAS background scorer           │
                          └─────────────────────┘

Ingestion (offline, Prefect-lite):
   PDFs → parse → contextual chunking → embeddings (Voyage 3) → pgvector + BM25 index
```

A mermaid version will live in `README.md`.

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Backend | FastAPI + Uvicorn | Async, streaming, type hints, industry default |
| Frontend | Streamlit (chat UI) | Fast to ship; recruiter-friendly |
| Storage | Postgres 16 + pgvector + tsvector | Single store; no vendor lock-in |
| Cache | Redis | Semantic answer cache + query-embedding cache |
| Embeddings | Voyage 3 (default), OpenAI text-embedding-3-large (fallback) | Voyage 3 is SOTA on retrieval benchmarks |
| Reranker | Cohere Rerank 3.5 | Best-in-class accuracy/latency |
| Generation | Claude Sonnet 4.5 (default), GPT-5 (fallback) via `litellm` | Provider flexibility |
| Observability | Self-hosted Langfuse | OSS, full traces + scores |
| Evals | RAGAS (faithfulness, context precision/recall, answer relevancy) | Standard agentic-RAG metrics |
| Ingestion | Custom async pipeline using `asyncio.TaskGroup` | Prefect/Dagster too heavy for this scope |
| Frontend deploy | Bundled with backend container | Single deploy target |
| Cloud | Fly.io (primary) + Render (fallback) | Free tier, fast deploy, persistent volumes |
| Local dev | Docker Compose | One-command boot |
| CI/CD | GitHub Actions | Build → eval → deploy on green |
| Package mgmt | `uv` | Fast, modern |
| Lint/types | `ruff` + `mypy --strict` | Strict baseline |

---

## Repo Layout

```
production-rag-pipeline/
├── README.md                       # Hero, architecture diagram, demo link, lessons learned
├── pyproject.toml                  # uv-managed
├── docker-compose.yml              # api + postgres + redis + langfuse
├── fly.toml                        # Production deploy config
├── .env.example
├── .github/workflows/
│   ├── ci.yml                      # lint + type + test + eval-regression
│   └── deploy.yml                  # deploy to Fly.io on green main
├── src/
│   ├── api/                        # FastAPI app
│   │   ├── main.py
│   │   ├── routes/
│   │   │   ├── chat.py             # POST /chat (SSE streaming)
│   │   │   └── health.py
│   │   ├── auth.py                 # API key middleware
│   │   └── rate_limit.py
│   ├── retrieval/
│   │   ├── query_rewriter.py       # HyDE + decomposition
│   │   ├── bm25_index.py           # tsvector-based
│   │   ├── vector_index.py         # pgvector-based
│   │   ├── hybrid.py               # RRF fusion
│   │   └── reranker.py             # Cohere Rerank wrapper
│   ├── ingestion/
│   │   ├── download_corpus.py      # arxiv-cs.CL fetcher
│   │   ├── parse.py                # PDF → text
│   │   ├── contextual_chunk.py     # Anthropic-style contextual chunking
│   │   ├── embed.py                # Voyage 3 batched
│   │   └── pipeline.py             # async orchestration
│   ├── synthesis/
│   │   ├── prompt.py
│   │   ├── stream.py               # SSE with partial JSON
│   │   └── citations.py            # Citation extraction + post-processing
│   ├── cache/
│   │   └── semantic_answer.py      # Redis-backed
│   ├── observability/
│   │   ├── langfuse_client.py
│   │   └── ragas_scorer.py         # Background worker
│   └── settings.py                 # Pydantic Settings
├── frontend/
│   └── streamlit_app.py            # Chat UI with citations
├── evals/
│   ├── golden_set.jsonl            # ~50 hand-curated Q&A pairs
│   ├── synthetic_set.jsonl         # RAGAS-generated
│   ├── run_eval.py                 # Produces eval-snapshot.json
│   └── regression_check.py         # Compares vs. main branch snapshot
├── tests/
│   ├── unit/                       # Per-module
│   └── integration/                # Docker-compose-backed
├── scripts/
│   ├── seed_corpus.sh
│   └── reset_db.sh
└── docs/
    ├── architecture.md
    ├── lessons-learned.md
    └── cost-breakdown.md
```

---

## Phase 9 — Detailed Execution Plan (this repo's slice of the master plan)

### 9.0 — Repo Bootstrap
- Init git repo, MIT LICENSE, `.gitignore`, conventional-commits config
- `uv init`, `pyproject.toml` with ruff/mypy/pytest
- `docker-compose.yml` stub with placeholder services
- `.env.example` with all required keys
- `README.md` skeleton

### 9.1 — Storage Layer
- Postgres + pgvector container in compose
- Migration scripts (raw SQL or alembic-lite): `documents`, `chunks`, `chunk_embeddings`, `chunk_tsvector`
- Redis container in compose
- `src/settings.py` Pydantic config

### 9.2 — Ingestion Pipeline (offline)
- `download_corpus.py` → arxiv-cs.CL ~500 papers PDF download
- `parse.py` → PDF → markdown via `pymupdf4llm` or `unstructured`
- `contextual_chunk.py` → Anthropic contextual retrieval pattern (each chunk gets ~100-token context from doc summary)
- `embed.py` → Voyage 3 batched embedding
- `pipeline.py` → async orchestration with progress reporting
- CLI: `python -m src.ingestion.pipeline --corpus arxiv-cs.CL`

### 9.3 — Retrieval Layer
- `bm25_index.py` → Postgres `tsvector` + `ts_rank_cd`
- `vector_index.py` → pgvector HNSW index + cosine distance
- `query_rewriter.py` → HyDE for vector path + decomposition into sub-questions
- `hybrid.py` → RRF fusion (k=60) of BM25 + vector results
- `reranker.py` → Cohere Rerank 3.5 wrapper with retry/backoff
- Unit tests for each

### 9.4 — Synthesis Layer
- `prompt.py` → answer prompt with citation markers (`[1]`, `[2]`)
- `stream.py` → async generator yielding SSE events
- `citations.py` → post-process to validate cited chunks actually appear in context; strip hallucinated citations
- Integration test: end-to-end query → streamed answer with citations

### 9.5 — FastAPI Backend
- `routes/chat.py` → POST `/chat` SSE endpoint
- `routes/health.py` → liveness + readiness
- `auth.py` → simple API key middleware
- `rate_limit.py` → in-memory token bucket per API key
- Integration test with `httpx.AsyncClient`

### 9.6 — Cache Layer
- `semantic_answer.py` → embed query, check Redis for cached answers with cosine similarity > 0.95
- Cache hit metrics exported to Langfuse

### 9.7 — Observability
- Self-hosted Langfuse via docker-compose
- `langfuse_client.py` → instrument all major spans (rewrite, retrieve, rerank, synthesize)
- `ragas_scorer.py` → background worker pulls recent traces, scores faithfulness, pushes scores back to Langfuse

### 9.8 — Frontend
- `streamlit_app.py` → chat UI with sidebar (corpus stats), citation highlighting in expander, "regenerate" button
- Streams from FastAPI SSE endpoint

### 9.9 — Evaluation Suite
- `evals/golden_set.jsonl` → 50 hand-curated Q&A pairs
- `evals/synthetic_set.jsonl` → RAGAS Testset Generator output (250 pairs)
- `run_eval.py` → run all queries through `/chat`, score with RAGAS, emit `eval-snapshot.json`
- `regression_check.py` → fetch baseline snapshot from `main`, compare, exit non-zero on > 5% regression

### 9.10 — CI/CD
- `.github/workflows/ci.yml` → lint + type + test + ingest tiny subset + eval-regression
- `.github/workflows/deploy.yml` → on green push to main → `flyctl deploy`
- Pre-commit hooks: ruff format, ruff check

### 9.11 — Deployment
- `fly.toml` with persistent volume for Postgres
- One-time `flyctl launch` + `flyctl postgres create` + secrets setup
- Smoke test post-deploy

### 9.12 — README & Polish
- Hero with screenshot/GIF of chat in action
- Architecture diagram (mermaid)
- "Run locally in 3 commands" section
- "Cost per query" breakdown table
- "Lessons learned" doc (intentionally opinionated)
- Link back to `agentic-ai-engineering` hub repo

---

## Verification

**Automated (CI):**
- `ruff check` + `mypy --strict` pass
- `pytest` unit + integration pass
- Ingest a 10-doc subset in CI; run eval on small golden set; regression check passes
- Docker compose builds without error

**Manual / acceptance:**
- `docker compose up` → working chat UI at `http://localhost:8501` within 60s after corpus seeded
- p50 latency < 3s on a warm cache; p95 < 6s
- Cited chunks are real (no hallucinated citations) — verified by `citations.py` post-processor
- Live demo on Fly.io reachable from hub README
- README scannable in < 60s

---

## Scope

**Included:** ingestion pipeline, hybrid retrieval, reranking, streaming synthesis with citations, semantic cache, self-hosted Langfuse, RAGAS regression suite blocking PR, Streamlit frontend, Docker compose for local, Fly.io deploy, GH Actions CI/CD.

**Excluded:** multi-tenant auth (single API key only), user accounts / chat history persistence, fine-tuning, A/B testing infrastructure, multilingual support, voice/multimodal input (corpus is text-only by design), Kubernetes/Helm (Fly.io is sufficient).

---

## Open Considerations

1. **Corpus.** Default arxiv-cs.CL. Alternative: a popular OSS project's docs (e.g., LangGraph's own docs — meta).
2. **Reranker.** Cohere Rerank 3.5 vs. self-hosted BGE reranker. Recommend Cohere for accuracy + demo speed.
3. **Frontend framework.** Streamlit (recommended) vs. Next.js (more polish, more time).
4. **Optional: Multi-tenancy.** Could add API-key-per-tenant + per-tenant corpus as a stretch goal.

---

## What "Pick This One" Means

When you say "let's do `production-rag-pipeline`", I will start at **9.0 (Repo Bootstrap)** and produce all scaffolding files + the minimal `docker compose up` skeleton, then stop and confirm before moving to 9.1.
