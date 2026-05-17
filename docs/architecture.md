# Architecture

A walk-through of the design decisions behind `production-rag-pipeline`,
focused on the choices that are *opinionated* — the places where the
defaults of an RAG tutorial would have produced something measurably
worse.

---

## 1. Wire diagram

```mermaid
flowchart TB
    subgraph Client
        UI[Streamlit chat UI]
    end
    subgraph API[FastAPI app]
        AUTH[X-API-Key auth<br/>+ token-bucket rate limit]
        CACHE[Semantic answer cache<br/>cosine >= 0.95]
        RW[Query rewriter<br/>HyDE + decomposition]
        H[Hybrid retrieve<br/>BM25 + dense -> RRF k=60]
        RR[Cohere Rerank 3.5]
        SY[Streaming synthesis<br/>+ citation post-fx]
    end
    subgraph Storage
        PG[(Postgres + pgvector<br/>+ tsvector)]
        RD[(Redis<br/>answer cache)]
    end
    subgraph Observability
        LF[(Langfuse self-hosted)]
        RAGAS[RAGAS offline scorer]
    end
    UI -- SSE --> AUTH
    AUTH --> CACHE
    CACHE -- hit --> SY
    CACHE -- miss --> RW
    RW --> H
    H --> RR --> SY
    H <--> PG
    CACHE <--> RD
    SY -. trace .-> LF
    LF <-. score .- RAGAS
    SY -- SSE token / citation / done --> UI
```

Solid arrows are the live request path. Dashed arrows are
fire-and-forget telemetry; the live path never blocks on them.

---

## 2. Storage: Postgres-only with pgvector + tsvector

**Decision.** Use a single Postgres instance with the `pgvector` and
`tsvector` extensions instead of pairing Postgres with a dedicated
vector database (Pinecone, Weaviate, Qdrant, etc.).

**Why.**

- **One transactional boundary.** Documents, chunks, embeddings, BM25
  vectors, and ingestion runs all share the same `documents` /
  `chunks` foreign-key graph. Re-ingesting a document is a single
  transaction — old chunks delete, new chunks insert, vectors and
  tsvector rebuild atomically. With a dedicated vector DB this becomes
  a two-phase commit you have to orchestrate yourself or accept as
  eventual consistency.
- **One operational surface.** Backups, replication, monitoring, and
  IAM all use the existing Postgres toolchain. Fly Postgres takes
  daily snapshots automatically. There's no second cluster to size
  separately or expose to a separate set of credentials.
- **pgvector is fast enough for this scale.** With HNSW indexing
  (`m=16, ef_construction=64`) and `vector_cosine_ops`, a 1024-dim
  dense search over ~50 k chunks runs in low single-digit milliseconds.
  Dedicated vector DBs win at 100M+ vectors and on quirky distance
  functions; neither applies here.
- **BM25 lives natively.** Postgres `tsvector` + `ts_rank_cd` gives a
  serviceable BM25-style scorer in a single SQL query that joins
  against the same `chunks` table. We don't need a separate
  Elasticsearch / OpenSearch deployment for the lexical leg.

**Trade-offs.** Postgres connection pools matter — we cap asyncpg at
`max_size=10` per machine and route migrations through a separate
single-connection helper (`connect_one`) so a stuck pool can't block
schema changes. Replication for read-heavy workloads would require
adding a read-replica + a smarter pool router; for this project's
load profile it's overkill.

---

## 3. Ingestion: contextual chunking

**Decision.** For every chunk emitted by the token splitter, prepend a
small header that locates the chunk inside its source document:

```
Document: Attention Is All You Need (arxiv:1706.03762)
Summary: We propose the Transformer, an architecture relying solely on
attention. The model achieves new state-of-the-art on translation...
Section: Introduction

<chunk body>
```

This is the [Anthropic contextual retrieval pattern](https://www.anthropic.com/news/contextual-retrieval)
adapted for documents that are too short to need full per-chunk LLM
contextualisation but still benefit from document + section identity.

**Why.**

- **Recall lift.** Dense embeddings of bare chunks lose the document
  identity. "What does the paper say about X?" retrieves any chunk
  that *talks* about X regardless of which paper it was in. The
  header pins each chunk to its document title + summary, which the
  embedder folds into the vector.
- **BM25 lift.** The header gives BM25 keyword matches against the
  title and the summary even when the chunk body uses different
  vocabulary. This is what closes the BM25-vs-dense recall gap.
- **Free for ingestion.** Summaries are produced once per document
  (not per chunk) — one LLM call per paper, then reused across every
  chunk of that paper. The token splitter does the work.

**Trade-offs.** The header adds ~80 tokens per chunk. At 400-token
chunks that's a 20% cost premium on embeddings and on the synthesis
prompt. We pay it because recall@5 improves measurably on the golden
set; quantifying the lift is on the roadmap.

---

## 4. Retrieval: RRF fusion, then Cohere rerank

**Decision.** Run BM25 and dense retrieval in parallel, fuse with
Reciprocal Rank Fusion at `k=60`, then rerank the top 20 with Cohere
Rerank 3.5 down to `top_k=5`.

**Why RRF over weighted sum.** RRF doesn't require calibrating
BM25's `ts_rank_cd` against pgvector's cosine similarity — the two
scores live in incompatible units. RRF only looks at *rank position*:

```
score(d) = sum over lists of  1 / (k + rank_in_list(d))
```

`k=60` is the [Cormack et al.](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
default. Larger `k` flattens the curve (gives later positions more
weight). At our top-20 cutoff `k=60` produces the right balance —
top-3 in either list dominates, but a top-15 in *both* lists can
overtake a top-1 in only one.

**Why rerank after fusion.** RRF + BM25/dense is a recall device, not
a precision device. It's cheap and broad. A cross-encoder reranker is
the opposite — expensive per pair (sends `[query, chunk]` to a
transformer) but high-precision. The pipeline shape (`retrieve 40 →
fuse → rerank top 20 → keep top 5`) gives us:

- Recall capacity from BM25 + dense over 40 candidates each.
- Precision from the cross-encoder rerank.
- Bounded latency: rerank scales linearly in candidates, and 20 keeps
  it under ~150 ms p95.

**Trade-offs.** The rerank call adds ~80–150 ms and ~$2 per 1k
queries. For demo deployments the `FakeReranker` (identity rerank)
keeps the pipeline shape intact without the network round-trip.

---

## 5. Synthesis: streaming with citation post-processing

**Decision.** Number every retrieved chunk in the prompt, instruct the
LLM to cite with bracket markers (`[1]`, `[2, 3]`), stream tokens
back to the client, and **post-process the citation set** on the
server before the terminal `done` event fires.

**Why post-process server-side.** LLMs hallucinate citations. The
model will happily emit `[7]` when only 5 chunks were in the prompt,
or cite the same chunk twice with different indices. Doing
post-processing client-side leaks the problem to every client
implementation. The synthesis layer:

1. Builds the canonical citation map (`{1: chunk_id, 2: chunk_id, …}`).
2. Streams tokens as the model emits them.
3. Parses `[n]` markers as they appear; emits a `citation` SSE event
   only for valid `n`. Out-of-range markers are stripped from the
   visible text.
4. Emits a terminal `done` event with the final cited set + timings.

The client never sees fabricated cites and the answer text always
matches its citation list.

---

## 6. Semantic answer cache

**Decision.** Cache answers in Redis keyed by query embedding, using
cosine similarity ≥ `0.95` (configurable) as the cache-hit predicate.
Exact-match caches don't help RAG; users phrase the same intent
differently every time.

**Storage layout.** Each cache entry is a single Redis key with:

```
key:   answer:<uuid>
value: {
  "query": "<original query>",
  "embedding": [...1024 floats...],
  "answer": "<cleaned answer text>",
  "citations": [...],
  "stored_at": "..."
}
ttl:   ANSWER_CACHE_TTL_SECONDS (default 24h)
```

**Lookup.** On each `/chat`:

1. Embed the query (same embedder as ingestion).
2. `SCAN MATCH answer:*` (cheap at this cardinality — < 5k entries).
3. Compute cosine similarity against each stored embedding.
4. If best ≥ threshold: replay the cached answer as a synthetic SSE
   stream (`token` events for each ~30-char window, then the
   original `citation` + `done`). The `done.timings_ms` includes
   `cache_similarity` so observers can tell.
5. Otherwise: run the real pipeline and store the result.

**Trade-offs.** Linear-scan with `SCAN` is fine to ~10k entries. Above
that, we'd switch to a vector index in Redis or move the cache to
Postgres. Eviction is TTL-only; LRU could be added if hot-set memory
becomes a constraint.

---

## 7. Observability: self-hosted Langfuse + RAGAS background scorer

**Decision.** Run [Langfuse](https://langfuse.com) in our own
docker-compose / Fly deployment instead of using their hosted SaaS,
and compute RAGAS metrics in an offline background worker rather than
inline in the `/chat` request path.

**Why self-host.** Langfuse self-hosts cleanly with a single Docker
image + a Postgres companion. The portfolio cost premium over SaaS is
negligible, and the operational story (no third party sees query
content) is much stronger. We use `OBSERVABILITY_ENABLED=false` for
hermetic dev.

**Why background-score, not inline.** RAGAS faithfulness needs an LLM
judge call per question. Inline scoring would add 1–3 s to every
`/chat`. Instead:

- `/chat` writes the `(query, retrieved chunks, answer)` triple to
  Langfuse as part of its existing trace.
- The standalone `ragas_scorer` worker (`uv run python -m
  src.observability.ragas_scorer`) walks recent traces every N
  minutes, computes faithfulness, and writes the score back to
  Langfuse via `create_score`.
- `USE_FAKE_RAGAS=true` swaps in a deterministic token-overlap heuristic
  for CI and demos.

This split is what lets us gate CI on faithfulness without paying the
LLM-judge tax on every request.

---

## 8. Eval-regression CI gate

**Decision.** Every PR runs a hermetic eval over a fixed seed corpus +
4 questions, produces a snapshot, and compares it to
`evals/baselines/ci-snapshot.json`. Quality regressions > 5% on any
metric fail the build; latency regressions > 500% on shared runners
fail the build.

**Why hermetic.** GitHub-hosted runners are noisy. To compare across
runs we need *every* non-essential source of variance pinned: fake
embeddings, fake summariser, fake rewriter, fake reranker, fake
synthesizer, fake scorer, fixed seed corpus. With those constraints
the per-question faithfulness + answer-relevancy scores are
byte-identical across runs, so the only signal in the diff is real
behaviour change.

**Why a JSON baseline.** Committed JSON diffs cleanly in PRs — a
reviewer can see exactly which metric moved and by how much.
Regenerating the baseline is a one-liner (`scripts.ci_seed_and_eval`)
on local docker-compose, so refreshes are auditable.

See [`lessons-learned.md`](lessons-learned.md) for the operational
lessons learned while building each of these layers.
