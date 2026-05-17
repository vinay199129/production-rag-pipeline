# Lessons learned

> Filled in as each phase completes. Empty during Phase 9.0.

## Phase 9.1 — Storage layer

- **Migration**: `001_init.sql` enables `vector` + `pg_trgm`, creates `documents`,
  `chunks` (with `embedding vector(1024)` and a STORED weighted `tsv` tsvector),
  and `ingestion_runs`. Indexes: HNSW on the embedding column, GIN on the
  tsvector, b-tree on `documents.published_at`, GIN/jsonb_path on metadata.
- **Single-table embeddings**: kept the embedding and tsvector colocated on
  `chunks` to avoid joins on the retrieval hot path. The plan listed them as
  logical entities, not separate tables.
- **Migration runner**: `src/storage/migrations.py` uses a one-off direct
  asyncpg connection (not the pooled one) to avoid a chicken-and-egg with
  pgvector codec registration. Pool's `init` hook tolerates a missing `vector`
  type so the pool can be created safely even before migrations run.

## Phase 9.2 — Ingestion pipeline

- **Contextual chunking, the cheap version**: Anthropic's contextual retrieval
  pattern asks an LLM to rewrite each chunk *with* its document context, which
  is excellent and very expensive (~1 cache-read per chunk per ingest). The
  pipeline ships a structured `Document / Summary / Section` prefix instead —
  one LLM call per document for the summary, then deterministic prefixes per
  chunk. The same prefix flows into the `tsv` GENERATED column (weight A) so
  BM25 benefits too. A per-chunk LLM strategy can be added behind a flag later.
- **Strict fakes for hermetic tests**: `FakeEmbedder` (sha256-seeded, unit-norm
  numpy) and `USE_FAKE_SUMMARIZER` let the full ingest → chunk → embed →
  persist → search round-trip run with zero external API calls. The integration
  test generates synthetic PDFs with PyMuPDF at `tmp_path` so no binary
  fixtures live in the repo.
- **Per-document parallelism, intra-document batching**: `asyncio.TaskGroup`
  with a `Semaphore(INGESTION_CONCURRENCY=8)` keeps the failure blast radius
  at one document while the embedder still batches its calls (Voyage 3 prefers
  batches up to 128). Re-ingest is idempotent: `documents` is upserted by
  `source_id`, `chunks` are wiped + bulk-reinserted inside one transaction.
- **`ASYNC240` lesson**: ruff's async lints (correctly) flag `Path.mkdir()`
  inside an `async def`. Wrapping in `asyncio.to_thread` is the cheap fix and
  keeps the event loop free of even short blocking syscalls.
