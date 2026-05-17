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
