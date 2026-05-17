# Migrations

Phase 9.1 will populate this directory with raw SQL migrations creating:

- `documents` — one row per source PDF
- `chunks` — contextually-augmented chunks linked to documents
- `chunk_embeddings` — pgvector column with HNSW index
- `chunk_tsvector` — full-text search index for BM25

A migration runner script will also live here (or in `scripts/`).
