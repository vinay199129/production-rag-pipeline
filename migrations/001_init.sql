-- ─────────────────────────────────────────────────────────────────────────────
-- 001_init.sql — initial schema for production-rag-pipeline
--
-- Design notes:
--   * Single `chunks` table holds both the dense embedding and the tsvector.
--     The plan listed `chunk_embeddings` and `chunk_tsvector` as logical
--     entities; in practice keeping them on `chunks` eliminates joins on the
--     retrieval hot path and lets Postgres parallelize both index scans against
--     the same heap.
--   * Embedding dimension is fixed at 1024 (Voyage 3). Switching embedding
--     model requires a new migration (ALTER COLUMN with a new vector type)
--     and a full re-embed of the corpus, which is the correct contract.
--   * `tsv` is a GENERATED ALWAYS STORED column combining the contextual
--     prefix (weighted A) and the chunk body (weighted B). Stored = no work
--     at query time and survives index-only scans.
--   * HNSW (vector_cosine_ops) is preferred over IVFFlat at this corpus
--     size: better recall at low ef_search, no rebuild on insert.
-- ─────────────────────────────────────────────────────────────────────────────

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ─── documents ──────────────────────────────────────────────────────────────
CREATE TABLE documents (
    id              UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id       TEXT         NOT NULL UNIQUE,
    title           TEXT         NOT NULL,
    authors         TEXT[]       NOT NULL DEFAULT ARRAY[]::TEXT[],
    abstract        TEXT,
    url             TEXT,
    published_at    TIMESTAMPTZ,
    fetched_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    summary         TEXT,
    token_count     INTEGER,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX documents_published_at_idx ON documents (published_at DESC NULLS LAST);
CREATE INDEX documents_metadata_gin_idx ON documents USING gin (metadata jsonb_path_ops);

-- ─── chunks (with embedding + tsvector colocated) ───────────────────────────
CREATE TABLE chunks (
    id                  UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID         NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index         INTEGER      NOT NULL,
    content             TEXT         NOT NULL,
    contextual_prefix   TEXT         NOT NULL DEFAULT '',
    token_count         INTEGER      NOT NULL,
    embedding           vector(1024),
    tsv                 tsvector     GENERATED ALWAYS AS (
                            setweight(to_tsvector('english', coalesce(contextual_prefix, '')), 'A') ||
                            setweight(to_tsvector('english', content), 'B')
                        ) STORED,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX chunks_document_id_idx ON chunks (document_id);
CREATE INDEX chunks_tsv_gin_idx     ON chunks USING gin (tsv);
-- HNSW parameters chosen for ~500-doc / ~50k-chunk corpus; tune at scale.
CREATE INDEX chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ─── ingestion_runs (operational visibility) ────────────────────────────────
CREATE TABLE ingestion_runs (
    id              UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    corpus_name     TEXT         NOT NULL,
    started_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    status          TEXT         NOT NULL DEFAULT 'running'
                        CHECK (status IN ('running', 'succeeded', 'failed', 'cancelled')),
    docs_total      INTEGER,
    docs_done       INTEGER      NOT NULL DEFAULT 0,
    chunks_written  INTEGER      NOT NULL DEFAULT 0,
    error           TEXT
);

CREATE INDEX ingestion_runs_started_at_idx ON ingestion_runs (started_at DESC);
