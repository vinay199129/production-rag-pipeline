"""Persistence for ingestion.

* ``upsert_document`` — idempotent insert on ``source_id``; returns doc UUID.
* ``replace_chunks`` — replace-all semantics per doc (delete then bulk insert).
  Idempotent re-ingest is the design goal.
* ``ingestion_runs`` lifecycle helpers — ``start_run`` / ``update_progress``
  / ``finish_run``.

All functions take an explicit ``asyncpg.Pool`` so they can be reused with a
test pool. The pgvector codec is registered at pool-init time, so
``list[float]`` flows transparently into the ``vector(1024)`` column.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    import asyncpg

    from src.ingestion.models import EmbeddedChunk, PaperMeta

log = logging.getLogger(__name__)


_UPSERT_DOCUMENT_SQL = """
INSERT INTO documents (source_id, title, authors, abstract, url, published_at,
                       summary, token_count, metadata)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb)
ON CONFLICT (source_id) DO UPDATE
SET title        = EXCLUDED.title,
    authors      = EXCLUDED.authors,
    abstract     = EXCLUDED.abstract,
    url          = EXCLUDED.url,
    published_at = EXCLUDED.published_at,
    summary      = EXCLUDED.summary,
    token_count  = EXCLUDED.token_count,
    metadata     = EXCLUDED.metadata,
    fetched_at   = now()
RETURNING id;
"""


_INSERT_CHUNK_SQL = """
INSERT INTO chunks (document_id, chunk_index, content, contextual_prefix,
                    token_count, embedding)
VALUES ($1, $2, $3, $4, $5, $6);
"""


async def upsert_document(
    pool: asyncpg.Pool,
    meta: PaperMeta,
    *,
    summary: str | None,
    token_count: int | None,
) -> UUID:
    """Insert or update the document row and return its UUID."""
    metadata_json = json.dumps(meta.extra or {})
    async with pool.acquire() as conn:
        doc_id: UUID = await conn.fetchval(
            _UPSERT_DOCUMENT_SQL,
            meta.source_id,
            meta.title,
            list(meta.authors),
            meta.abstract,
            meta.url,
            meta.published_at,
            summary,
            token_count,
            metadata_json,
        )
    return doc_id


async def replace_chunks(
    pool: asyncpg.Pool,
    document_id: UUID,
    chunks: Sequence[EmbeddedChunk],
) -> int:
    """Replace all chunks for a document. Returns the number written."""
    if not chunks:
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM chunks WHERE document_id = $1", document_id)
        return 0

    records = [
        (
            document_id,
            ec.chunk.chunk_index,
            ec.chunk.content,
            ec.chunk.contextual_prefix,
            ec.chunk.token_count,
            ec.embedding,
        )
        for ec in chunks
    ]
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("DELETE FROM chunks WHERE document_id = $1", document_id)
        await conn.executemany(_INSERT_CHUNK_SQL, records)
    return len(chunks)


# ---------------------------------------------------------------------------
# ingestion_runs lifecycle
# ---------------------------------------------------------------------------


async def start_ingestion_run(
    pool: asyncpg.Pool, *, corpus_name: str, docs_total: int | None
) -> UUID:
    async with pool.acquire() as conn:
        run_id: UUID = await conn.fetchval(
            "INSERT INTO ingestion_runs (corpus_name, docs_total) VALUES ($1, $2) RETURNING id;",
            corpus_name,
            docs_total,
        )
    return run_id


async def update_run_progress(
    pool: asyncpg.Pool,
    run_id: UUID,
    *,
    docs_done: int,
    chunks_written: int,
) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE ingestion_runs SET docs_done = $2, chunks_written = $3 WHERE id = $1;",
            run_id,
            docs_done,
            chunks_written,
        )


async def finish_ingestion_run(
    pool: asyncpg.Pool,
    run_id: UUID,
    *,
    status: str,
    docs_done: int,
    chunks_written: int,
    error: str | None = None,
) -> None:
    if status not in {"succeeded", "failed", "cancelled"}:
        msg = f"invalid terminal status {status!r}"
        raise ValueError(msg)
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE ingestion_runs SET finished_at = now(), status = $2, "
            "docs_done = $3, chunks_written = $4, error = $5 WHERE id = $1;",
            run_id,
            status,
            docs_done,
            chunks_written,
            error,
        )


async def list_recent_runs(pool: asyncpg.Pool, *, limit: int = 10) -> list[dict[str, object]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, corpus_name, started_at, finished_at, status, "
            "       docs_total, docs_done, chunks_written, error "
            "FROM ingestion_runs ORDER BY started_at DESC LIMIT $1;",
            limit,
        )
    return [dict(r) for r in rows]
