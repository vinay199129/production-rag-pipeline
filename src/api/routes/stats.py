"""GET /stats — corpus + cache statistics for the sidebar and dashboards.

Returns a compact snapshot of the deployed RAG system:

* ``documents_total`` / ``chunks_total`` — corpus size (Postgres)
* ``last_ingested_at`` — most recent ingestion timestamp
* ``last_corpus`` — corpus_name of the most recent successful run
* ``cache`` — in-process hits/misses/stores counters from
  :mod:`src.cache.semantic_answer`

The endpoint is **public** (no rate limit, no API key) so the frontend
can render a sidebar without holding credentials. The data is
non-sensitive (counts only — no document contents).
"""

from __future__ import annotations

import logging
from datetime import datetime  # noqa: TC003 — runtime for pydantic schema

from fastapi import APIRouter, status
from pydantic import BaseModel

from src.cache.semantic_answer import get_cache_stats
from src.storage import db

log = logging.getLogger(__name__)
router = APIRouter(tags=["stats"])


class CacheCounters(BaseModel):
    """Snapshot of in-process semantic-answer-cache counters."""

    hits: int
    misses: int
    stores: int


class StatsResponse(BaseModel):
    """Corpus + cache snapshot returned by ``GET /stats``."""

    documents_total: int
    chunks_total: int
    last_ingested_at: datetime | None = None
    last_corpus: str | None = None
    cache: CacheCounters


@router.get(
    "/stats",
    status_code=status.HTTP_200_OK,
    response_model=StatsResponse,
    summary="Corpus + cache statistics snapshot",
)
async def stats() -> StatsResponse:
    """Return corpus + cache counters.

    Failures on the database side degrade to zero counts so the endpoint
    keeps serving the cache snapshot — it is a status panel, not a hard
    dependency.
    """
    documents_total = 0
    chunks_total = 0
    last_ingested_at: datetime | None = None
    last_corpus: str | None = None
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    (SELECT count(*) FROM documents) AS documents_total,
                    (SELECT count(*) FROM chunks)    AS chunks_total
                """
            )
            if row is not None:
                documents_total = int(row["documents_total"])
                chunks_total = int(row["chunks_total"])
            run = await conn.fetchrow(
                """
                SELECT corpus_name, finished_at
                FROM ingestion_runs
                WHERE status = 'succeeded'
                ORDER BY finished_at DESC NULLS LAST
                LIMIT 1
                """
            )
            if run is not None:
                last_corpus = run["corpus_name"]
                last_ingested_at = run["finished_at"]
    except Exception:
        log.exception("/stats: database snapshot failed; returning zeros")

    cache = get_cache_stats()
    return StatsResponse(
        documents_total=documents_total,
        chunks_total=chunks_total,
        last_ingested_at=last_ingested_at,
        last_corpus=last_corpus,
        cache=CacheCounters(hits=cache.hits, misses=cache.misses, stores=cache.stores),
    )
