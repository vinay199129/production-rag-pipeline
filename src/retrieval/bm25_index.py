"""BM25-style lexical retrieval via Postgres tsvector + ts_rank_cd.

The ``chunks.tsv`` column is a STORED tsvector that already combines the
contextual prefix (weight A) and chunk content (weight B). We use
``plainto_tsquery`` because it is robust against punctuation and arbitrary
user input — no manual escaping required.

This is "BM25-style" rather than true BM25: Postgres' ts_rank_cd is a
length-normalised, cover-density rank that behaves similarly. We will
keep the naming for the public API since that is what the architecture
diagrams reference, and we benchmark accordingly.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.retrieval.types import RetrievedChunk

if TYPE_CHECKING:
    import asyncpg

log = logging.getLogger(__name__)


_SQL = """
SELECT
    c.id                                                    AS chunk_id,
    c.document_id                                           AS document_id,
    d.source_id                                             AS source_id,
    d.title                                                 AS title,
    c.content                                               AS content,
    c.contextual_prefix                                     AS contextual_prefix,
    ts_rank_cd(c.tsv, plainto_tsquery('english', $1), 32)   AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.tsv @@ plainto_tsquery('english', $1)
ORDER BY score DESC
LIMIT $2;
"""


async def search_bm25(
    pool: asyncpg.Pool,
    query: str,
    *,
    top_k: int,
) -> list[RetrievedChunk]:
    """Return the top-``top_k`` chunks for ``query`` ranked by ts_rank_cd."""
    query = (query or "").strip()
    if not query:
        return []
    async with pool.acquire() as conn:
        rows = await conn.fetch(_SQL, query, top_k)
    log.debug("bm25: query=%r returned %d hits", query, len(rows))
    return [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            source_id=r["source_id"],
            title=r["title"],
            content=r["content"],
            contextual_prefix=r["contextual_prefix"],
            score=float(r["score"]),
            rank=i,
            source="bm25",
        )
        for i, r in enumerate(rows)
    ]
