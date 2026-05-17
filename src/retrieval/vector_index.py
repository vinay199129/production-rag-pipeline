"""Dense vector retrieval via pgvector + HNSW cosine distance.

The query embedding flows in as a ``list[float]`` (pgvector codec is
registered on the pool). ``embedding <=> $1`` is cosine *distance*, so
the cosine *similarity* score is ``1 - distance``. We return the top-k
nearest neighbours sorted by similarity descending.

Recall trade-offs (HNSW ``ef_search``) are tunable per session if needed
later; the default Postgres ``hnsw.ef_search`` of 40 is sensible for a
~25k-chunk corpus.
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
    c.id                       AS chunk_id,
    c.document_id              AS document_id,
    d.source_id                AS source_id,
    d.title                    AS title,
    c.content                  AS content,
    c.contextual_prefix        AS contextual_prefix,
    1 - (c.embedding <=> $1)   AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.embedding IS NOT NULL
ORDER BY c.embedding <=> $1
LIMIT $2;
"""


async def search_vector(
    pool: asyncpg.Pool,
    embedding: list[float],
    *,
    top_k: int,
) -> list[RetrievedChunk]:
    """Return the top-``top_k`` nearest-neighbour chunks for ``embedding``."""
    if not embedding:
        return []
    async with pool.acquire() as conn:
        rows = await conn.fetch(_SQL, embedding, top_k)
    log.debug("vector: dim=%d returned %d hits", len(embedding), len(rows))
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
            source="vector",
        )
        for i, r in enumerate(rows)
    ]
