"""Hybrid retrieval orchestrator.

Pipeline:

    1. Rewrite the query.
       - decompose into sub-questions (default: identity / single).
       - HyDE-expand once for the vector path.
    2. For each sub-question:
         a. BM25 search on the raw question.
         b. Vector search on the HyDE expansion (embedding via the configured
            embedder — same one used at ingest time).
    3. Concatenate per-sub-question results and RRF-fuse across all of them.
    4. Rerank the fused top-N (Cohere or fake identity).
    5. Return :class:`RetrievalResult` with per-stage candidates and timings
       so observability / debug surfaces can show what each retriever
       contributed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from src.ingestion.embed import build_embedder
from src.observability import langfuse_client as obs
from src.retrieval.bm25_index import search_bm25
from src.retrieval.hybrid import rrf_fuse
from src.retrieval.query_rewriter import decompose, expand_for_vector
from src.retrieval.reranker import build_reranker
from src.retrieval.types import RetrievalResult, RetrievedChunk
from src.retrieval.vector_index import search_vector
from src.settings import get_settings
from src.storage.db import get_pool

if TYPE_CHECKING:
    from src.ingestion.embed import Embedder
    from src.retrieval.reranker import Reranker

log = logging.getLogger(__name__)


async def hybrid_retrieve(
    query: str,
    *,
    top_k: int | None = None,
    rerank: bool = True,
) -> RetrievalResult:
    """Run the full hybrid retrieval pipeline for ``query``."""
    settings = get_settings()
    rerank_top_n = top_k or settings.rerank_top_n
    bm25_k = settings.retrieval_bm25_top_k
    vector_k = settings.retrieval_vector_top_k
    fused_k = settings.hybrid_top_k

    pool = await get_pool()
    embedder: Embedder = build_embedder()
    reranker: Reranker | None = build_reranker() if rerank else None

    timings: dict[str, float] = {}

    # ── Rewrite ────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    with obs.observe("rewrite", input={"query": query}) as rw_span:
        sub_questions = await decompose(query)
        hyde_query = await expand_for_vector(query)
        rw_span.set_output(
            {"sub_questions": list(sub_questions), "hyde_len": len(hyde_query or "")}
        )
    timings["rewrite_ms"] = (time.perf_counter() - t0) * 1000

    log.debug(
        "retrieve query=%r sub_questions=%d hyde_len=%d",
        query,
        len(sub_questions),
        len(hyde_query),
    )

    # ── BM25 + Vector (in parallel per sub-question) ────────────────────────
    t0 = time.perf_counter()
    bm25_lists: list[list[RetrievedChunk]] = []
    vector_lists: list[list[RetrievedChunk]] = []

    # Embed the HyDE expansion once (it's per-query, not per-sub-question).
    [query_vec] = await embedder.embed_documents([hyde_query or query])

    async def _bm25(q: str) -> list[RetrievedChunk]:
        return await search_bm25(pool, q, top_k=bm25_k)

    async def _vector() -> list[RetrievedChunk]:
        return await search_vector(pool, query_vec, top_k=vector_k)

    with obs.observe(
        "retrieve",
        input={"sub_questions": list(sub_questions), "bm25_k": bm25_k, "vector_k": vector_k},
        as_type="retriever",
    ) as ret_span:
        # BM25 is per sub-question; vector is a single call (HyDE already fuses).
        bm25_tasks = [asyncio.create_task(_bm25(sq)) for sq in sub_questions]
        vector_task = asyncio.create_task(_vector())

        for t in bm25_tasks:
            bm25_lists.append(await t)
        vector_lists.append(await vector_task)
        ret_span.set_output(
            {
                "bm25_hits": sum(len(lst) for lst in bm25_lists),
                "vector_hits": sum(len(lst) for lst in vector_lists),
            }
        )
    timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

    bm25_flat = [c for lst in bm25_lists for c in lst]
    vector_flat = [c for lst in vector_lists for c in lst]

    # ── RRF fuse ──────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    with obs.observe("fuse", input={"k": settings.rrf_k, "top_k": fused_k}) as fuse_span:
        fused = rrf_fuse([*bm25_lists, *vector_lists], k=settings.rrf_k, top_k=fused_k)
        fuse_span.set_output({"fused_count": len(fused)})
    timings["fuse_ms"] = (time.perf_counter() - t0) * 1000

    # ── Rerank ────────────────────────────────────────────────────────────
    if reranker is None or not fused:
        final = fused[:rerank_top_n]
    else:
        t0 = time.perf_counter()
        with obs.observe(
            "rerank", input={"candidates": len(fused), "top_n": rerank_top_n}
        ) as rk_span:
            final = await reranker.rerank(query, fused, top_n=rerank_top_n)
            rk_span.set_output({"reranked_count": len(final)})
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

    return RetrievalResult(
        query=query,
        chunks=tuple(final),
        rewritten_query=hyde_query,
        sub_queries=tuple(sub_questions),
        bm25_candidates=tuple(bm25_flat),
        vector_candidates=tuple(vector_flat),
        fused_candidates=tuple(fused),
        timings_ms=timings,
    )
