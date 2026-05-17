"""POST /chat — streaming Server-Sent Events endpoint.

The full request lifecycle:

    1. ``rate_limit`` dependency authenticates and consumes one token.
    2. Validate the request body.
    3. Open a Langfuse trace for the request (no-op when observability
       is disabled — see :mod:`src.observability.langfuse_client`).
    4. Look up the semantic answer cache (Phase 9.6). On a hit, replay
       the cached answer as a synthetic SSE stream and skip retrieval /
       synthesis entirely.
    5. On a miss, run hybrid retrieval (BM25 + dense + RRF + rerank),
       stream synthesis events (token / citation / done) over SSE, and
       write the cleaned answer back to the cache.

Errors raised mid-stream are mapped to a final ``error`` SSE frame so the
client can render a friendly message without dropping the connection.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from src.api.rate_limit import rate_limit
from src.api.sse import error_event, synth_event_to_sse
from src.cache import semantic_answer as answer_cache
from src.cache.semantic_answer import CachedAnswer, CachedCitation
from src.observability import langfuse_client as obs
from src.retrieval.pipeline import hybrid_retrieve
from src.synthesis.stream import (
    CitationEvent,
    DoneEvent,
    SynthEvent,
    TokenEvent,
    stream_answer,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

_CACHED_TOKEN_CHUNK = 32


class ChatRequest(BaseModel):
    """Request body for /chat."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    rerank: bool = True


def _citations_from_done(event: DoneEvent) -> list[CachedCitation]:
    return [
        CachedCitation(
            index=c.index,
            chunk_id=c.chunk_id,
            source_id=c.source_id,
            title=c.title,
        )
        for c in event.citations
    ]


async def _replay_cached(entry: CachedAnswer) -> AsyncIterator[SynthEvent]:
    """Stream a cached answer as if it were freshly synthesised."""
    text = entry.answer
    if not text:
        text = ""
    for i in range(0, len(text), _CACHED_TOKEN_CHUNK):
        yield TokenEvent(text=text[i : i + _CACHED_TOKEN_CHUNK])
        await asyncio.sleep(0)

    citation_events = [
        CitationEvent(
            index=c.index,
            chunk_id=c.chunk_id,
            source_id=c.source_id,
            title=c.title,
        )
        for c in entry.citations
    ]
    for evt in citation_events:
        yield evt

    yield DoneEvent(
        answer=text,
        citations=tuple(citation_events),
        timings_ms={"cache_similarity": entry.similarity},
    )


@router.post(
    "/chat",
    status_code=status.HTTP_200_OK,
    response_class=EventSourceResponse,
    summary="Stream a cited answer over SSE",
)
async def chat(
    req: ChatRequest,
    _api_key: Annotated[str, Depends(rate_limit)],
) -> EventSourceResponse:
    """Stream a grounded, cited answer for ``req.query``."""

    async def event_stream() -> AsyncIterator[dict[str, str]]:
        with obs.observe(
            "chat",
            input={"query": req.query, "top_k": req.top_k, "rerank": req.rerank},
            as_type="chain",
        ):
            try:
                with obs.observe("cache.lookup", input={"query": req.query}) as cache_span:
                    cached = await answer_cache.lookup(req.query)
                    cache_span.set_output(
                        {
                            "hit": cached is not None,
                            "similarity": getattr(cached, "similarity", 0.0),
                        }
                    )

                if cached is not None:
                    obs.score("cache_hit", value=1)
                    obs.set_trace_io(
                        input={"query": req.query},
                        output={"answer": cached.answer, "cache_hit": True},
                    )
                    async for event in _replay_cached(cached):
                        yield synth_event_to_sse(event)
                    return

                obs.score("cache_hit", value=0)
                result = await hybrid_retrieve(
                    req.query,
                    top_k=req.top_k,
                    rerank=req.rerank,
                )

                done_event: DoneEvent | None = None
                with obs.observe(
                    "synthesize",
                    input={"query": req.query, "chunks": len(result.chunks)},
                    as_type="generation",
                ) as synth_span:
                    async for event in stream_answer(req.query, list(result.chunks)):
                        yield synth_event_to_sse(event)
                        if isinstance(event, DoneEvent):
                            done_event = event
                    if done_event is not None:
                        synth_span.set_output(
                            {
                                "answer": done_event.answer,
                                "citation_count": len(done_event.citations),
                            }
                        )

                if done_event is not None and done_event.answer.strip():
                    await answer_cache.store(
                        req.query,
                        done_event.answer,
                        _citations_from_done(done_event),
                    )
                    obs.set_trace_io(
                        input={"query": req.query},
                        output={
                            "answer": done_event.answer,
                            "cache_hit": False,
                            "citations": [
                                {"source_id": c.source_id, "title": c.title}
                                for c in done_event.citations
                            ],
                        },
                    )
            except Exception as exc:
                log.exception("chat stream failed")
                yield error_event(f"{type(exc).__name__}: {exc}")
            finally:
                obs.flush()

    return EventSourceResponse(event_stream())
