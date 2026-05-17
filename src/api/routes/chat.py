"""POST /chat — streaming Server-Sent Events endpoint.

The full request lifecycle:

    1. ``rate_limit`` dependency authenticates and consumes one token.
    2. Validate the request body.
    3. Run hybrid retrieval (BM25 + dense + RRF + rerank).
    4. Stream synthesis events (token / citation / done) over SSE.

Errors raised mid-stream are mapped to a final ``error`` SSE frame so the
client can render a friendly message without dropping the connection.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from src.api.rate_limit import rate_limit
from src.api.sse import error_event, synth_event_to_sse
from src.retrieval.pipeline import hybrid_retrieve
from src.synthesis.stream import stream_answer

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    """Request body for /chat."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    rerank: bool = True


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
        try:
            result = await hybrid_retrieve(
                req.query,
                top_k=req.top_k,
                rerank=req.rerank,
            )
            async for event in stream_answer(req.query, list(result.chunks)):
                yield synth_event_to_sse(event)
        except Exception as exc:
            log.exception("chat stream failed")
            yield error_event(f"{type(exc).__name__}: {exc}")

    return EventSourceResponse(event_stream())
