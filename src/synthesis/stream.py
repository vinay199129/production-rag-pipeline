"""Async streaming synthesizer.

Yields a stream of ``SynthEvent`` records that downstream layers
(FastAPI SSE, Streamlit UI, eval harness) can render directly. The full
flow:

    1. Build the numbered-citation prompt.
    2. Stream tokens from the LLM (litellm acompletion with stream=True),
       OR from a deterministic in-process generator when no API key /
       USE_FAKE_SYNTHESIZER=true.
    3. Buffer the full answer, then strip hallucinated citations and emit
       a final ``done`` event with the validated answer + the citations
       that actually survived.

The fake stream is built from the retrieved chunks themselves: it
echoes the first sentence of each chunk with a ``[i]`` marker, so
integration tests can assert that hybrid retrieval flows end-to-end
without an Anthropic key.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from src.settings import get_settings
from src.synthesis.citations import (
    Citation,
    strip_invalid_citations,
    used_citations,
)
from src.synthesis.prompt import build_prompt

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from src.retrieval.types import RetrievedChunk
    from src.synthesis.prompt import Prompt

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TokenEvent:
    """A chunk of generated text. Concatenate ``text`` to reconstruct the answer."""

    text: str
    type: Literal["token"] = "token"


@dataclass(frozen=True, slots=True)
class CitationEvent:
    """A single validated citation. Emitted after streaming ends."""

    index: int
    chunk_id: str
    source_id: str
    title: str
    type: Literal["citation"] = "citation"


@dataclass(frozen=True, slots=True)
class DoneEvent:
    """Stream sentinel carrying the cleaned full answer + citations."""

    answer: str
    citations: tuple[CitationEvent, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)
    type: Literal["done"] = "done"


SynthEvent = TokenEvent | CitationEvent | DoneEvent


def _llm_unavailable() -> bool:
    settings = get_settings()
    if settings.use_fake_synthesizer:
        return True
    return not settings.anthropic_api_key.get_secret_value()


def _first_sentence(text: str, *, max_chars: int = 240) -> str:
    """Return the first sentence-ish span of ``text`` (no LLM, no NLTK)."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    for terminator in (". ", "? ", "! "):
        idx = cleaned.find(terminator)
        if 0 < idx <= max_chars:
            return cleaned[: idx + 1].strip()
    return cleaned[:max_chars].rstrip() + ("…" if len(cleaned) > max_chars else "")


def _fake_answer_text(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Deterministic answer that cites each chunk exactly once.

    Format: a one-line preamble that references the query, then one
    bullet per chunk with the first sentence + ``[i]`` citation marker.
    Cheap, repeatable, and asserts-friendly.
    """
    if not chunks:
        return f"I could not find any sources to answer: {query.strip()}"

    lines = [f"Based on the retrieved sources, here is an answer to: {query.strip()}"]
    for i, chunk in enumerate(chunks, start=1):
        snippet = _first_sentence(chunk.content) or chunk.title
        lines.append(f"- {snippet} [{i}]")
    return "\n".join(lines)


async def _fake_stream(text: str, *, chunk_size: int = 8) -> AsyncIterator[str]:
    """Yield ``text`` in small chunks so the UI sees a real token stream."""
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]
        await asyncio.sleep(0)


async def _litellm_stream(prompt: Prompt) -> AsyncIterator[str]:
    """Yield tokens from litellm acompletion(..., stream=True)."""
    settings = get_settings()
    try:
        import litellm
    except ImportError:
        log.warning("litellm not installed — synthesizer falling back to fake")
        async for tok in _fake_stream(""):
            yield tok
        return

    response: Any = await litellm.acompletion(
        model=settings.generation_model,
        messages=[
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ],
        max_tokens=settings.synthesis_max_tokens,
        temperature=settings.synthesis_temperature,
        stream=True,
        api_key=settings.anthropic_api_key.get_secret_value(),
        timeout=60.0,
    )
    async for part in response:
        delta = part["choices"][0].get("delta", {}) or {}
        text = delta.get("content")
        if text:
            yield text


async def stream_answer(
    query: str,
    chunks: Sequence[RetrievedChunk],
) -> AsyncIterator[SynthEvent]:
    """Stream the synthesized answer for ``query`` grounded in ``chunks``.

    Yields :class:`TokenEvent` for each generated chunk, followed by a
    burst of :class:`CitationEvent` for every validated citation, and a
    terminal :class:`DoneEvent` carrying the cleaned final answer.
    """
    prompt = build_prompt(query, chunks)
    valid_ids = prompt.valid_citation_ids

    start = asyncio.get_event_loop().time()
    buffer: list[str] = []

    if _llm_unavailable():
        text = _fake_answer_text(query, chunks)
        token_iter: AsyncIterator[str] = _fake_stream(text)
    else:
        token_iter = _litellm_stream(prompt)

    async for piece in token_iter:
        buffer.append(piece)
        yield TokenEvent(text=piece)

    raw_answer = "".join(buffer)
    cleaned = strip_invalid_citations(raw_answer, valid_ids)
    citation_objs = used_citations(cleaned, prompt.citation_map)

    citation_events: list[CitationEvent] = []
    for c in citation_objs:
        evt = _to_citation_event(c)
        citation_events.append(evt)
        yield evt

    elapsed = (asyncio.get_event_loop().time() - start) * 1000
    yield DoneEvent(
        answer=cleaned,
        citations=tuple(citation_events),
        timings_ms={"synthesize_ms": elapsed},
    )


def _to_citation_event(c: Citation) -> CitationEvent:
    return CitationEvent(
        index=c.index,
        chunk_id=c.chunk_id,
        source_id=c.source_id,
        title=c.title,
    )
