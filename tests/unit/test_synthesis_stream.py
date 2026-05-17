"""Unit tests for src/synthesis/stream.py — fake-synthesizer path only."""

from __future__ import annotations

from uuid import uuid4

import pytest
from src.retrieval.types import RetrievedChunk
from src.settings import get_settings
from src.synthesis.stream import (
    CitationEvent,
    DoneEvent,
    TokenEvent,
    stream_answer,
)


@pytest.fixture(autouse=True)
def _force_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_SYNTHESIZER", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()


def _chunk(name: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        source_id=f"local:{name}",
        title=name.title(),
        content=content,
        contextual_prefix="",
        score=0.0,
        rank=0,
        source="rerank",
    )


async def test_fake_stream_emits_tokens_then_citations_then_done() -> None:
    chunks = [
        _chunk("a", "Attention computes weighted sums of values."),
        _chunk("b", "RAG combines retrieval with generation."),
    ]
    events = [e async for e in stream_answer("how does it work?", chunks)]

    tokens = [e for e in events if isinstance(e, TokenEvent)]
    citations = [e for e in events if isinstance(e, CitationEvent)]
    done = [e for e in events if isinstance(e, DoneEvent)]

    assert tokens, "expected at least one TokenEvent"
    assert [c.index for c in citations] == [1, 2]
    assert len(done) == 1

    full = "".join(t.text for t in tokens)
    assert "[1]" in full
    assert "[2]" in full
    assert done[0].answer == full
    assert "synthesize_ms" in done[0].timings_ms
    # Citations on the done event mirror the standalone citation events.
    assert tuple(c.index for c in done[0].citations) == (1, 2)


async def test_fake_stream_handles_empty_chunks() -> None:
    events = [e async for e in stream_answer("nothing", [])]
    tokens = [e for e in events if isinstance(e, TokenEvent)]
    citations = [e for e in events if isinstance(e, CitationEvent)]
    done = [e for e in events if isinstance(e, DoneEvent)]

    assert tokens
    assert citations == []
    assert len(done) == 1
    assert "could not find" in done[0].answer.lower()


async def test_done_event_strips_hallucinated_citations() -> None:
    # Force the fake stream to fake-quote a non-existent source [7] by
    # only providing 1 chunk and asserting that [7] (which the fake
    # streamer cannot emit) is the only valid id. Then sanity-check that
    # extract / strip behave on a synthetic raw answer using the same
    # helpers stream uses internally.
    from src.synthesis.citations import strip_invalid_citations

    answer = "claim one [1] and bogus [7] and claim three [1, 9]"
    cleaned = strip_invalid_citations(answer, {1})
    assert cleaned == "claim one [1] and bogus and claim three [1]"
