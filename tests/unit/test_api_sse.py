"""Unit tests for src/api/sse.py."""

from __future__ import annotations

import json

from src.api.sse import error_event, synth_event_to_sse
from src.synthesis.stream import CitationEvent, DoneEvent, TokenEvent


def test_token_event_serialises() -> None:
    sse = synth_event_to_sse(TokenEvent(text="hello"))
    assert sse["event"] == "token"
    payload = json.loads(sse["data"])
    assert payload == {"type": "token", "text": "hello"}


def test_citation_event_serialises() -> None:
    sse = synth_event_to_sse(CitationEvent(index=1, chunk_id="c1", source_id="s1", title="T"))
    assert sse["event"] == "citation"
    payload = json.loads(sse["data"])
    assert payload == {
        "type": "citation",
        "index": 1,
        "chunk_id": "c1",
        "source_id": "s1",
        "title": "T",
    }


def test_done_event_carries_citations_and_timings() -> None:
    sse = synth_event_to_sse(
        DoneEvent(
            answer="ans [1]",
            citations=(CitationEvent(index=1, chunk_id="c1", source_id="s1", title="T"),),
            timings_ms={"synthesize_ms": 12.5},
        )
    )
    assert sse["event"] == "done"
    payload = json.loads(sse["data"])
    assert payload["answer"] == "ans [1]"
    assert payload["timings_ms"] == {"synthesize_ms": 12.5}
    assert payload["citations"][0]["index"] == 1


def test_error_event() -> None:
    sse = error_event("boom")
    assert sse["event"] == "error"
    assert json.loads(sse["data"]) == {"message": "boom"}
