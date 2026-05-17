"""Unit tests for evals/run_eval.py SSE decoding + scorer selection.

The runner orchestration itself (driving the FastAPI ASGI transport
end-to-end) is exercised by the integration test against real Postgres
and Redis — this file focuses on the pure-function pieces so the unit
suite stays fast.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from evals.run_eval import _build_scorer, _decode_sse_body
from src.observability.ragas_scorer import (
    FakeFaithfulnessScorer,
    RagasFaithfulnessScorer,
)
from src.settings import get_settings


def _frame(event: str, data: str) -> bytes:
    return f"event: {event}\ndata: {data}\n\n".encode()


def test_decode_sse_body_handles_multiple_event_types() -> None:
    body = (
        _frame("token", '{"type": "token", "text": "hello "}')
        + _frame("token", '{"type": "token", "text": "world"}')
        + _frame("citation", '{"index": 1, "chunk_id": "c1", "source_id": "s1", "title": "t"}')
        + _frame("done", '{"answer": "hello world", "citations": [], "timings_ms": {}}')
    )
    events = _decode_sse_body(body)
    names = [e[0] for e in events]
    assert names == ["token", "token", "citation", "done"]
    assert events[-1][1]["answer"] == "hello world"


def test_decode_sse_body_drops_malformed_data() -> None:
    body = b"event: token\ndata: not-json\n\n" + _frame("done", '{"answer": "ok"}')
    events = _decode_sse_body(body)
    names = [e[0] for e in events]
    # The bad frame is silently dropped; the good one survives.
    assert names == ["done"]


def test_decode_sse_body_strips_carriage_returns() -> None:
    body = b'event: done\r\ndata: {"answer": "crlf"}\r\n\r\n'
    events = _decode_sse_body(body)
    assert events == [("done", {"answer": "crlf"})]


def test_decode_sse_body_handles_trailing_event_without_blank() -> None:
    body = b'event: done\ndata: {"answer": "tail"}'
    events = _decode_sse_body(body)
    assert events == [("done", {"answer": "tail"})]


def test_build_scorer_returns_fake_when_forced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_FAKE_RAGAS", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    get_settings.cache_clear()
    try:
        scorer = _build_scorer(use_fake=True)
    finally:
        get_settings.cache_clear()
    assert isinstance(scorer, FakeFaithfulnessScorer)


def test_build_scorer_uses_fake_when_no_llm_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_FAKE_RAGAS", "false")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    try:
        scorer = _build_scorer(use_fake=False)
    finally:
        get_settings.cache_clear()
    assert isinstance(scorer, FakeFaithfulnessScorer)


def test_build_scorer_picks_ragas_when_real_keys_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_FAKE_RAGAS", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
    get_settings.cache_clear()
    try:
        scorer = _build_scorer(use_fake=False)
    finally:
        get_settings.cache_clear()
    assert isinstance(scorer, RagasFaithfulnessScorer)


@pytest.mark.asyncio
async def test_run_eval_uses_app_factory_and_records_results(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end-ish: run_eval drives a stub FastAPI through ASGI."""
    from evals.models import EvalQuestion, save_questions
    from evals.run_eval import run_eval
    from fastapi import FastAPI
    from fastapi.responses import PlainTextResponse

    def factory() -> FastAPI:
        sub = FastAPI()

        @sub.post("/chat")
        async def chat() -> PlainTextResponse:  # type: ignore[no-untyped-def]
            body = (
                'event: token\ndata: {"type": "token", "text": "RAG"}\n\n'
                'event: token\ndata: {"type": "token", "text": " is great"}\n\n'
                'event: citation\ndata: {"index": 1, "chunk_id": "c", "source_id": "s", "title": "t"}\n\n'
                'event: done\ndata: {"answer": "RAG is great", "citations": [{"source_id": "s", "title": "t"}], "timings_ms": {}}\n\n'
            )
            return PlainTextResponse(content=body, media_type="text/event-stream")

        return sub

    questions = [
        EvalQuestion(id="q1", query="What is RAG?"),
        EvalQuestion(id="q2", query="And again?"),
    ]
    dataset = tmp_path / "ds.jsonl"
    save_questions(dataset, questions)

    monkeypatch.setenv("USE_FAKE_RAGAS", "true")
    get_settings.cache_clear()
    try:
        with patch("evals.run_eval._git_sha", return_value="deadbeef"):
            snapshot = await run_eval(
                dataset,
                use_fake_scorer=True,
                app_factory=factory,
            )
    finally:
        get_settings.cache_clear()

    assert snapshot.git_sha == "deadbeef"
    assert snapshot.scorer == "FakeFaithfulnessScorer"
    assert len(snapshot.results) == 2
    for r in snapshot.results:
        assert r.error is None
        assert r.answer == "RAG is great"
        assert r.scores.get("faithfulness") is not None
        assert r.latency_ms > 0
    assert snapshot.aggregates.question_count == 2
    assert snapshot.aggregates.error_count == 0
    assert "faithfulness" in snapshot.aggregates.means
