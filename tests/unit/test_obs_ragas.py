"""Unit tests for src/observability/ragas_scorer.py."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from src.observability.ragas_scorer import (
    FakeFaithfulnessScorer,
    ScoreResult,
    TraceSample,
    _trace_to_sample,
    _write_scores,
    build_scorer,
    fetch_recent_samples,
    score_recent_traces,
)
from src.settings import get_settings


@pytest.fixture(autouse=True)
def _force_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_RAGAS", "true")
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    get_settings.cache_clear()


async def test_fake_scorer_is_deterministic() -> None:
    scorer = FakeFaithfulnessScorer()
    samples = [
        TraceSample(
            trace_id="t-1",
            query="attention mechanisms",
            answer="Attention mechanisms compute weighted sums over positions.",
            contexts=("Attention computes weighted sums of values across positions.",),
        ),
        TraceSample(
            trace_id="t-2",
            query="how does retrieval work",
            answer="Cats purr when content.",
            contexts=("Retrieval combines BM25 lexical search with dense vectors.",),
        ),
    ]
    out = await scorer.score(samples)
    assert [r.trace_id for r in out] == ["t-1", "t-2"]

    # t-1's answer overlaps heavily with the context → high faithfulness.
    # t-2's answer doesn't overlap at all → ~0 faithfulness.
    assert out[0].scores["faithfulness"] > out[1].scores["faithfulness"]
    # answer_relevancy: t-1 answer mentions "attention" + "mechanisms" → high.
    assert out[0].scores["answer_relevancy"] > 0.5
    # Same input → same output.
    out2 = await scorer.score(samples)
    assert out2 == out


def test_build_scorer_picks_fake_when_flag_set() -> None:
    scorer = build_scorer()
    assert isinstance(scorer, FakeFaithfulnessScorer)


def test_build_scorer_picks_fake_when_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_RAGAS", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    scorer = build_scorer()
    assert isinstance(scorer, FakeFaithfulnessScorer)


def test_trace_to_sample_extracts_fields() -> None:
    trace = SimpleNamespace(
        id="trace-123",
        input={"query": "hello"},
        output={
            "answer": "World.",
            "citations": [
                {"title": "Paper A", "source_id": "arxiv:1", "content": "Hello world."},
                {"title": "Paper B", "source_id": "arxiv:2"},
            ],
        },
    )
    sample = _trace_to_sample(trace)
    assert sample is not None
    assert sample.trace_id == "trace-123"
    assert sample.query == "hello"
    assert sample.answer == "World."
    assert len(sample.contexts) == 2
    assert "Paper A" in sample.contexts[0]


def test_trace_to_sample_returns_none_on_missing_fields() -> None:
    trace = SimpleNamespace(id="trace-x", input={}, output={"answer": "no query"})
    assert _trace_to_sample(trace) is None

    trace = SimpleNamespace(id=None, input={"query": "x"}, output={"answer": "y"})
    assert _trace_to_sample(trace) is None


async def test_fetch_recent_samples_paginates() -> None:
    traces = [
        SimpleNamespace(
            id=f"t-{i}",
            input={"query": f"q{i}"},
            output={"answer": f"a{i}", "citations": []},
        )
        for i in range(3)
    ]

    mock_client = MagicMock()
    mock_client.api.trace.list.return_value = SimpleNamespace(data=traces)

    samples = await fetch_recent_samples(mock_client, limit=10, lookback_minutes=30)
    assert [s.trace_id for s in samples] == ["t-0", "t-1", "t-2"]
    call_kwargs = mock_client.api.trace.list.call_args.kwargs
    assert call_kwargs["name"] == "chat"
    assert call_kwargs["limit"] == 10
    assert isinstance(call_kwargs["from_timestamp"], datetime)
    assert call_kwargs["from_timestamp"].tzinfo == UTC


async def test_fetch_recent_samples_handles_errors() -> None:
    mock_client = MagicMock()
    mock_client.api.trace.list.side_effect = RuntimeError("network down")
    samples = await fetch_recent_samples(mock_client, limit=5, lookback_minutes=5)
    assert samples == []


def test_write_scores_calls_create_score() -> None:
    mock_client = MagicMock()
    results = [
        ScoreResult(trace_id="t-1", scores={"faithfulness": 0.8, "answer_relevancy": 0.7}),
        ScoreResult(trace_id="t-2", scores={"faithfulness": 0.5}),
    ]
    written = _write_scores(mock_client, results)
    assert written == 3
    assert mock_client.create_score.call_count == 3
    mock_client.flush.assert_called_once()


def test_write_scores_continues_on_per_call_failure() -> None:
    mock_client = MagicMock()
    mock_client.create_score.side_effect = [None, RuntimeError("rate-limited"), None]
    results = [
        ScoreResult(
            trace_id="t-1",
            scores={"faithfulness": 0.5, "answer_relevancy": 0.6},
        ),
        ScoreResult(trace_id="t-2", scores={"faithfulness": 0.7}),
    ]
    written = _write_scores(mock_client, results)
    assert written == 2  # one failed, two succeeded


async def test_score_recent_traces_end_to_end() -> None:
    traces = [
        SimpleNamespace(
            id="t-1",
            input={"query": "how does attention work"},
            output={
                "answer": "Attention computes weighted sums of values.",
                "citations": [{"title": "Attn", "source_id": "arxiv:1"}],
            },
        ),
    ]
    mock_client = MagicMock()
    mock_client.api.trace.list.return_value = SimpleNamespace(data=traces)

    results = await score_recent_traces(
        limit=10,
        lookback_minutes=10,
        scorer=FakeFaithfulnessScorer(),
        client=mock_client,
    )
    assert len(results) == 1
    assert results[0].trace_id == "t-1"
    assert "faithfulness" in results[0].scores
    # Each metric should turn into a create_score call.
    assert mock_client.create_score.call_count == len(results[0].scores)


async def test_score_recent_traces_noop_when_no_client() -> None:
    results = await score_recent_traces(client=None)
    assert results == []
