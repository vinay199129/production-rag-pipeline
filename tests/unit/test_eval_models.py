"""Unit tests for evals/models.py — data classes and JSON/JSONL serdes."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.models import (
    AggregateMetrics,
    EvalCitation,
    EvalQuestion,
    EvalResult,
    EvalSnapshot,
    _percentile,
    aggregate,
    load_questions,
    load_snapshot,
    now_iso,
    save_questions,
    save_snapshot,
)


def test_eval_question_roundtrip() -> None:
    q = EvalQuestion(
        id="q1",
        query="What is RAG?",
        reference_answer="retrieval augmented generation",
        reference_contexts=("ctx-a", "ctx-b"),
        tags=("rag",),
    )
    raw = q.to_dict()
    assert raw["reference_contexts"] == ["ctx-a", "ctx-b"]
    back = EvalQuestion.from_dict(raw)
    assert back == q


def test_eval_question_from_dict_defaults() -> None:
    q = EvalQuestion.from_dict({"id": "x", "query": "hi"})
    assert q.reference_answer is None
    assert q.reference_contexts == ()
    assert q.tags == ()


def test_load_save_questions_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "qs.jsonl"
    questions = [
        EvalQuestion(id="a", query="one"),
        EvalQuestion(id="b", query="two", tags=("x",)),
    ]
    n = save_questions(path, questions)
    assert n == 2
    loaded = load_questions(path)
    assert loaded == questions


def test_load_questions_skips_blank_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "qs.jsonl"
    path.write_text(
        '// header comment\n\n{"id": "a", "query": "hello"}\n\n',
        encoding="utf-8",
    )
    loaded = load_questions(path)
    assert [q.id for q in loaded] == ["a"]


def test_load_questions_raises_on_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_questions(path)


def test_eval_result_to_dict_rounds_scores() -> None:
    r = EvalResult(
        id="q1",
        query="hi",
        answer="hi back",
        citations=[EvalCitation(index=1, chunk_id="c", source_id="s", title="t")],
        latency_ms=12.3456,
        scores={"faithfulness": 0.123456789},
    )
    raw = r.to_dict()
    assert raw["latency_ms"] == 12.35
    assert raw["scores"]["faithfulness"] == 0.1235
    assert raw["citations"][0]["chunk_id"] == "c"


def test_percentile_handles_short_lists() -> None:
    assert _percentile([], 95.0) == 0.0
    assert _percentile([42.0], 95.0) == 42.0


def test_percentile_interpolates() -> None:
    # Linear interpolation between ranks 1 and 2 for p50 on a 3-element list.
    assert _percentile([10.0, 20.0, 30.0], 50.0) == pytest.approx(20.0)
    assert _percentile([10.0, 20.0, 30.0], 95.0) == pytest.approx(29.0)


def test_aggregate_computes_means_and_latency() -> None:
    results = [
        EvalResult(
            id="a",
            query="x",
            answer="y",
            latency_ms=100.0,
            scores={"faithfulness": 0.8, "answer_relevancy": 0.7},
        ),
        EvalResult(
            id="b",
            query="x",
            answer="y",
            latency_ms=300.0,
            scores={"faithfulness": 0.6, "answer_relevancy": 0.9},
        ),
        EvalResult(id="c", query="x", answer="", latency_ms=0.0, error="boom"),
    ]
    agg = aggregate(results)
    assert agg.question_count == 3
    assert agg.error_count == 1
    assert agg.means["faithfulness"] == pytest.approx(0.7)
    assert agg.means["answer_relevancy"] == pytest.approx(0.8)
    assert agg.latency_ms_p50 == pytest.approx(200.0)


def test_aggregate_empty_results() -> None:
    agg = aggregate([])
    assert agg == AggregateMetrics(
        question_count=0,
        error_count=0,
        means={},
        latency_ms_p50=0.0,
        latency_ms_p95=0.0,
    )


def test_save_and_load_snapshot_roundtrip(tmp_path: Path) -> None:
    snapshot = EvalSnapshot(
        timestamp=now_iso(),
        git_sha="abc123",
        dataset="evals/golden_set.jsonl",
        scorer="FakeFaithfulnessScorer",
        results=[
            EvalResult(
                id="q1",
                query="hi",
                answer="hi back",
                latency_ms=42.0,
                scores={"faithfulness": 1.0},
            )
        ],
        aggregates=AggregateMetrics(
            question_count=1,
            error_count=0,
            means={"faithfulness": 1.0},
            latency_ms_p50=42.0,
            latency_ms_p95=42.0,
        ),
    )
    path = tmp_path / "snap.json"
    save_snapshot(path, snapshot)
    raw = load_snapshot(path)
    assert raw["git_sha"] == "abc123"
    assert raw["scorer"] == "FakeFaithfulnessScorer"
    assert raw["results"][0]["scores"]["faithfulness"] == 1.0
    assert raw["aggregates"]["means"]["faithfulness"] == 1.0


def test_now_iso_format() -> None:
    ts = now_iso()
    assert "T" in ts
    assert ts.endswith("+00:00")
