"""Unit tests for evals/regression_check.py snapshot comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from evals.regression_check import (
    RegressionReport,
    compare_snapshots,
    print_report,
)
from evals.regression_check import (
    app as regression_app,
)
from typer.testing import CliRunner


def _snapshot(
    means: dict[str, float],
    *,
    p50: float = 100.0,
    p95: float = 200.0,
    errors: int = 0,
) -> dict[str, Any]:
    return {
        "timestamp": "2024-01-01T00:00:00+00:00",
        "git_sha": "abc",
        "dataset": "evals/golden_set.jsonl",
        "scorer": "FakeFaithfulnessScorer",
        "aggregates": {
            "question_count": 10,
            "error_count": errors,
            "means": means,
            "latency_ms_p50": p50,
            "latency_ms_p95": p95,
        },
        "results": [],
    }


def test_no_regression_when_metrics_identical() -> None:
    base = _snapshot({"faithfulness": 0.8, "answer_relevancy": 0.7})
    cand = _snapshot({"faithfulness": 0.8, "answer_relevancy": 0.7})
    report = compare_snapshots(base, cand)
    assert report.regressed is False
    assert all(not d.regressed for d in report.deltas)


def test_quality_regression_flagged() -> None:
    base = _snapshot({"faithfulness": 0.80})
    cand = _snapshot({"faithfulness": 0.70})  # drop of 0.10 > 0.05 threshold
    report = compare_snapshots(base, cand, quality_threshold=0.05)
    assert report.regressed is True
    faith = next(d for d in report.deltas if d.name == "faithfulness")
    assert faith.regressed is True
    assert faith.delta == pytest.approx(-0.10)


def test_small_quality_drop_within_threshold_is_ok() -> None:
    base = _snapshot({"faithfulness": 0.80})
    cand = _snapshot({"faithfulness": 0.78})  # drop of 0.02 < 0.05
    report = compare_snapshots(base, cand, quality_threshold=0.05)
    assert report.regressed is False


def test_latency_relative_growth_flagged() -> None:
    base = _snapshot({"faithfulness": 0.80}, p50=100.0, p95=200.0)
    cand = _snapshot({"faithfulness": 0.80}, p50=130.0, p95=260.0)
    report = compare_snapshots(base, cand, latency_threshold=0.20)
    assert report.regressed is True  # 30% / 30% growth > 20%
    p95 = next(d for d in report.deltas if d.name == "latency_ms_p95")
    assert p95.regressed is True


def test_latency_growth_within_threshold_is_ok() -> None:
    base = _snapshot({"faithfulness": 0.80}, p50=100.0, p95=200.0)
    cand = _snapshot({"faithfulness": 0.80}, p50=110.0, p95=220.0)
    report = compare_snapshots(base, cand, latency_threshold=0.20)
    assert report.regressed is False


def test_missing_metric_in_candidate_is_an_error() -> None:
    base = _snapshot({"faithfulness": 0.80, "answer_relevancy": 0.7})
    cand = _snapshot({"faithfulness": 0.80})
    report = compare_snapshots(base, cand)
    assert report.regressed is True
    assert any("missing metric" in e for e in report.errors)


def test_new_metric_in_candidate_compared_against_zero() -> None:
    base = _snapshot({"faithfulness": 0.80})
    cand = _snapshot({"faithfulness": 0.80, "context_precision": 0.9})
    report = compare_snapshots(base, cand)
    ctx = next(d for d in report.deltas if d.name == "context_precision")
    # New metrics start from 0.0 baseline, so any positive value is an improvement.
    assert ctx.regressed is False
    assert ctx.delta == pytest.approx(0.9)


def test_new_errors_flagged() -> None:
    base = _snapshot({"faithfulness": 0.80}, errors=0)
    cand = _snapshot({"faithfulness": 0.80}, errors=2)
    report = compare_snapshots(base, cand)
    assert report.regressed is True
    assert any("more eval errors" in e for e in report.errors)


def test_zero_baseline_latency_is_not_a_regression() -> None:
    base = _snapshot({"faithfulness": 0.80}, p50=0.0, p95=0.0)
    cand = _snapshot({"faithfulness": 0.80}, p50=42.0, p95=84.0)
    report = compare_snapshots(base, cand)
    # Avoid division-by-zero false positives — zero baseline means "no data".
    p50 = next(d for d in report.deltas if d.name == "latency_ms_p50")
    assert p50.regressed is False


def test_print_report_renders_table(capsys: pytest.CaptureFixture[str]) -> None:
    report = RegressionReport()
    base = _snapshot({"faithfulness": 0.8})
    cand = _snapshot({"faithfulness": 0.7})
    report = compare_snapshots(base, cand)
    print_report(report)
    out = capsys.readouterr().out
    assert "faithfulness" in out
    assert "REGRESSED" in out
    assert "verdict" in out


def test_cli_exits_zero_on_no_regression(tmp_path: Path) -> None:
    import json

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(_snapshot({"faithfulness": 0.8})))
    cand_path.write_text(json.dumps(_snapshot({"faithfulness": 0.8})))

    runner = CliRunner()
    result = runner.invoke(
        regression_app,
        ["--baseline", str(base_path), "--candidate", str(cand_path)],
    )
    assert result.exit_code == 0
    assert "verdict: OK" in result.stdout


def test_cli_exits_nonzero_on_regression(tmp_path: Path) -> None:
    import json

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(_snapshot({"faithfulness": 0.9})))
    cand_path.write_text(json.dumps(_snapshot({"faithfulness": 0.7})))

    runner = CliRunner()
    result = runner.invoke(
        regression_app,
        ["--baseline", str(base_path), "--candidate", str(cand_path)],
    )
    assert result.exit_code == 1
    assert "REGRESSED" in result.stdout
