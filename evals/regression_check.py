"""Compare two eval snapshots and exit non-zero on regression.

Reads two ``eval-snapshot.json`` files (a baseline from main and a
candidate from the PR), compares their aggregate metrics, and exits
with code 1 if any quality metric drops by more than
``--threshold`` (default 0.05) or if a latency metric grows by more
than ``--latency-threshold`` (default 0.20, i.e. 20%).

Run with::

    uv run python -m evals.regression_check \\
        --baseline baseline-snapshot.json \\
        --candidate evals/eval-snapshot.json

The output is a human-readable table so the CI log is self-explanatory.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from typing import Any

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, help="Eval-snapshot regression check.")


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MetricDelta:
    """One aggregate metric compared between baseline and candidate."""

    name: str
    baseline: float
    candidate: float
    delta: float
    direction: str  # "higher_better" | "lower_better"
    regressed: bool


@dataclass(slots=True)
class RegressionReport:
    """Result of comparing two snapshots."""

    deltas: list[MetricDelta] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def regressed(self) -> bool:
        return bool(self.errors) or any(d.regressed for d in self.deltas)


def _means(snapshot: dict[str, Any]) -> dict[str, float]:
    aggs = snapshot.get("aggregates", {}) or {}
    means = aggs.get("means", {}) or {}
    return {str(k): float(v) for k, v in means.items()}


def _latency(snapshot: dict[str, Any], key: str) -> float:
    aggs = snapshot.get("aggregates", {}) or {}
    return float(aggs.get(key, 0.0))


def compare_snapshots(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    quality_threshold: float = 0.05,
    latency_threshold: float = 0.20,
) -> RegressionReport:
    """Build a :class:`RegressionReport` for two snapshots."""
    report = RegressionReport()

    base_means = _means(baseline)
    cand_means = _means(candidate)

    # Quality metrics — higher is better. Anything in either snapshot is compared.
    for name in sorted(set(base_means) | set(cand_means)):
        b = base_means.get(name, 0.0)
        c = cand_means.get(name)
        if c is None:
            report.errors.append(f"missing metric in candidate: {name}")
            continue
        delta = c - b
        regressed = delta < -quality_threshold
        report.deltas.append(
            MetricDelta(
                name=name,
                baseline=b,
                candidate=c,
                delta=delta,
                direction="higher_better",
                regressed=regressed,
            )
        )

    # Latency metrics — lower is better. We treat a > latency_threshold relative
    # growth as a regression, never an absolute growth (zero baselines).
    for key in ("latency_ms_p50", "latency_ms_p95"):
        b = _latency(baseline, key)
        c = _latency(candidate, key)
        delta = c - b
        if b > 0:
            relative = delta / b
            regressed = relative > latency_threshold
        else:
            regressed = False
        report.deltas.append(
            MetricDelta(
                name=key,
                baseline=b,
                candidate=c,
                delta=delta,
                direction="lower_better",
                regressed=regressed,
            )
        )

    # Error count guard.
    base_errors = int((baseline.get("aggregates") or {}).get("error_count") or 0)
    cand_errors = int((candidate.get("aggregates") or {}).get("error_count") or 0)
    if cand_errors > base_errors:
        report.errors.append(
            f"candidate has more eval errors ({cand_errors}) than baseline ({base_errors})"
        )

    return report


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------


def _format_row(d: MetricDelta) -> str:
    arrow = "^" if d.delta > 0 else ("v" if d.delta < 0 else "=")
    flag = "  REGRESSED" if d.regressed else ""
    fmt = f"  {d.name:<24} {d.baseline:>10.4f} -> {d.candidate:>10.4f} {arrow} {d.delta:+.4f}{flag}"
    return fmt


def print_report(report: RegressionReport) -> None:
    print("=" * 72)
    print(f"  {'metric':<24} {'baseline':>10}   {'candidate':>10}      delta")
    print("-" * 72)
    for d in report.deltas:
        print(_format_row(d))
    if report.errors:
        print("-" * 72)
        for err in report.errors:
            print(f"  ERROR: {err}")
    print("=" * 72)
    status = "REGRESSED" if report.regressed else "OK"
    print(f"  verdict: {status}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@app.command()
def main(
    baseline: Path = typer.Option(..., "--baseline", "-b", help="Baseline eval-snapshot.json"),
    candidate: Path = typer.Option(..., "--candidate", "-c", help="Candidate eval-snapshot.json"),
    quality_threshold: float = typer.Option(
        0.05,
        "--threshold",
        "-t",
        min=0.0,
        max=1.0,
        help="Max allowed drop in any quality metric.",
    ),
    latency_threshold: float = typer.Option(
        0.20,
        "--latency-threshold",
        min=0.0,
        max=5.0,
        help="Max allowed relative growth in p50/p95 latency.",
    ),
) -> None:
    """Compare two eval snapshots; exit non-zero on regression."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    base_raw = json.loads(baseline.read_text(encoding="utf-8"))
    cand_raw = json.loads(candidate.read_text(encoding="utf-8"))
    report = compare_snapshots(
        base_raw,
        cand_raw,
        quality_threshold=quality_threshold,
        latency_threshold=latency_threshold,
    )
    print_report(report)
    if report.regressed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    sys.exit(app())
