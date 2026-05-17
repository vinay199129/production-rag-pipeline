"""Dataclasses + JSON/JSONL serialisation for the eval suite.

All eval artefacts live in plain JSON/JSONL on disk so they diff
cleanly in git and can be inspected without a Python interpreter.

* ``EvalQuestion`` — one row in ``golden_set.jsonl`` /
  ``synthetic_set.jsonl``. Has the query, an optional reference
  answer, and optional reference contexts.
* ``EvalResult`` — the system's response to one question: answer,
  citations, latency, per-metric scores.
* ``AggregateMetrics`` — summary numbers over a snapshot
  (means + p95 latency).
* ``EvalSnapshot`` — the top-level artefact ``run_eval.py`` writes
  and ``regression_check.py`` reads.

The :func:`load_questions` / :func:`save_snapshot` /
:func:`load_snapshot` helpers are deliberately fail-loud — eval
artefacts are CI gating signals, so a malformed file should crash, not
silently degrade to zeros.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    """One eval row: a query plus optional grading references."""

    id: str
    query: str
    reference_answer: str | None = None
    reference_contexts: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvalQuestion:
        return cls(
            id=str(raw["id"]),
            query=str(raw["query"]),
            reference_answer=raw.get("reference_answer"),
            reference_contexts=tuple(raw.get("reference_contexts") or ()),
            tags=tuple(raw.get("tags") or ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "reference_answer": self.reference_answer,
            "reference_contexts": list(self.reference_contexts),
            "tags": list(self.tags),
        }


@dataclass(frozen=True, slots=True)
class EvalCitation:
    """A citation captured from the streaming /chat response."""

    index: int
    chunk_id: str
    source_id: str
    title: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvalResult:
    """The system's response + scores for one EvalQuestion."""

    id: str
    query: str
    answer: str
    citations: list[EvalCitation] = field(default_factory=list)
    latency_ms: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "latency_ms": round(self.latency_ms, 2),
            "scores": {k: round(float(v), 4) for k, v in self.scores.items()},
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Snapshot-level aggregates."""

    question_count: int
    error_count: int
    means: dict[str, float]
    latency_ms_p50: float
    latency_ms_p95: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_count": self.question_count,
            "error_count": self.error_count,
            "means": {k: round(float(v), 4) for k, v in self.means.items()},
            "latency_ms_p50": round(self.latency_ms_p50, 2),
            "latency_ms_p95": round(self.latency_ms_p95, 2),
        }


@dataclass(slots=True)
class EvalSnapshot:
    """The on-disk artefact produced by ``run_eval.py``."""

    timestamp: str
    git_sha: str | None
    dataset: str
    scorer: str
    results: list[EvalResult]
    aggregates: AggregateMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "git_sha": self.git_sha,
            "dataset": self.dataset,
            "scorer": self.scorer,
            "aggregates": self.aggregates.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# JSONL / JSON I/O
# ---------------------------------------------------------------------------


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read an eval question set from a JSONL file."""
    out: list[EvalQuestion] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_num, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("//"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"{path}:{line_num}: invalid JSON: {exc}"
                raise ValueError(msg) from exc
            out.append(EvalQuestion.from_dict(obj))
    return out


def save_questions(path: Path, questions: Iterable[EvalQuestion]) -> int:
    """Write questions as JSONL; returns the number of rows written."""
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q.to_dict(), ensure_ascii=False))
            fh.write("\n")
            n += 1
    return n


def save_snapshot(path: Path, snapshot: EvalSnapshot) -> None:
    """Write a snapshot as pretty-printed JSON for clean diffs in git."""
    path.write_text(
        json.dumps(snapshot.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_snapshot(path: Path) -> dict[str, Any]:
    """Read a snapshot back as a plain dict (for regression_check)."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return raw


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    # Linear interpolation between the two nearest ranks.
    rank = (pct / 100.0) * (len(values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    frac = rank - lo
    return values[lo] + frac * (values[hi] - values[lo])


def aggregate(results: list[EvalResult]) -> AggregateMetrics:
    """Compute per-metric means + latency p50/p95 across results."""
    successes = [r for r in results if r.error is None]
    score_keys: set[str] = set()
    for r in successes:
        score_keys.update(r.scores)
    means: dict[str, float] = {}
    for key in sorted(score_keys):
        vals = [float(r.scores[key]) for r in successes if key in r.scores]
        if vals:
            means[key] = sum(vals) / len(vals)
    latencies = [r.latency_ms for r in successes]
    return AggregateMetrics(
        question_count=len(results),
        error_count=len(results) - len(successes),
        means=means,
        latency_ms_p50=_percentile(latencies, 50.0),
        latency_ms_p95=_percentile(latencies, 95.0),
    )


def now_iso() -> str:
    """ISO 8601 timestamp in UTC with second precision."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()
