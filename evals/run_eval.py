"""Run an eval set through /chat and write an eval-snapshot.json.

The runner uses the ASGI transport so it can drive the FastAPI app in
the same process — no separate uvicorn worker required. For each
question we record the streamed answer text, the citations from the
``done`` SSE frame, the wall-clock latency, and per-metric scores from
either the real :class:`RagasFaithfulnessScorer` or the deterministic
:class:`FakeFaithfulnessScorer`.

Run with::

    uv run python -m evals.run_eval \\
        --dataset evals/golden_set.jsonl \\
        --out evals/eval-snapshot.json \\
        --fake-scorer

The snapshot is a plain JSON document so it diffs cleanly in PRs and
can be parsed by :mod:`evals.regression_check` without ceremony.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import typer
from httpx import ASGITransport
from src.observability.ragas_scorer import (
    FakeFaithfulnessScorer,
    RagasFaithfulnessScorer,
    TraceSample,
)
from src.settings import get_settings

from evals.models import (
    AggregateMetrics,
    EvalCitation,
    EvalQuestion,
    EvalResult,
    EvalSnapshot,
    aggregate,
    load_questions,
    now_iso,
    save_snapshot,
)

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False, help="Run an eval set against /chat.")


# ---------------------------------------------------------------------------
# SSE plumbing
# ---------------------------------------------------------------------------


def _decode_sse_body(body: bytes) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for raw in body.decode("utf-8", errors="replace").splitlines():
        line = raw.rstrip("\r")
        if line == "":
            if data_lines:
                try:
                    events.append((event_name, json.loads("\n".join(data_lines))))
                except json.JSONDecodeError:
                    log.warning("dropping malformed eval SSE data")
            event_name = "message"
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())
    if data_lines:
        try:
            events.append((event_name, json.loads("\n".join(data_lines))))
        except json.JSONDecodeError:
            pass
    return events


# ---------------------------------------------------------------------------
# Per-question execution
# ---------------------------------------------------------------------------


async def _run_one(
    client: httpx.AsyncClient,
    question: EvalQuestion,
    *,
    top_k: int,
    rerank: bool,
    api_key: str | None,
) -> tuple[EvalResult, TraceSample | None]:
    """Run one question through /chat and capture answer + citations."""
    headers = {"X-API-Key": api_key} if api_key else {}
    started = time.perf_counter()
    try:
        resp = await client.post(
            "/chat",
            json={"query": question.query, "top_k": top_k, "rerank": rerank},
            headers=headers,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return (
            EvalResult(
                id=question.id,
                query=question.query,
                answer="",
                latency_ms=elapsed_ms,
                error=f"{type(exc).__name__}: {exc}",
            ),
            None,
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if resp.status_code != 200:
        return (
            EvalResult(
                id=question.id,
                query=question.query,
                answer="",
                latency_ms=elapsed_ms,
                error=f"HTTP {resp.status_code}: {resp.text[:200]}",
            ),
            None,
        )

    events = _decode_sse_body(resp.content)
    answer = ""
    citations: list[EvalCitation] = []
    contexts: list[str] = []
    error: str | None = None
    for name, payload in events:
        if name == "token":
            answer += payload.get("text", "")
        elif name == "citation":
            citations.append(
                EvalCitation(
                    index=int(payload.get("index", len(citations) + 1)),
                    chunk_id=str(payload.get("chunk_id", "")),
                    source_id=str(payload.get("source_id", "")),
                    title=str(payload.get("title", "")),
                )
            )
        elif name == "done":
            answer = payload.get("answer", answer)
            for c in payload.get("citations") or []:
                title = str(c.get("title", ""))
                source = str(c.get("source_id", ""))
                if title or source:
                    contexts.append(f"{title} {source}".strip())
        elif name == "error":
            error = str(payload.get("message", "unknown error"))

    result = EvalResult(
        id=question.id,
        query=question.query,
        answer=answer,
        citations=citations,
        latency_ms=elapsed_ms,
        error=error,
    )
    sample = (
        TraceSample(
            trace_id=question.id,
            query=question.query,
            answer=answer,
            contexts=tuple(contexts) if contexts else question.reference_contexts,
        )
        if error is None
        else None
    )
    return result, sample


# ---------------------------------------------------------------------------
# Scorer selection
# ---------------------------------------------------------------------------


def _build_scorer(use_fake: bool) -> FakeFaithfulnessScorer | RagasFaithfulnessScorer:
    settings = get_settings()
    if use_fake or settings.use_fake_ragas:
        return FakeFaithfulnessScorer()
    api_key = (
        settings.anthropic_api_key.get_secret_value() or settings.openai_api_key.get_secret_value()
    )
    model = (
        settings.generation_model
        if settings.anthropic_api_key.get_secret_value()
        else "openai/gpt-4o-mini"
    )
    if not api_key:
        log.warning("no LLM key configured; using FakeFaithfulnessScorer")
        return FakeFaithfulnessScorer()
    return RagasFaithfulnessScorer(llm_model=model, llm_api_key=api_key)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path.cwd(),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


async def run_eval(
    dataset_path: Path,
    *,
    top_k: int = 5,
    rerank: bool = True,
    api_key: str | None = None,
    use_fake_scorer: bool = False,
    limit: int | None = None,
    app_factory: Any = None,
) -> EvalSnapshot:
    """Drive ``/chat`` over every question in ``dataset_path`` + score them."""
    questions = load_questions(dataset_path)
    if limit is not None:
        questions = questions[:limit]

    if app_factory is None:
        from src.api.main import app as fastapi_app

        fastapi_app_obj = fastapi_app
    else:
        fastapi_app_obj = app_factory()

    transport = ASGITransport(app=fastapi_app_obj)
    results: list[EvalResult] = []
    samples: list[TraceSample] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://eval") as client:
        for question in questions:
            result, sample = await _run_one(
                client, question, top_k=top_k, rerank=rerank, api_key=api_key
            )
            results.append(result)
            if sample is not None:
                samples.append(sample)

    scorer = _build_scorer(use_fake_scorer)
    if samples:
        score_results = await scorer.score(samples)
        by_id = {sr.trace_id: sr.scores for sr in score_results}
        for r in results:
            if r.id in by_id:
                r.scores = dict(by_id[r.id])

    aggregates: AggregateMetrics = aggregate(results)
    snapshot = EvalSnapshot(
        timestamp=now_iso(),
        git_sha=_git_sha(),
        dataset=str(dataset_path),
        scorer=type(scorer).__name__,
        results=results,
        aggregates=aggregates,
    )
    return snapshot


@app.command()
def main(
    dataset: Path = typer.Option(
        Path("evals/golden_set.jsonl"),
        "--dataset",
        "-d",
        help="JSONL file of EvalQuestion rows.",
    ),
    out: Path = typer.Option(
        Path("evals/eval-snapshot.json"),
        "--out",
        "-o",
        help="Where to write the snapshot JSON.",
    ),
    top_k: int = typer.Option(5, "--top-k", min=1, max=20),
    rerank: bool = typer.Option(True, "--rerank/--no-rerank"),
    api_key_env: str = typer.Option(
        "API_KEY",
        "--api-key-env",
        help="Name of the env var holding the X-API-Key for /chat.",
    ),
    use_fake_scorer: bool = typer.Option(
        False,
        "--fake-scorer/--real-scorer",
        help="Force the deterministic faithfulness scorer.",
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Optional cap on the number of questions to run."
    ),
) -> None:
    """Run the eval and emit a snapshot JSON."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    api_key = os.environ.get(api_key_env)
    snapshot = asyncio.run(
        run_eval(
            dataset,
            top_k=top_k,
            rerank=rerank,
            api_key=api_key,
            use_fake_scorer=use_fake_scorer,
            limit=limit,
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    save_snapshot(out, snapshot)
    typer.echo(
        f"wrote {len(snapshot.results)} results to {out} "
        f"(scorer={snapshot.scorer}, errors={snapshot.aggregates.error_count}, "
        f"p95={snapshot.aggregates.latency_ms_p95:.1f}ms)"
    )


if __name__ == "__main__":
    app()
