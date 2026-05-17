"""End-to-end integration test for evals/run_eval.py.

Ingests a tiny fixture corpus, then runs the eval runner with the fake
synthesizer + fake faithfulness scorer so the full pipeline
(retrieval → synthesis → scoring → snapshot) exercises real Postgres
+ Redis without needing any external LLM keys.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_eval_runner.py -m integration -q
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from evals.models import EvalQuestion, load_snapshot, save_questions
from evals.run_eval import run_eval
from src.cache.semantic_answer import reset_cache_stats
from src.ingestion.download_corpus import discover_local_pdfs
from src.ingestion.pipeline import ingest
from src.settings import get_settings
from src.storage import db as db_mod
from src.storage.migrations import apply_pending

pytestmark = pytest.mark.integration

pytest_skip = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 with docker compose services up to run",
)


def _write_pdf(path: Path, title: str, body: str) -> None:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    text = f"{title}\n\nAbstract\n\nWe present {title.lower()}.\n\n{body}\n"
    rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
    page.insert_textbox(rect, text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def fixture_pdfs(tmp_path: Path) -> Path:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _write_pdf(
        pdf_dir / "rag.pdf",
        "Retrieval Augmented Generation",
        "Retrieval augmented generation combines BM25 lexical search with dense "
        "vector embeddings and a reranker to ground LLM outputs in citations. " * 6,
    )
    _write_pdf(
        pdf_dir / "attention.pdf",
        "Attention Mechanisms",
        "Scaled dot-product attention enables transformers to model long-range "
        "dependencies in sequences. " * 6,
    )
    return pdf_dir


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "true")
    monkeypatch.setenv("USE_FAKE_REWRITER", "true")
    monkeypatch.setenv("USE_FAKE_RERANKER", "true")
    monkeypatch.setenv("USE_FAKE_SYNTHESIZER", "true")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "false")
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "false")
    monkeypatch.setenv("USE_FAKE_RAGAS", "true")
    get_settings.cache_clear()
    reset_cache_stats()
    import src.storage.redis_client as rc

    rc._redis = None


@pytest.fixture
async def _seeded_db(fixture_pdfs: Path) -> AsyncIterator[None]:
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="eval-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest_skip
async def test_run_eval_emits_snapshot_with_scores(_seeded_db: None, tmp_path: Path) -> None:
    dataset = tmp_path / "ds.jsonl"
    save_questions(
        dataset,
        [
            EvalQuestion(
                id="q1",
                query="What is retrieval augmented generation?",
                reference_contexts=("retrieval augmented generation",),
            ),
            EvalQuestion(
                id="q2",
                query="Explain scaled dot-product attention.",
                reference_contexts=("scaled dot-product attention transformers",),
            ),
        ],
    )

    snapshot = await run_eval(
        dataset,
        api_key="test-key",
        use_fake_scorer=True,
    )

    assert snapshot.scorer == "FakeFaithfulnessScorer"
    assert len(snapshot.results) == 2
    for r in snapshot.results:
        assert r.error is None, f"unexpected error: {r.error}"
        assert r.answer, "answer should not be empty"
        assert r.latency_ms > 0
        # Fake scorer always emits faithfulness + answer_relevancy
        assert "faithfulness" in r.scores
        assert 0.0 <= r.scores["faithfulness"] <= 1.0

    assert snapshot.aggregates.question_count == 2
    assert snapshot.aggregates.error_count == 0
    assert "faithfulness" in snapshot.aggregates.means
    assert snapshot.aggregates.latency_ms_p95 > 0

    # Persist and re-parse the snapshot to confirm shape.
    from evals.models import save_snapshot

    out = tmp_path / "snap.json"
    save_snapshot(out, snapshot)
    raw = load_snapshot(out)
    assert raw["scorer"] == "FakeFaithfulnessScorer"
    assert len(raw["results"]) == 2
    assert "means" in raw["aggregates"]
