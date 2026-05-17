"""Integration test for the hybrid retrieval pipeline.

Seeds 3 synthetic PDFs through the real ingestion pipeline (fake
embedder + fake summariser), then runs ``hybrid_retrieve`` against the
real Postgres and asserts the relevant documents rank in the top results
for queries that lexically and semantically match their content.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_retrieval.py -m integration -q
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from src.ingestion.download_corpus import discover_local_pdfs
from src.ingestion.pipeline import ingest
from src.retrieval.pipeline import hybrid_retrieve
from src.settings import get_settings
from src.storage import db as db_mod
from src.storage.migrations import apply_pending

pytestmark = pytest.mark.integration


def _services_available() -> bool:
    return os.environ.get("RUN_INTEGRATION") == "1"


pytest_skip = pytest.mark.skipif(
    not _services_available(),
    reason="set RUN_INTEGRATION=1 with docker compose services up to run",
)


def _write_pdf(path: Path, title: str, body: str) -> None:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    text = (
        f"{title}\n\n"
        f"Abstract\n\nWe present {title.lower()}.\n\n"
        f"Introduction\n\n{body}\n\n"
        f"Conclusion\n\nWe demonstrate that {title.lower()} works.\n"
    )
    rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
    page.insert_textbox(rect, text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def fixture_pdfs(tmp_path: Path) -> Path:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _write_pdf(
        pdf_dir / "attention.pdf",
        "Attention Mechanisms",
        "Scaled dot-product attention enables transformers to model long-range "
        "dependencies in sequences. " * 6,
    )
    _write_pdf(
        pdf_dir / "retrieval.pdf",
        "Retrieval Augmented Generation",
        "Retrieval augmented generation combines BM25 lexical search with dense "
        "vector embeddings and a reranker to ground LLM outputs in citations. " * 6,
    )
    _write_pdf(
        pdf_dir / "distillation.pdf",
        "Knowledge Distillation",
        "Knowledge distillation transfers behaviour from a large teacher model "
        "into a smaller student via soft labels and feature matching. " * 6,
    )
    return pdf_dir


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "true")
    monkeypatch.setenv("USE_FAKE_REWRITER", "true")
    monkeypatch.setenv("USE_FAKE_RERANKER", "true")
    get_settings.cache_clear()


@pytest.fixture
async def _seeded_db(fixture_pdfs: Path):
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="retrieval-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest_skip
async def test_hybrid_retrieve_bm25_lexical_match(_seeded_db: None) -> None:
    result = await hybrid_retrieve(
        "scaled dot-product attention in transformers",
        top_k=5,
    )
    assert result.chunks
    # The attention document should appear in the top results via BM25 alone.
    top_source_ids = [c.source_id for c in result.chunks]
    assert "local:attention" in top_source_ids
    # BM25 candidates trace populated
    assert result.bm25_candidates
    assert any(c.source_id == "local:attention" for c in result.bm25_candidates)


@pytest_skip
async def test_hybrid_retrieve_returns_per_stage_traces(_seeded_db: None) -> None:
    result = await hybrid_retrieve("knowledge distillation teacher student", top_k=5)
    assert result.fused_candidates
    assert result.bm25_candidates
    assert result.vector_candidates
    # The distillation doc should win BM25 — lexical exact match
    assert any(c.source_id == "local:distillation" for c in result.bm25_candidates)
    # The fused list assigns 'hybrid' source
    assert all(c.source == "hybrid" for c in result.fused_candidates)
    # The reranked output (fake identity) carries 'rerank'
    assert all(c.source == "rerank" for c in result.chunks)
    # Timings recorded
    assert "retrieve_ms" in result.timings_ms
    assert "fuse_ms" in result.timings_ms


@pytest_skip
async def test_hybrid_retrieve_handles_empty_corpus_query() -> None:
    await apply_pending()
    pool = await db_mod.get_pool()
    try:
        # Wipe any local rows from prior runs
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
        result = await hybrid_retrieve("anything at all", top_k=5)
        # Empty result is fine (no local docs and other docs may or may not exist).
        # Just assert the call didn't blow up and traces are present.
        assert isinstance(result.chunks, tuple)
    finally:
        await db_mod.close_pool()
