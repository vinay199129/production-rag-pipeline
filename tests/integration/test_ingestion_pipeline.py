"""End-to-end ingestion integration test.

Generates 2 small synthetic PDFs with PyMuPDF, runs the full pipeline
(parse → fake-summarise → chunk → fake-embed → persist) against the real
docker-compose Postgres, then asserts that documents/chunks rows exist
and that both BM25 and vector queries return the planted content.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_ingestion_pipeline.py -m integration -q
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from src.ingestion.download_corpus import discover_local_pdfs
from src.ingestion.embed import FakeEmbedder
from src.ingestion.pipeline import ingest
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
    """Build a tiny multi-section PDF with PyMuPDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    text = (
        f"{title}\n\n"
        f"Abstract\n\n"
        f"This paper introduces {title.lower()}. It is intended as a test fixture.\n\n"
        f"Introduction\n\n"
        f"{body}\n\n"
        f"Conclusion\n\n"
        f"We conclude that {title.lower()} works as expected for fixture purposes.\n"
    )
    page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def fixture_pdfs(tmp_path: Path) -> Path:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _write_pdf(
        pdf_dir / "attention.pdf",
        title="Attention Mechanisms",
        body=(
            "We study transformer attention and show why scaled dot-product "
            "attention enables parallelism across long sequences. "
        )
        * 6,
    )
    _write_pdf(
        pdf_dir / "retrieval.pdf",
        title="Retrieval Augmented Generation",
        body=(
            "We describe a retrieval-augmented generation system combining "
            "BM25 lexical search with dense vector embeddings. "
        )
        * 6,
    )
    return pdf_dir


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "true")
    get_settings.cache_clear()


@pytest.fixture
async def _clean_db() -> None:
    """Best-effort cleanup of any rows left from prior runs."""
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest_skip
async def test_pipeline_end_to_end(fixture_pdfs: Path, _clean_db: None) -> None:
    raws = discover_local_pdfs(fixture_pdfs)
    assert len(raws) == 2

    result = await ingest(raws, corpus_name="fixtures", concurrency=2)
    assert result.docs_done == 2
    assert result.chunks_written >= 2
    assert result.errors == ()

    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        doc_count = await conn.fetchval(
            "SELECT count(*) FROM documents WHERE source_id LIKE 'local:%'"
        )
        chunk_count = await conn.fetchval(
            "SELECT count(*) FROM chunks c "
            "JOIN documents d ON d.id = c.document_id "
            "WHERE d.source_id LIKE 'local:%'"
        )
        assert doc_count == 2
        assert chunk_count == result.chunks_written

        # BM25 (tsvector) lookup for content from the second fixture
        ft_row = await conn.fetchrow(
            """
            SELECT d.source_id
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.tsv @@ plainto_tsquery('english', $1)
            LIMIT 1
            """,
            "retrieval augmented generation",
        )
        assert ft_row is not None
        assert ft_row["source_id"] == "local:retrieval"

        # Vector lookup: embed the same chunk text via the same fake embedder
        # and verify it round-trips to the nearest neighbour.
        fake = FakeEmbedder(dimensions=get_settings().embedding_dimensions)
        sample = await conn.fetchrow(
            """
            SELECT c.id, c.content, c.contextual_prefix
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.source_id = 'local:attention'
            ORDER BY c.chunk_index
            LIMIT 1
            """,
        )
        assert sample is not None
        prefix = sample["contextual_prefix"]
        body = sample["content"]
        text = f"{prefix}\n\n{body}" if prefix else body
        [query_vec] = await fake.embed_documents([text])
        nn = await conn.fetchrow(
            """
            SELECT id, 1 - (embedding <=> $1) AS score
            FROM chunks
            ORDER BY embedding <=> $1
            LIMIT 1
            """,
            query_vec,
        )
        assert nn is not None
        assert nn["id"] == sample["id"]
        assert nn["score"] == pytest.approx(1.0, abs=1e-5)


@pytest_skip
async def test_pipeline_reingest_is_idempotent(fixture_pdfs: Path, _clean_db: None) -> None:
    raws = discover_local_pdfs(fixture_pdfs)

    first = await ingest(raws, corpus_name="fixtures", concurrency=2)
    second = await ingest(raws, corpus_name="fixtures", concurrency=2)

    assert first.docs_done == second.docs_done == 2
    assert first.chunks_written == second.chunks_written

    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        # Re-ingest must not duplicate documents
        doc_count = await conn.fetchval(
            "SELECT count(*) FROM documents WHERE source_id LIKE 'local:%'"
        )
        chunk_count = await conn.fetchval(
            "SELECT count(*) FROM chunks c "
            "JOIN documents d ON d.id = c.document_id "
            "WHERE d.source_id LIKE 'local:%'"
        )
        assert doc_count == 2
        assert chunk_count == second.chunks_written
