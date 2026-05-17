"""Integration test for GET /stats against real Postgres + Redis.

Ingests a tiny fixture corpus, then asserts ``/stats`` reports the
right counts and the most recent ingestion-run metadata.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_api_stats.py -m integration -q
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport
from src.api.main import app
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
    text = f"{title}\n\n{body}\n"
    rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
    page.insert_textbox(rect, text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def fixture_pdfs(tmp_path: Path) -> Path:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _write_pdf(
        pdf_dir / "a.pdf",
        "Doc A",
        "This is fixture A. " * 30,
    )
    _write_pdf(
        pdf_dir / "b.pdf",
        "Doc B",
        "This is fixture B. " * 30,
    )
    return pdf_dir


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "true")
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "false")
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
        await conn.execute("DELETE FROM ingestion_runs WHERE corpus_name LIKE 'stats-%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="stats-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
        await conn.execute("DELETE FROM ingestion_runs WHERE corpus_name LIKE 'stats-%'")
    await db_mod.close_pool()


@pytest_skip
async def test_stats_reports_corpus_size_after_ingest(_seeded_db: None) -> None:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.get("/stats")

    assert resp.status_code == 200
    body = resp.json()
    assert body["documents_total"] >= 2
    assert body["chunks_total"] >= 2
    assert body["last_corpus"] == "stats-fixtures"
    assert body["last_ingested_at"] is not None
    assert set(body["cache"]) == {"hits", "misses", "stores"}
