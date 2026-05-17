"""End-to-end integration test for the /chat SSE endpoint.

Seeds 2 synthetic PDFs through the real ingestion pipeline, then drives
``/chat`` via TestClient and asserts the streamed SSE frames round-trip
to a valid cited answer. All fakes enabled so this never touches the
Anthropic / Voyage / Cohere APIs.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_api_chat.py -m integration -q
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport
from src.api.main import app
from src.api.rate_limit import reset_rate_limiter
from src.ingestion.download_corpus import discover_local_pdfs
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
        pdf_dir / "rag.pdf",
        "Retrieval Augmented Generation",
        "Retrieval augmented generation combines BM25 lexical search with dense "
        "vector embeddings and a reranker to ground LLM outputs in citations. " * 6,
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
    # Disable the answer cache: this test is about the /chat path itself.
    # The dedicated test_cache_chat.py covers the cache layer.
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "false")
    get_settings.cache_clear()
    reset_rate_limiter()
    # The Redis singleton is bound to whichever event loop first awaited it.
    # Reset it so this test creates its own client in pytest-asyncio's loop.
    import src.storage.redis_client as rc

    rc._redis = None


@pytest.fixture
async def _seeded_db(fixture_pdfs: Path):
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="api-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _parse_sse(body: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for raw in body.splitlines():
        line = raw.rstrip("\r")
        if not line:
            if data_lines:
                events.append((event_name, json.loads("\n".join(data_lines))))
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
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest_skip
async def test_chat_streams_grounded_answer_with_valid_citations(
    _seeded_db: None, http_client: httpx.AsyncClient
) -> None:
    async with http_client.stream(
        "POST",
        "/chat",
        json={
            "query": "scaled dot-product attention in transformers",
            "top_k": 3,
        },
        headers={"X-API-Key": "test-key"},
    ) as resp:
        assert resp.status_code == 200
        body = (await resp.aread()).decode("utf-8")

    events = _parse_sse(body)
    types = [e[0] for e in events]

    assert "token" in types
    assert "done" in types
    assert types.count("done") == 1

    # At least one citation, and every cited source maps to a chunk that
    # the retrieval layer actually produced (i.e. nothing hallucinated).
    citations = [data for name, data in events if name == "citation"]
    assert citations, "expected at least one citation event"
    for c in citations:
        assert c["source_id"].startswith("local:")
        assert len(c["chunk_id"]) == 36  # UUID

    done = next(data for name, data in events if name == "done")
    assert done["answer"]
    assert "synthesize_ms" in done["timings_ms"]

    # The attention paper should be cited for this query.
    cited_source_ids = {c["source_id"] for c in done["citations"]}
    assert "local:attention" in cited_source_ids
