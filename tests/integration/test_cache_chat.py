"""End-to-end integration test for the semantic answer cache.

Boots the real ingestion pipeline against Postgres, then drives ``/chat``
twice with the same query and asserts the second call is served from the
Redis cache (no retrieval, no synthesis re-run).

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_cache_chat.py -m integration -q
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
from src.cache.semantic_answer import (
    CACHE_KEY_PREFIX,
    get_cache_stats,
    reset_cache_stats,
)
from src.ingestion.download_corpus import discover_local_pdfs
from src.ingestion.pipeline import ingest
from src.settings import get_settings
from src.storage import db as db_mod
from src.storage.migrations import apply_pending
from src.storage.redis_client import get_redis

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
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "true")
    monkeypatch.setenv("ANSWER_CACHE_SIMILARITY_THRESHOLD", "0.95")
    monkeypatch.setenv("ANSWER_CACHE_TTL_SECONDS", "300")
    get_settings.cache_clear()
    reset_rate_limiter()
    reset_cache_stats()
    # Drop any Redis client carried over from a prior test's event loop —
    # the singleton's underlying transport is tied to whichever loop first
    # awaited get_redis(), and pytest-asyncio spins a fresh loop per test.
    import src.storage.redis_client as rc

    rc._redis = None


@pytest.fixture
async def _seeded_db(fixture_pdfs: Path):
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="cache-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest.fixture
async def _flushed_redis():
    redis = await get_redis()
    # Remove any stale cache entries from a prior run.
    keys = [k async for k in redis.scan_iter(match=f"{CACHE_KEY_PREFIX}*", count=100)]
    if keys:
        await redis.delete(*keys)
    yield redis
    keys = [k async for k in redis.scan_iter(match=f"{CACHE_KEY_PREFIX}*", count=100)]
    if keys:
        await redis.delete(*keys)
    # Drop the singleton without aclose() — the test loop is about to be
    # torn down and aclose() would try to dispatch onto a closed loop.
    import src.storage.redis_client as rc

    rc._redis = None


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


async def _post(client: httpx.AsyncClient, query: str) -> list[tuple[str, dict[str, object]]]:
    async with client.stream(
        "POST",
        "/chat",
        json={"query": query, "top_k": 3},
        headers={"X-API-Key": "test-key"},
    ) as resp:
        assert resp.status_code == 200
        body = (await resp.aread()).decode("utf-8")
    return _parse_sse(body)


@pytest_skip
async def test_second_identical_query_is_a_cache_hit(
    _seeded_db: None,
    _flushed_redis,
    http_client: httpx.AsyncClient,
) -> None:
    query = "scaled dot-product attention in transformers"

    events1 = await _post(http_client, query)
    done1 = next(d for n, d in events1 if n == "done")
    stats_after_first = get_cache_stats()
    assert stats_after_first.misses == 1
    assert stats_after_first.stores == 1
    assert stats_after_first.hits == 0

    events2 = await _post(http_client, query)
    done2 = next(d for n, d in events2 if n == "done")
    stats_after_second = get_cache_stats()
    assert stats_after_second.hits == 1
    # No additional stores or misses on the cached path.
    assert stats_after_second.misses == 1
    assert stats_after_second.stores == 1

    # Cached replay produces the same answer + citations.
    assert done2["answer"] == done1["answer"]
    assert done2["citations"] == done1["citations"]
    # Cached done event carries similarity ≈ 1.0 (identical query).
    assert "cache_similarity" in done2["timings_ms"]
    assert float(done2["timings_ms"]["cache_similarity"]) >= 0.99
