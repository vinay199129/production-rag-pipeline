"""Integration test verifying /chat opens the expected Langfuse spans.

We don't need a real Langfuse server — we substitute the SDK class with
a mock that records every call so the test can assert on trace + span
structure. Postgres + Redis still run for real to exercise the full
retrieval pipeline.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_obs_chat.py -m integration -q
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from httpx import ASGITransport
from src.api.main import app
from src.api.rate_limit import reset_rate_limiter
from src.cache.semantic_answer import CACHE_KEY_PREFIX, reset_cache_stats
from src.ingestion.download_corpus import discover_local_pdfs
from src.ingestion.pipeline import ingest
from src.observability import langfuse_client as obs_mod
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
        f"{title}\n\nAbstract\n\nWe present {title.lower()}.\n\n"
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


@pytest.fixture
def mock_langfuse_module(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Substitute the langfuse module with a mock so no server is required."""
    mock_client = MagicMock(name="LangfuseClient")
    span_names: list[str] = []

    @contextmanager
    def _span_cm(*, name: str, **_: Any):
        span_names.append(name)
        yield MagicMock(name=f"LangfuseSpan[{name}]")

    mock_client.start_as_current_observation.side_effect = _span_cm
    mock_client._span_names = span_names

    mock_module = MagicMock()
    mock_module.Langfuse = MagicMock(return_value=mock_client)
    monkeypatch.setitem(sys.modules, "langfuse", mock_module)
    return mock_client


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
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://test-langfuse:3000")
    get_settings.cache_clear()
    reset_rate_limiter()
    reset_cache_stats()
    obs_mod.reset_langfuse()
    import src.storage.redis_client as rc

    rc._redis = None


@pytest.fixture
async def _seeded_db(fixture_pdfs: Path):
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="obs-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest.fixture
async def _flushed_redis():
    redis = await get_redis()
    keys = [k async for k in redis.scan_iter(match=f"{CACHE_KEY_PREFIX}*", count=100)]
    if keys:
        await redis.delete(*keys)
    yield redis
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


@pytest_skip
async def test_chat_opens_expected_langfuse_spans(
    _seeded_db: None,
    _flushed_redis,
    mock_langfuse_module: MagicMock,
    http_client: httpx.AsyncClient,
) -> None:
    async with http_client.stream(
        "POST",
        "/chat",
        json={"query": "scaled dot-product attention", "top_k": 3},
        headers={"X-API-Key": "test-key"},
    ) as resp:
        assert resp.status_code == 200
        body = (await resp.aread()).decode("utf-8")

    events = _parse_sse(body)
    assert any(n == "done" for n, _ in events)

    span_names = list(mock_langfuse_module._span_names)
    # Top-level chat span is opened, plus all retrieval/synthesis stages.
    for expected in ("chat", "cache.lookup", "rewrite", "retrieve", "fuse", "synthesize"):
        assert expected in span_names, f"expected span {expected!r} in {span_names}"

    # The trace was given an input/output payload.
    mock_langfuse_module.set_current_trace_io.assert_called()
    last_call = mock_langfuse_module.set_current_trace_io.call_args
    assert "query" in (last_call.kwargs.get("input") or {})
    assert "answer" in (last_call.kwargs.get("output") or {})

    # Cache-hit score = 0 on the miss path.
    score_calls = mock_langfuse_module.score_current_trace.call_args_list
    score_pairs = [(c.kwargs["name"], c.kwargs["value"]) for c in score_calls]
    assert ("cache_hit", 0) in score_pairs

    # And the request finaliser flushed.
    mock_langfuse_module.flush.assert_called()
