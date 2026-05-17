"""Unit tests for the GET /stats endpoint.

The endpoint is intentionally fail-open: a database outage should
return zero counts rather than a 5xx so the sidebar in the frontend
can still render the cache snapshot.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from httpx import ASGITransport
from src.api.main import app
from src.cache.semantic_answer import CacheStats


class _Conn:
    def __init__(self, counts: dict[str, int], run: dict[str, Any] | None) -> None:
        self._counts = counts
        self._run = run

    async def fetchrow(self, sql: str) -> dict[str, Any] | None:
        if "FROM ingestion_runs" in sql:
            return self._run
        return self._counts

    async def __aenter__(self) -> _Conn:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


class _Pool:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    def acquire(self) -> _Conn:
        return self._conn


@pytest.fixture
def http_client():  # type: ignore[no-untyped-def]
    transport = ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_stats_returns_corpus_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finished = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
    pool = _Pool(
        _Conn(
            counts={"documents_total": 12, "chunks_total": 345},
            run={"corpus_name": "test-corpus", "finished_at": finished},
        )
    )

    async def fake_get_pool() -> _Pool:
        return pool

    monkeypatch.setattr("src.api.routes.stats.db.get_pool", fake_get_pool)
    monkeypatch.setattr(
        "src.api.routes.stats.get_cache_stats",
        lambda: CacheStats(hits=3, misses=1, stores=2),
    )

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.get("/stats")

    assert resp.status_code == 200
    body = resp.json()
    assert body["documents_total"] == 12
    assert body["chunks_total"] == 345
    assert body["last_corpus"] == "test-corpus"
    assert body["last_ingested_at"].startswith("2024-05-01")
    assert body["cache"] == {"hits": 3, "misses": 1, "stores": 2}


@pytest.mark.asyncio
async def test_stats_fail_open_on_db_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get_pool() -> Any:
        raise RuntimeError("postgres unreachable")

    monkeypatch.setattr("src.api.routes.stats.db.get_pool", fake_get_pool)
    monkeypatch.setattr(
        "src.api.routes.stats.get_cache_stats",
        lambda: CacheStats(hits=0, misses=0, stores=0),
    )

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.get("/stats")

    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "documents_total": 0,
        "chunks_total": 0,
        "last_ingested_at": None,
        "last_corpus": None,
        "cache": {"hits": 0, "misses": 0, "stores": 0},
    }


@pytest.mark.asyncio
async def test_stats_no_runs_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _Pool(
        _Conn(
            counts={"documents_total": 0, "chunks_total": 0},
            run=None,
        )
    )

    async def fake_get_pool() -> _Pool:
        return pool

    monkeypatch.setattr("src.api.routes.stats.db.get_pool", fake_get_pool)
    monkeypatch.setattr(
        "src.api.routes.stats.get_cache_stats",
        lambda: CacheStats(hits=0, misses=0, stores=0),
    )

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.get("/stats")

    assert resp.status_code == 200
    body = resp.json()
    assert body["last_corpus"] is None
    assert body["last_ingested_at"] is None
    _ = SimpleNamespace  # silence unused import warnings if linter runs
