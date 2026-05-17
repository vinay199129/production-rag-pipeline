"""Unit tests verifying the /chat route honours the semantic answer cache.

Uses an in-memory async Redis double identical to ``test_cache_semantic.py``
and monkeypatches ``hybrid_retrieve`` so this test never touches Postgres.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.api.rate_limit import reset_rate_limiter
from src.cache import semantic_answer as cache_mod
from src.cache.semantic_answer import reset_cache_stats
from src.retrieval.types import RetrievalResult, RetrievedChunk
from src.settings import get_settings


class _FakeRedis:
    """Minimal async Redis double for cache testing."""

    def __init__(self) -> None:
        self._kv: dict[str, bytes] = {}
        self._expiry: dict[str, float] = {}

    async def set(self, key: str, value: bytes, *, ex: int | None = None, **_: Any) -> bool:
        self._kv[key] = value
        if ex is not None:
            self._expiry[key] = time.time() + ex
        return True

    async def get(self, key: str) -> bytes | None:
        if key in self._expiry and self._expiry[key] < time.time():
            self._kv.pop(key, None)
            self._expiry.pop(key, None)
            return None
        return self._kv.get(key)

    async def delete(self, *keys: str) -> int:
        n = 0
        for k in keys:
            if self._kv.pop(k, None) is not None:
                n += 1
            self._expiry.pop(k, None)
        return n

    async def scan_iter(
        self, match: str | None = None, count: int | None = None
    ) -> AsyncIterator[str]:
        del count
        prefix = (match or "").rstrip("*")
        for k in list(self._kv.keys()):
            if k.startswith(prefix):
                yield k


def _chunk(name: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        source_id=f"local:{name}",
        title=name.title(),
        content=content,
        contextual_prefix="",
        score=0.0,
        rank=0,
        source="rerank",
    )


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("USE_FAKE_SYNTHESIZER", "true")
    monkeypatch.setenv("USE_FAKE_RERANKER", "true")
    monkeypatch.setenv("USE_FAKE_REWRITER", "true")
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "true")
    monkeypatch.setenv("ANSWER_CACHE_SIMILARITY_THRESHOLD", "0.95")
    get_settings.cache_clear()
    reset_rate_limiter()
    reset_cache_stats()


@pytest.fixture
def fake_redis(monkeypatch: pytest.MonkeyPatch) -> _FakeRedis:
    fr = _FakeRedis()

    async def _get_redis() -> _FakeRedis:
        return fr

    monkeypatch.setattr(cache_mod, "get_redis", _get_redis)
    return fr


@pytest.fixture
def retrieval_counter(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counter = {"calls": 0}
    chunks = (
        _chunk("a", "Attention computes weighted sums of values."),
        _chunk("b", "RAG combines retrieval and generation."),
    )

    async def _fake_retrieve(query: str, **_: object) -> RetrievalResult:
        counter["calls"] += 1
        return RetrievalResult(query=query, chunks=chunks)

    monkeypatch.setattr("src.api.routes.chat.hybrid_retrieve", _fake_retrieve)
    return counter


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    async def _noop_apply():  # type: ignore[no-untyped-def]
        return []

    monkeypatch.setattr("src.api.main.apply_pending", _noop_apply)
    with TestClient(app) as c:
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


def _post(client: TestClient, query: str) -> list[tuple[str, dict[str, object]]]:
    with client.stream(
        "POST",
        "/chat",
        json={"query": query, "top_k": 2},
        headers={"X-API-Key": "test-key"},
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")
    return _parse_sse(body)


def test_second_identical_query_hits_cache(
    client: TestClient,
    fake_redis: _FakeRedis,
    retrieval_counter: dict[str, int],
) -> None:
    # Miss → runs retrieval + synthesis + writes cache.
    events1 = _post(client, "how does attention work?")
    types1 = [e[0] for e in events1]
    done1 = next(d for n, d in events1 if n == "done")
    assert "done" in types1
    assert retrieval_counter["calls"] == 1
    assert cache_mod.get_cache_stats().misses == 1
    assert cache_mod.get_cache_stats().stores == 1

    # Hit → replayed from cache. Retrieval is NOT called again.
    events2 = _post(client, "how does attention work?")
    types2 = [e[0] for e in events2]
    done2 = next(d for n, d in events2 if n == "done")
    assert "done" in types2
    assert retrieval_counter["calls"] == 1, "retrieval should not run on cache hit"
    assert cache_mod.get_cache_stats().hits == 1

    # Same answer text + same citations.
    assert done2["answer"] == done1["answer"]
    assert done2["citations"] == done1["citations"]
    # Cache hit done event carries the similarity score.
    assert "cache_similarity" in done2["timings_ms"]


def test_dissimilar_query_is_a_miss(
    client: TestClient,
    fake_redis: _FakeRedis,
    retrieval_counter: dict[str, int],
) -> None:
    _post(client, "attention mechanisms in transformers")
    _post(client, "completely unrelated question about cats")

    assert retrieval_counter["calls"] == 2
    assert cache_mod.get_cache_stats().hits == 0
    assert cache_mod.get_cache_stats().misses == 2


def test_disabled_cache_always_runs_retrieval(
    client: TestClient,
    fake_redis: _FakeRedis,
    retrieval_counter: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "false")
    get_settings.cache_clear()

    _post(client, "same query")
    _post(client, "same query")

    assert retrieval_counter["calls"] == 2
    assert cache_mod.get_cache_stats().hits == 0
    assert cache_mod.get_cache_stats().stores == 0
