"""Unit tests for src/api/routes/chat.py — exercises /chat with monkeypatched
retrieval + a real fake synthesizer so the test never touches Postgres."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.api.rate_limit import reset_rate_limiter
from src.retrieval.types import RetrievalResult, RetrievedChunk
from src.settings import get_settings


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
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "false")
    get_settings.cache_clear()
    reset_rate_limiter()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    async def _noop_apply():  # type: ignore[no-untyped-def]
        return []

    monkeypatch.setattr("src.api.main.apply_pending", _noop_apply)

    chunks = (
        _chunk("a", "Attention computes weighted sums of values across positions."),
        _chunk("b", "RAG combines retrieval and generation."),
    )

    async def _fake_retrieve(query: str, **_: object) -> RetrievalResult:
        return RetrievalResult(query=query, chunks=chunks)

    monkeypatch.setattr("src.api.routes.chat.hybrid_retrieve", _fake_retrieve)

    with TestClient(app) as c:
        yield c


def _parse_sse(body: str) -> list[tuple[str, dict[str, object]]]:
    """Parse an SSE response body into a list of (event, data) tuples."""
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
        if line.startswith(":"):  # comment / ping
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_chat_requires_api_key(client: TestClient) -> None:
    r = client.post("/chat", json={"query": "hi"})
    assert r.status_code == 401


def test_chat_validates_request_body(client: TestClient) -> None:
    r = client.post("/chat", json={"query": ""}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 422


def test_chat_streams_token_citation_done(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/chat",
        json={"query": "how does attention work?", "top_k": 2},
        headers={"X-API-Key": "test-key"},
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    events = _parse_sse(body)
    types = [e[0] for e in events]

    assert types.count("token") >= 1
    assert types.count("citation") == 2
    assert types.count("done") == 1

    # Citation events carry the chunk metadata, in order.
    citations = [data for name, data in events if name == "citation"]
    assert [c["index"] for c in citations] == [1, 2]
    assert citations[0]["source_id"] == "local:a"

    # Done event carries the cleaned answer + the citations.
    done_data = next(data for name, data in events if name == "done")
    assert done_data["answer"]
    assert len(done_data["citations"]) == 2


def test_chat_emits_error_event_when_retrieval_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _boom(*_a: object, **_kw: object) -> RetrievalResult:
        raise RuntimeError("kaboom")

    monkeypatch.setattr("src.api.routes.chat.hybrid_retrieve", _boom)

    with client.stream(
        "POST",
        "/chat",
        json={"query": "hi"},
        headers={"X-API-Key": "test-key"},
    ) as resp:
        body = resp.read().decode("utf-8")

    events = _parse_sse(body)
    assert events[-1][0] == "error"
    assert "kaboom" in events[-1][1]["message"]


async def _async_passthrough(*_a: object, **_kw: object) -> AsyncIterator[None]:  # pragma: no cover
    if False:
        yield None
