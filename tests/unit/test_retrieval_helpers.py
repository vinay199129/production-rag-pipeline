"""Unit tests for the rewriter and reranker fallbacks/factories."""

from __future__ import annotations

from uuid import uuid4

import pytest
from src.retrieval.query_rewriter import decompose, expand_for_vector
from src.retrieval.reranker import CohereReranker, FakeReranker, build_reranker
from src.retrieval.types import RetrievedChunk
from src.settings import get_settings

# ---------------------------------------------------------------------------
# Rewriter fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_expand_for_vector_returns_query_when_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("USE_FAKE_REWRITER", "false")
    get_settings.cache_clear()
    assert await expand_for_vector("what is attention?") == "what is attention?"


@pytest.mark.asyncio
async def test_expand_for_vector_respects_use_fake_rewriter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anything")
    monkeypatch.setenv("USE_FAKE_REWRITER", "true")
    get_settings.cache_clear()
    assert await expand_for_vector("q") == "q"


@pytest.mark.asyncio
async def test_decompose_falls_back_to_single_question(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_REWRITER", "true")
    get_settings.cache_clear()
    assert await decompose("what is RAG?") == ["what is RAG?"]


@pytest.mark.asyncio
async def test_decompose_empty_query() -> None:
    assert await decompose("") == []
    assert await decompose("   ") == []


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------


def _chunk(name: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        source_id=name,
        title=name,
        content=name,
        contextual_prefix="",
        score=1.0 - 0.1 * rank,
        rank=rank,
        source="hybrid",
    )


@pytest.mark.asyncio
async def test_fake_reranker_preserves_order_and_truncates() -> None:
    chunks = [_chunk(n, i) for i, n in enumerate("abcde")]
    out = await FakeReranker().rerank("q", chunks, top_n=3)
    assert [c.source_id for c in out] == ["a", "b", "c"]
    assert [c.rank for c in out] == [0, 1, 2]
    assert all(c.source == "rerank" for c in out)


@pytest.mark.asyncio
async def test_fake_reranker_handles_empty() -> None:
    assert await FakeReranker().rerank("q", [], top_n=5) == []


def test_build_reranker_uses_fake_when_forced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_RERANKER", "true")
    monkeypatch.setenv("COHERE_API_KEY", "anything")
    get_settings.cache_clear()
    assert isinstance(build_reranker(), FakeReranker)


def test_build_reranker_falls_back_when_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_RERANKER", "false")
    monkeypatch.setenv("COHERE_API_KEY", "")
    get_settings.cache_clear()
    assert isinstance(build_reranker(), FakeReranker)


def test_build_reranker_returns_cohere_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_RERANKER", "false")
    monkeypatch.setenv("COHERE_API_KEY", "test-cohere-key")
    get_settings.cache_clear()
    r = build_reranker()
    assert isinstance(r, CohereReranker)
    assert r.model == get_settings().rerank_model
