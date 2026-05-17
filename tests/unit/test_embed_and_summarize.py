"""Unit tests for the fake embedder and summary fallback."""

from __future__ import annotations

import math

import pytest
from src.ingestion.embed import FakeEmbedder, build_embedder
from src.ingestion.models import PaperMeta, ParsedDocument
from src.ingestion.summarize import _extractive_summary, summarize
from src.settings import get_settings


def _doc(*, abstract: str | None, body: str = "") -> ParsedDocument:
    return ParsedDocument(
        meta=PaperMeta(source_id="x", title="t", abstract=abstract),
        markdown=body,
    )


@pytest.mark.asyncio
async def test_fake_embedder_is_deterministic() -> None:
    emb = FakeEmbedder(dimensions=64)
    a = await emb.embed_documents(["hello world"])
    b = await emb.embed_documents(["hello world"])
    assert a == b
    assert len(a[0]) == 64


@pytest.mark.asyncio
async def test_fake_embedder_distinguishes_inputs() -> None:
    emb = FakeEmbedder(dimensions=32)
    [v1, v2] = await emb.embed_documents(["alpha", "beta"])
    assert v1 != v2


@pytest.mark.asyncio
async def test_fake_embedder_unit_norm() -> None:
    emb = FakeEmbedder(dimensions=128)
    [v] = await emb.embed_documents(["any text"])
    norm = math.sqrt(sum(x * x for x in v))
    assert math.isclose(norm, 1.0, abs_tol=1e-5)


def test_build_embedder_returns_fake_when_flag_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    get_settings.cache_clear()
    embedder = build_embedder()
    assert isinstance(embedder, FakeEmbedder)
    assert embedder.dimensions == get_settings().embedding_dimensions


def test_build_embedder_falls_back_when_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "false")
    monkeypatch.setenv("VOYAGE_API_KEY", "")
    get_settings.cache_clear()
    embedder = build_embedder()
    assert isinstance(embedder, FakeEmbedder)


def test_extractive_summary_prefers_abstract() -> None:
    doc = _doc(abstract="This is the abstract.", body="# header\nIntroduction body.")
    assert _extractive_summary(doc) == "This is the abstract."


def test_extractive_summary_falls_back_to_body() -> None:
    doc = _doc(abstract=None, body="Body text without an abstract.")
    assert _extractive_summary(doc) == "Body text without an abstract."


@pytest.mark.asyncio
async def test_summarize_uses_fallback_when_use_fake_summarizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "true")
    get_settings.cache_clear()
    doc = _doc(abstract="abs", body="body")
    assert await summarize(doc) == "abs"


@pytest.mark.asyncio
async def test_summarize_uses_fallback_when_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()
    doc = _doc(abstract="abs", body="body")
    assert await summarize(doc) == "abs"
