"""Unit tests for src/synthesis/prompt.py."""

from __future__ import annotations

from uuid import uuid4

from src.retrieval.types import RetrievedChunk
from src.synthesis.prompt import SYSTEM_PROMPT, build_prompt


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


def test_build_prompt_numbers_chunks_from_one() -> None:
    chunks = [
        _chunk("attention", "Scaled dot-product attention works on Q, K, V."),
        _chunk("rag", "Retrieval-augmented generation grounds outputs in passages."),
    ]
    p = build_prompt("How does attention work?", chunks)

    assert p.system == SYSTEM_PROMPT
    assert "[1] Attention (local:attention)" in p.user
    assert "[2] Rag (local:rag)" in p.user
    assert "Scaled dot-product attention" in p.user
    assert "How does attention work?" in p.user
    assert p.valid_citation_ids == {1, 2}
    assert [c.index for c in p.citation_map] == [1, 2]
    assert p.citation_map[0].source_id == "local:attention"
    assert p.citation_map[1].title == "Rag"


def test_build_prompt_empty_chunks() -> None:
    p = build_prompt("anything", [])
    assert "(no sources)" in p.user
    assert p.valid_citation_ids == frozenset()
    assert p.citation_map == ()


def test_build_prompt_strips_whitespace_around_query() -> None:
    chunks = [_chunk("x", "body")]
    p = build_prompt("   what is X?   \n", chunks)
    assert "Question: what is X?" in p.user
