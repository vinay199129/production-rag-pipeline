"""Unit tests for the RRF fusion function."""

from __future__ import annotations

from uuid import uuid4

from src.retrieval.hybrid import rrf_fuse
from src.retrieval.types import RetrievalSource, RetrievedChunk


def _chunk(
    name: str, rank: int, score: float = 0.0, source: RetrievalSource = "bm25"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        source_id=name,
        title=name,
        content=f"content for {name}",
        contextual_prefix="",
        score=score,
        rank=rank,
        source=source,
    )


def _make(*names: str, source: RetrievalSource = "bm25") -> list[RetrievedChunk]:
    return [_chunk(name, i, source=source) for i, name in enumerate(names)]


def test_rrf_single_list_preserves_order() -> None:
    a = _chunk("a", 0)
    b = _chunk("b", 1)
    c = _chunk("c", 2)
    fused = rrf_fuse([[a, b, c]], k=60)
    assert [f.chunk_id for f in fused] == [a.chunk_id, b.chunk_id, c.chunk_id]
    assert all(f.source == "hybrid" for f in fused)
    # ranks renumbered 0..N
    assert [f.rank for f in fused] == [0, 1, 2]


def test_rrf_known_example() -> None:
    """Manually computed RRF: items shared across lists rank highest."""
    a = _chunk("a", 0)  # appears at rank 0 in both lists
    b = _chunk("b", 1)
    c = _chunk("c", 2)
    list1 = [a, b, c]
    # Build a second list that includes `a` at rank 0 too but other items differ
    a2 = a  # same chunk_id
    d = _chunk("d", 1)
    e = _chunk("e", 2)
    list2 = [a2, d, e]

    fused = rrf_fuse([list1, list2], k=60)
    assert fused[0].chunk_id == a.chunk_id
    # a's score = 1/61 + 1/61 ≈ 0.0328
    assert fused[0].score > fused[1].score


def test_rrf_deduplicates_by_chunk_id() -> None:
    a = _chunk("a", 0)
    list1 = [a]
    list2 = [a]
    fused = rrf_fuse([list1, list2], k=60)
    assert len(fused) == 1
    # Score is the sum across lists.
    assert fused[0].score == 2 / (60 + 1)


def test_rrf_top_k_truncation() -> None:
    chunks = _make("a", "b", "c", "d", "e")
    fused = rrf_fuse([chunks], k=60, top_k=3)
    assert len(fused) == 3


def test_rrf_empty_input() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[]]) == []


def test_rrf_combines_bm25_and_vector_signal() -> None:
    # Item `a` only in BM25 list (rank 0), item `b` only in vector (rank 0).
    # Both should tie; tie-break by chunk_id (stable, but both are first eligible).
    a = _chunk("a", 0, source="bm25")
    b = _chunk("b", 0, source="vector")
    bm25 = [a]
    vector = [b]
    fused = rrf_fuse([bm25, vector], k=60)
    assert len(fused) == 2
    assert fused[0].score == fused[1].score
