"""Value types for the retrieval layer.

``RetrievedChunk`` is the unit returned from every retriever. It carries
enough document context (title, source_id) for the synthesis stage to
render citations without an extra join, and a ``source`` tag that lets
observability traces show which retriever contributed each hit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from uuid import UUID

# Stage that produced a hit. ``hybrid`` and ``rerank`` are assigned by the
# orchestrator after fusion / reranking respectively.
RetrievalSource = Literal["bm25", "vector", "hybrid", "rerank"]


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A single chunk returned from a retriever."""

    chunk_id: UUID
    document_id: UUID
    source_id: str
    title: str
    content: str
    contextual_prefix: str
    score: float
    rank: int
    source: RetrievalSource

    def with_(
        self,
        *,
        score: float | None = None,
        rank: int | None = None,
        source: RetrievalSource | None = None,
    ) -> RetrievedChunk:
        """Return a copy with selected fields overridden."""
        return RetrievedChunk(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            source_id=self.source_id,
            title=self.title,
            content=self.content,
            contextual_prefix=self.contextual_prefix,
            score=score if score is not None else self.score,
            rank=rank if rank is not None else self.rank,
            source=source if source is not None else self.source,
        )


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Hybrid retrieval output with per-stage traces for observability."""

    query: str
    chunks: tuple[RetrievedChunk, ...]
    rewritten_query: str | None = None
    sub_queries: tuple[str, ...] = ()
    bm25_candidates: tuple[RetrievedChunk, ...] = ()
    vector_candidates: tuple[RetrievedChunk, ...] = ()
    fused_candidates: tuple[RetrievedChunk, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)
