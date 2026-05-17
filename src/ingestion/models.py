"""In-process data models for the ingestion pipeline.

Plain frozen dataclasses (not Pydantic) — these flow between async stages
and do not need validation per-instance. Pydantic is reserved for boundaries
(HTTP request/response, settings).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class PaperMeta:
    """Metadata returned by the arxiv search step (pre-download)."""

    source_id: str
    title: str
    authors: tuple[str, ...] = ()
    abstract: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    published_at: datetime | None = None
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RawDocument:
    """A downloaded PDF on local disk."""

    meta: PaperMeta
    pdf_path: Path


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """A document parsed to markdown, with section paths preserved."""

    meta: PaperMeta
    markdown: str
    sections: tuple[SectionSlice, ...] = ()


@dataclass(frozen=True, slots=True)
class SectionSlice:
    """A contiguous text slice tagged with its section heading path."""

    section_path: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A pre-embedding chunk with its contextual prefix."""

    source_id: str
    chunk_index: int
    content: str
    contextual_prefix: str
    section_path: str
    token_count: int


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """A chunk with its dense embedding attached."""

    chunk: Chunk
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """High-level summary of an ingestion run."""

    run_id: str
    docs_total: int
    docs_done: int
    chunks_written: int
    duration_seconds: float
    errors: tuple[str, ...] = ()
