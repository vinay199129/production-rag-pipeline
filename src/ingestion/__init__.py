"""Offline ingestion pipeline: download → parse → contextual chunk → embed → index."""

from src.ingestion.models import (
    Chunk,
    EmbeddedChunk,
    IngestionResult,
    PaperMeta,
    ParsedDocument,
)

__all__ = [
    "Chunk",
    "EmbeddedChunk",
    "IngestionResult",
    "PaperMeta",
    "ParsedDocument",
]
