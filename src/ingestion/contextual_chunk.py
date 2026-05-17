"""Contextual chunking.

We approximate the spirit of the Anthropic *contextual retrieval* pattern
without paying per-chunk LLM costs: every chunk is prefixed with a fixed
structured context (paper title, doc-level summary, section path). The
embedding model sees this prefix; BM25 sees it via the GENERATED tsvector
column with weight A applied at the schema level.

The full per-chunk LLM contextualisation (one Anthropic call per chunk,
relying on prompt caching) is left as a strategy interface to be wired
into Phase 9.3 if cost allows.

Token counting is done with tiktoken's ``cl100k_base`` encoder. This is a
reasonable proxy for Voyage 3 and is good enough for slicing decisions.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import tiktoken

from src.ingestion.models import Chunk, SectionSlice
from src.settings import get_settings

if TYPE_CHECKING:
    from src.ingestion.models import ParsedDocument

log = logging.getLogger(__name__)

_ENCODER = tiktoken.get_encoding("cl100k_base")
_SUMMARY_CAP_CHARS = 320


def _encode(text: str) -> list[int]:
    return _ENCODER.encode(text, disallowed_special=())


def _decode(tokens: list[int]) -> str:
    return _ENCODER.decode(tokens)


def build_contextual_prefix(
    *,
    title: str,
    summary: str,
    section_path: str,
) -> str:
    """Format the per-chunk contextual prefix.

    Kept short (~60 tokens) so it doesn't dominate the chunk budget. The
    fields are positional and meaningful enough that the embedding model
    learns to weight them.
    """
    parts = [f"Document: {title.strip()}"]
    sm = summary.strip()
    if sm:
        parts.append(f"Summary: {sm[:_SUMMARY_CAP_CHARS]}")
    sp = section_path.strip()
    if sp:
        parts.append(f"Section: {sp}")
    return "\n".join(parts)


def _slice_section(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int]]:
    """Token-based sliding window over a single section's text.

    Returns ``[(chunk_text, token_count), ...]``. The window is sized in
    *body* tokens (excluding any prefix the caller may add).
    """
    if chunk_size <= 0:
        msg = "chunk_size must be > 0"
        raise ValueError(msg)
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        msg = "chunk_overlap must satisfy 0 <= overlap < chunk_size"
        raise ValueError(msg)

    tokens = _encode(text)
    if not tokens:
        return []

    step = chunk_size - chunk_overlap
    out: list[tuple[str, int]] = []
    i = 0
    while i < len(tokens):
        window = tokens[i : i + chunk_size]
        out.append((_decode(window), len(window)))
        if i + chunk_size >= len(tokens):
            break
        i += step
    return out


def chunk_document(
    doc: ParsedDocument,
    *,
    summary: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split ``doc`` into contextual chunks ready for embedding."""
    settings = get_settings()
    csize = chunk_size if chunk_size is not None else settings.chunk_size_tokens
    coverlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap_tokens

    chunks: list[Chunk] = []
    idx = 0
    sections = doc.sections or (SectionSlice(section_path="", text=doc.markdown),)

    for section in sections:
        prefix = build_contextual_prefix(
            title=doc.meta.title,
            summary=summary,
            section_path=section.section_path,
        )
        for body, token_count in _slice_section(
            section.text, chunk_size=csize, chunk_overlap=coverlap
        ):
            chunks.append(
                Chunk(
                    source_id=doc.meta.source_id,
                    chunk_index=idx,
                    content=body,
                    contextual_prefix=prefix,
                    section_path=section.section_path,
                    token_count=token_count,
                )
            )
            idx += 1

    log.debug("chunked %s into %d chunks", doc.meta.source_id, len(chunks))
    return chunks


def chunk_text_for_embedding(chunk: Chunk) -> str:
    """Concatenate the contextual prefix and body for the embedding call."""
    if not chunk.contextual_prefix:
        return chunk.content
    return f"{chunk.contextual_prefix}\n\n{chunk.content}"
