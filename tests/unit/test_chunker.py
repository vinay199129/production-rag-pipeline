"""Unit tests for the contextual chunker."""

from __future__ import annotations

from src.ingestion.contextual_chunk import (
    build_contextual_prefix,
    chunk_document,
    chunk_text_for_embedding,
)
from src.ingestion.models import Chunk, PaperMeta, ParsedDocument, SectionSlice


def _doc(text: str, *, sections: tuple[SectionSlice, ...] = ()) -> ParsedDocument:
    return ParsedDocument(
        meta=PaperMeta(source_id="x", title="A paper about chunking", abstract="abc"),
        markdown=text,
        sections=sections,
    )


def test_chunker_emits_at_least_one_chunk_per_short_doc() -> None:
    doc = _doc("hello world " * 50)
    chunks = chunk_document(doc, summary="A short summary.", chunk_size=64, chunk_overlap=8)
    assert len(chunks) >= 1
    first = chunks[0]
    assert first.source_id == "x"
    assert first.chunk_index == 0
    assert first.token_count <= 64
    assert "Document: A paper about chunking" in first.contextual_prefix


def test_chunker_respects_overlap_and_advances() -> None:
    doc = _doc("token " * 1000)
    chunks = chunk_document(doc, summary="", chunk_size=100, chunk_overlap=20)
    # All chunks except possibly the last must hit the full window size.
    full = [c for c in chunks if c.token_count == 100]
    assert len(full) >= 2
    # Indices are dense and monotonic.
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunker_segments_by_section() -> None:
    sections = (
        SectionSlice(section_path="Intro", text="alpha " * 200),
        SectionSlice(section_path="Method", text="beta " * 200),
    )
    doc = _doc("ignored", sections=sections)
    chunks = chunk_document(doc, summary="s", chunk_size=80, chunk_overlap=10)
    intro = [c for c in chunks if c.section_path == "Intro"]
    method = [c for c in chunks if c.section_path == "Method"]
    assert intro and method
    assert all("Section: Intro" in c.contextual_prefix for c in intro)
    assert all("Section: Method" in c.contextual_prefix for c in method)


def test_chunker_handles_empty_input() -> None:
    doc = _doc("")
    chunks = chunk_document(doc, summary="s", chunk_size=64, chunk_overlap=8)
    assert chunks == []


def test_chunker_falls_back_to_markdown_when_no_sections() -> None:
    doc = _doc("hello " * 200)
    chunks = chunk_document(doc, summary="s", chunk_size=64, chunk_overlap=8)
    assert chunks
    assert all(c.section_path == "" for c in chunks)


def test_build_contextual_prefix_truncates_summary() -> None:
    long_summary = "x" * 1000
    prefix = build_contextual_prefix(title="T", summary=long_summary, section_path="S")
    assert "Document: T" in prefix
    assert "Section: S" in prefix
    summary_line = next(line for line in prefix.splitlines() if line.startswith("Summary:"))
    assert len(summary_line) < len(long_summary) + 20


def test_embed_text_concatenation() -> None:
    chunk = Chunk(
        source_id="s",
        chunk_index=0,
        content="body",
        contextual_prefix="Document: T",
        section_path="",
        token_count=1,
    )
    text = chunk_text_for_embedding(chunk)
    assert text.startswith("Document: T")
    assert text.endswith("body")
