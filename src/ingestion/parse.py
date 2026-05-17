"""PDF → markdown via pymupdf4llm, with light section extraction.

pymupdf4llm preserves heading levels via markdown `#`/`##`/`###`. We walk
the markdown linearly, tracking the current section-path stack so each
text slice carries its enclosing heading chain (used as part of the
contextual prefix at chunk time).
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

import pymupdf4llm

from src.ingestion.models import ParsedDocument, SectionSlice

if TYPE_CHECKING:
    from src.ingestion.models import RawDocument

log = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_MAX_HEADING_LEVEL = 4


def _parse_to_markdown(pdf_path: str) -> str:
    """Blocking pymupdf4llm call (no async API exists)."""
    result: str = pymupdf4llm.to_markdown(pdf_path, show_progress=False)
    return result


def split_into_sections(markdown: str) -> list[SectionSlice]:
    """Walk the markdown and emit one slice per stretch of body text.

    The slice's `section_path` is a `>`-joined trail of the enclosing
    headings, e.g. ``"Background > Related work"``.
    """
    slices: list[SectionSlice] = []
    stack: list[tuple[int, str]] = []  # (level, title) for active headings
    cursor = 0
    text = markdown

    for m in _HEADING_RE.finditer(text):
        body = text[cursor : m.start()].strip()
        if body:
            slices.append(SectionSlice(section_path=_render_path(stack), text=body))
        level = min(len(m.group(1)), _MAX_HEADING_LEVEL)
        title = m.group(2).strip()
        # Pop deeper-or-equal headings before pushing the new one
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        cursor = m.end()

    tail = text[cursor:].strip()
    if tail:
        slices.append(SectionSlice(section_path=_render_path(stack), text=tail))

    return slices


def _render_path(stack: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack)


async def parse_pdf(raw: RawDocument) -> ParsedDocument:
    """Run pymupdf4llm in a thread; return a ParsedDocument."""
    log.debug("parsing %s", raw.pdf_path.name)
    markdown = await asyncio.to_thread(_parse_to_markdown, str(raw.pdf_path))
    sections = tuple(split_into_sections(markdown))
    return ParsedDocument(meta=raw.meta, markdown=markdown, sections=sections)
