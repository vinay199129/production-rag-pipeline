"""Answer prompt builder with numbered citation markers.

The synthesizer is instructed to cite every claim with bracketed integers
that refer to the *position* of the chunk in the retrieved set (1-indexed).
We keep the prompt deterministic and free of any chunk metadata that the
model could leak (uuids, ranks, scores) — only the public title /
source_id and the chunk content go in.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.retrieval.types import RetrievedChunk


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an expert research assistant for academic NLP and computational
    linguistics papers. Answer the user's question using ONLY the numbered
    sources provided below.

    Rules:
    - Cite every factual claim with bracketed source numbers, e.g. [1] or
      [2, 3]. Group multiple sources in a single bracket.
    - Never invent a citation. Only cite numbers that appear in the Sources
      section.
    - If the sources do not contain enough information to answer, say so
      plainly. Do not speculate.
    - Be concise. Prefer 1-4 short paragraphs over long prose.
    - Do not include a "Sources" or "References" section at the end — the UI
      renders citations separately from the bracketed markers in your answer.
    """
).strip()


@dataclass(frozen=True, slots=True)
class CitationRef:
    """A single entry in the numbered citation map shown to the model."""

    index: int
    chunk_id: str
    source_id: str
    title: str


@dataclass(frozen=True, slots=True)
class Prompt:
    """Rendered prompt ready for the chat completion call."""

    system: str
    user: str
    citation_map: tuple[CitationRef, ...]

    @property
    def valid_citation_ids(self) -> frozenset[int]:
        """The set of citation indices the model is allowed to use."""
        return frozenset(c.index for c in self.citation_map)


def build_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> Prompt:
    """Render the system + user prompt for ``query`` with numbered chunks.

    Chunks are numbered 1..N in input order — the caller is expected to pass
    them in the desired display / fusion order (typically the reranked top-N).
    """
    citation_map: list[CitationRef] = []
    source_blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        citation_map.append(
            CitationRef(
                index=i,
                chunk_id=str(chunk.chunk_id),
                source_id=chunk.source_id,
                title=chunk.title,
            )
        )
        header = f"[{i}] {chunk.title} ({chunk.source_id})"
        body = (chunk.content or "").strip()
        source_blocks.append(f"{header}\n{body}")

    sources_section = "\n\n".join(source_blocks) if source_blocks else "(no sources)"
    user = (
        textwrap.dedent(
            """
        Sources:
        {sources}

        Question: {question}

        Answer (cite sources inline as [N], e.g. [1] or [2, 3]):
        """
        )
        .strip()
        .format(sources=sources_section, question=query.strip())
    )

    return Prompt(
        system=SYSTEM_PROMPT,
        user=user,
        citation_map=tuple(citation_map),
    )
