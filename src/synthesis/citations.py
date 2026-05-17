"""Citation extraction, validation, and post-processing.

Models love to hallucinate citation numbers — `[7]` when only 5 sources
were provided, or `[foo]` because the prompt happened to mention "foo".
This module is the one place that maps free-text citation markers back to
the numbered citation map produced by :mod:`src.synthesis.prompt`, and
strips anything that doesn't validate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from src.synthesis.prompt import CitationRef


# Matches a single bracketed citation group like ``[1]``, ``[1, 2]``,
# ``[10, 11, 12]``. Whitespace inside the brackets is tolerated.
_CITATION_GROUP_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")


@dataclass(frozen=True, slots=True)
class Citation:
    """A validated citation paired with the chunk it refers to."""

    index: int
    chunk_id: str
    source_id: str
    title: str


def extract_citation_ids(text: str) -> list[int]:
    """Return every cited integer in ``text`` in encounter order.

    ``"foo [1] bar [2, 3] [1]"`` → ``[1, 2, 3, 1]``. Duplicates are
    preserved so callers can audit how often each source was referenced;
    use ``set(...)`` if you only want uniqueness.
    """
    out: list[int] = []
    for match in _CITATION_GROUP_RE.finditer(text):
        for raw in match.group(1).split(","):
            out.append(int(raw.strip()))
    return out


def strip_invalid_citations(text: str, valid_ids: Iterable[int]) -> str:
    """Rewrite ``text`` so every bracket only contains valid citation ids.

    - Groups with at least one valid id are reduced to the valid ids (the
      surviving order is preserved): ``[1, 7, 2]`` with valid ``{1, 2}`` →
      ``[1, 2]``.
    - Groups with no valid ids are removed entirely, along with any single
      space immediately preceding them, e.g. ``"foo [7] bar"`` → ``"foo bar"``.
    """
    valid_set = frozenset(valid_ids)

    def _replace(match: re.Match[str]) -> str:
        ids = [int(x.strip()) for x in match.group(1).split(",")]
        kept = [i for i in ids if i in valid_set]
        if not kept:
            return "\x00DROP\x00"
        return "[" + ", ".join(str(i) for i in kept) + "]"

    rewritten = _CITATION_GROUP_RE.sub(_replace, text)
    if "\x00DROP\x00" in rewritten:
        # Collapse the sentinel and any adjacent whitespace into a single
        # space, dedupe runs of spaces created elsewhere, and trim spaces
        # that were introduced at either edge of the string.
        rewritten = re.sub(r"\s*\x00DROP\x00\s*", " ", rewritten)
        rewritten = re.sub(r"[ \t]{2,}", " ", rewritten)
        rewritten = rewritten.strip(" \t")
    return rewritten


def used_citations(
    text: str,
    citation_map: Sequence[CitationRef],
) -> list[Citation]:
    """Return the validated citations that actually appear in ``text``.

    Output is sorted by citation index and de-duplicated. Citations in the
    map that the answer never references are dropped — the synthesizer
    should only surface sources the user can verify in the text.
    """
    cited_ids = set(extract_citation_ids(text))
    by_index = {ref.index: ref for ref in citation_map}
    out: list[Citation] = []
    for idx in sorted(cited_ids):
        ref = by_index.get(idx)
        if ref is None:
            continue
        out.append(
            Citation(
                index=ref.index,
                chunk_id=ref.chunk_id,
                source_id=ref.source_id,
                title=ref.title,
            )
        )
    return out
