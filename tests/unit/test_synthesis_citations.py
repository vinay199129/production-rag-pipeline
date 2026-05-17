"""Unit tests for src/synthesis/citations.py."""

from __future__ import annotations

from src.synthesis.citations import (
    extract_citation_ids,
    strip_invalid_citations,
    used_citations,
)
from src.synthesis.prompt import CitationRef


def test_extract_simple_and_grouped_citations() -> None:
    assert extract_citation_ids("foo [1] bar [2, 3] baz [1]") == [1, 2, 3, 1]


def test_extract_tolerates_whitespace_inside_brackets() -> None:
    assert extract_citation_ids("first [ 4 ,  5 ] second [ 6 ]") == [4, 5, 6]


def test_extract_no_citations_returns_empty() -> None:
    assert extract_citation_ids("nothing here, just prose.") == []


def test_strip_drops_invalid_ids_in_mixed_group() -> None:
    out = strip_invalid_citations("see [1, 7, 2] for details", {1, 2})
    assert out == "see [1, 2] for details"


def test_strip_removes_group_with_no_valid_ids_and_preceding_space() -> None:
    out = strip_invalid_citations("foo [9] bar", {1, 2})
    assert out == "foo bar"


def test_strip_handles_group_at_start_of_text() -> None:
    out = strip_invalid_citations("[9] foo", {1})
    assert out == "foo"


def test_strip_preserves_valid_brackets_untouched() -> None:
    out = strip_invalid_citations("a [1] b [2, 3] c", {1, 2, 3})
    assert out == "a [1] b [2, 3] c"


def test_used_citations_dedupes_and_sorts() -> None:
    refs = [
        CitationRef(index=1, chunk_id="c1", source_id="s1", title="T1"),
        CitationRef(index=2, chunk_id="c2", source_id="s2", title="T2"),
        CitationRef(index=3, chunk_id="c3", source_id="s3", title="T3"),
    ]
    text = "foo [2] bar [1, 2] baz [3]"
    cites = used_citations(text, refs)
    assert [c.index for c in cites] == [1, 2, 3]
    assert cites[0].chunk_id == "c1"
    assert cites[1].source_id == "s2"


def test_used_citations_ignores_unknown_indices() -> None:
    refs = [CitationRef(index=1, chunk_id="c1", source_id="s1", title="T1")]
    text = "foo [1] bar [7]"
    cites = used_citations(text, refs)
    assert [c.index for c in cites] == [1]


def test_used_citations_skips_unreferenced_sources() -> None:
    refs = [
        CitationRef(index=1, chunk_id="c1", source_id="s1", title="T1"),
        CitationRef(index=2, chunk_id="c2", source_id="s2", title="T2"),
    ]
    cites = used_citations("only cites [1]", refs)
    assert [c.index for c in cites] == [1]
