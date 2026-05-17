"""Unit tests for evals/seed_corpus.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.seed_corpus import SEED_DOCS, build_seed_pdfs


def test_seed_docs_have_distinct_filenames() -> None:
    names = [d.filename for d in SEED_DOCS]
    assert len(names) == len(set(names))
    assert all(n.endswith(".pdf") for n in names)


def test_seed_docs_have_nonempty_content() -> None:
    for d in SEED_DOCS:
        assert d.title.strip(), f"{d.filename} title empty"
        assert d.body.strip(), f"{d.filename} body empty"
        assert len(d.body) > 200, f"{d.filename} body too short for chunking"


def test_build_seed_pdfs_writes_expected_files(tmp_path: Path) -> None:
    out = tmp_path / "seed"
    written = build_seed_pdfs(out)

    assert [p.name for p in written] == [d.filename for d in SEED_DOCS]
    for p in written:
        assert p.exists(), f"{p} missing"
        assert p.stat().st_size > 0, f"{p} is empty"


def test_build_seed_pdfs_round_trips_through_pymupdf(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    out = tmp_path / "seed"
    paths = build_seed_pdfs(out)

    for spec, path in zip(SEED_DOCS, paths, strict=True):
        doc = fitz.open(path)
        try:
            text = "\n".join(page.get_text() for page in doc)
        finally:
            doc.close()
        # PyMuPDF's text extraction may reflow whitespace; assert the
        # discriminating keywords from each fixture survive the roundtrip.
        marker = spec.title.split()[0].lower()
        assert marker in text.lower(), f"{spec.filename} missing title marker"


def test_build_seed_pdfs_is_idempotent(tmp_path: Path) -> None:
    out = tmp_path / "seed"
    first = build_seed_pdfs(out)
    sizes_first = [p.stat().st_size for p in first]

    second = build_seed_pdfs(out)
    sizes_second = [p.stat().st_size for p in second]

    assert sizes_first == sizes_second
    assert first == second
