"""Unit tests for arxiv id normalisation and local PDF discovery."""

from __future__ import annotations

from pathlib import Path

from src.ingestion.download_corpus import _normalize_arxiv_id, discover_local_pdfs


def test_normalize_arxiv_id_strips_url_prefix() -> None:
    assert _normalize_arxiv_id("http://arxiv.org/abs/2401.12345v1") == "2401.12345v1"
    assert _normalize_arxiv_id("https://arxiv.org/abs/cs.CL/0301012") == "0301012"
    assert _normalize_arxiv_id("2401.12345") == "2401.12345"


def test_discover_local_pdfs_returns_sorted_documents(tmp_path: Path) -> None:
    (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4 b")
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 a")
    (tmp_path / "ignored.txt").write_text("not a pdf")

    out = discover_local_pdfs(tmp_path)
    assert [d.pdf_path.name for d in out] == ["a.pdf", "b.pdf"]
    assert out[0].meta.source_id == "local:a"


def test_discover_local_pdfs_handles_missing_directory(tmp_path: Path) -> None:
    assert discover_local_pdfs(tmp_path / "does-not-exist") == []
