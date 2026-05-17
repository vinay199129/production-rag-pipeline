"""End-to-end synthesis integration test.

Seeds a few synthetic PDFs through the real ingestion pipeline, runs
``hybrid_retrieve`` against Postgres, then drives ``stream_answer`` with
the fake synthesizer and asserts the emitted SSE-style events round-trip
to a valid, cited answer.

Run with::

    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost RUN_INTEGRATION=1 \\
        uv run pytest tests/integration/test_synthesis.py -m integration -q
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from src.ingestion.download_corpus import discover_local_pdfs
from src.ingestion.pipeline import ingest
from src.retrieval.pipeline import hybrid_retrieve
from src.settings import get_settings
from src.storage import db as db_mod
from src.storage.migrations import apply_pending
from src.synthesis.stream import CitationEvent, DoneEvent, TokenEvent, stream_answer

pytestmark = pytest.mark.integration


def _services_available() -> bool:
    return os.environ.get("RUN_INTEGRATION") == "1"


pytest_skip = pytest.mark.skipif(
    not _services_available(),
    reason="set RUN_INTEGRATION=1 with docker compose services up to run",
)


def _write_pdf(path: Path, title: str, body: str) -> None:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    text = (
        f"{title}\n\n"
        f"Abstract\n\nWe present {title.lower()}.\n\n"
        f"Introduction\n\n{body}\n\n"
        f"Conclusion\n\nWe demonstrate that {title.lower()} works.\n"
    )
    rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
    page.insert_textbox(rect, text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def fixture_pdfs(tmp_path: Path) -> Path:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    _write_pdf(
        pdf_dir / "attention.pdf",
        "Attention Mechanisms",
        "Scaled dot-product attention enables transformers to model long-range "
        "dependencies in sequences. " * 6,
    )
    _write_pdf(
        pdf_dir / "retrieval.pdf",
        "Retrieval Augmented Generation",
        "Retrieval augmented generation combines BM25 lexical search with dense "
        "vector embeddings and a reranker to ground LLM outputs in citations. " * 6,
    )
    return pdf_dir


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("USE_FAKE_SUMMARIZER", "true")
    monkeypatch.setenv("USE_FAKE_REWRITER", "true")
    monkeypatch.setenv("USE_FAKE_RERANKER", "true")
    monkeypatch.setenv("USE_FAKE_SYNTHESIZER", "true")
    get_settings.cache_clear()


@pytest.fixture
async def _seeded_db(fixture_pdfs: Path):
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    raws = discover_local_pdfs(fixture_pdfs)
    await ingest(raws, corpus_name="synthesis-fixtures", concurrency=2)
    yield
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")
    await db_mod.close_pool()


@pytest_skip
async def test_stream_answer_end_to_end_emits_valid_citations(
    _seeded_db: None,
) -> None:
    result = await hybrid_retrieve(
        "scaled dot-product attention in transformers",
        top_k=3,
    )
    assert result.chunks, "retrieval returned no chunks — fixture seeding broken"

    events = [e async for e in stream_answer(result.query, list(result.chunks))]
    tokens = [e for e in events if isinstance(e, TokenEvent)]
    citations = [e for e in events if isinstance(e, CitationEvent)]
    done = [e for e in events if isinstance(e, DoneEvent)]

    assert tokens, "expected token events"
    assert len(done) == 1
    final = done[0]

    # The streamed text equals the concatenation of the token events.
    assert "".join(t.text for t in tokens) == final.answer

    # The fake synthesizer cites every chunk it was given, in order.
    expected_indices = list(range(1, len(result.chunks) + 1))
    assert [c.index for c in citations] == expected_indices
    assert tuple(c.index for c in final.citations) == tuple(expected_indices)

    # Each citation maps back to a real retrieved chunk.
    retrieved_source_ids = {c.source_id for c in result.chunks}
    for citation in citations:
        assert citation.source_id in retrieved_source_ids
        # chunk_id is a UUID string
        assert len(citation.chunk_id) == 36

    # Hallucinated citations would never survive — sanity check that the
    # cleaned answer only contains markers within the valid id range.
    import re

    cited_in_text = {int(x) for x in re.findall(r"\[(\d+)\]", final.answer)}
    assert cited_in_text <= set(expected_indices)
