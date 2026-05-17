"""arxiv search + PDF downloader.

Uses the official `arxiv` python client for metadata and `httpx` for the
PDF transfer (the arxiv library's blocking downloader is single-threaded
and offers no rate-limiting hooks).

Downloads are idempotent: if the target file already exists and is
non-zero-length, the download is skipped.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC
from pathlib import Path
from typing import TYPE_CHECKING

import arxiv
import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.ingestion.models import PaperMeta, RawDocument

if TYPE_CHECKING:
    from collections.abc import Iterable

log = logging.getLogger(__name__)

ARXIV_CATEGORY = "cs.CL"
USER_AGENT = "production-rag-pipeline/0.1 (+https://github.com/vinay199129/production-rag-pipeline)"


def _normalize_arxiv_id(entry_id: str) -> str:
    """Return a stable, filesystem-safe arxiv id, e.g. '2401.12345v1'."""
    return entry_id.rsplit("/", 1)[-1]


def search_arxiv(
    *,
    category: str = ARXIV_CATEGORY,
    max_results: int = 500,
    query_extra: str | None = None,
) -> list[PaperMeta]:
    """Synchronously fetch metadata for the latest `max_results` papers in `category`.

    Runs blocking I/O — call from ``asyncio.to_thread`` in async contexts.
    """
    query = f"cat:{category}"
    if query_extra:
        query = f"{query} AND {query_extra}"
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)

    results: list[PaperMeta] = []
    for r in client.results(search):
        published = r.published.astimezone(UTC) if r.published else None
        results.append(
            PaperMeta(
                source_id=_normalize_arxiv_id(r.entry_id),
                title=r.title.strip(),
                authors=tuple(a.name for a in r.authors),
                abstract=(r.summary or "").strip() or None,
                url=r.entry_id,
                pdf_url=r.pdf_url,
                published_at=published,
                extra={"primary_category": r.primary_category or ""},
            )
        )
    log.info("arxiv search returned %d papers for category=%s", len(results), category)
    return results


async def search_arxiv_async(
    *,
    category: str = ARXIV_CATEGORY,
    max_results: int = 500,
    query_extra: str | None = None,
) -> list[PaperMeta]:
    """Async wrapper around :func:`search_arxiv` (runs in a worker thread)."""
    return await asyncio.to_thread(
        search_arxiv,
        category=category,
        max_results=max_results,
        query_extra=query_extra,
    )


async def _download_single(
    client: httpx.AsyncClient,
    meta: PaperMeta,
    dest_dir: Path,
) -> RawDocument | None:
    if not meta.pdf_url:
        log.warning("paper %s has no pdf_url — skipping", meta.source_id)
        return None
    target = dest_dir / f"{meta.source_id}.pdf"
    if target.exists() and target.stat().st_size > 0:
        log.debug("skip download — %s already present", target.name)
        return RawDocument(meta=meta, pdf_path=target)

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        reraise=True,
    ):
        with attempt:
            resp = await client.get(meta.pdf_url, follow_redirects=True, timeout=60.0)
            resp.raise_for_status()
            # Atomic write: temp then rename
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.replace(target)
            log.info("downloaded %s (%d bytes)", target.name, target.stat().st_size)
    return RawDocument(meta=meta, pdf_path=target)


async def download_pdfs(
    metas: Iterable[PaperMeta],
    dest_dir: Path,
    *,
    concurrency: int = 6,
    timeout_seconds: float = 60.0,
) -> list[RawDocument]:
    """Download PDFs for the given papers into ``dest_dir`` with bounded concurrency.

    Returns one RawDocument per successfully downloaded (or already-present) PDF.
    Failed downloads are logged and omitted from the result.
    """
    await asyncio.to_thread(dest_dir.mkdir, parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    out: list[RawDocument] = []
    limits = httpx.Limits(max_keepalive_connections=concurrency, max_connections=concurrency * 2)

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT}, limits=limits, timeout=timeout_seconds
    ) as client:

        async def _worker(meta: PaperMeta) -> None:
            async with sem:
                try:
                    result = await _download_single(client, meta, dest_dir)
                    if result is not None:
                        out.append(result)
                except Exception:
                    log.exception("failed to download %s", meta.source_id)

        async with asyncio.TaskGroup() as tg:
            for meta in metas:
                tg.create_task(_worker(meta))

    return out


def discover_local_pdfs(directory: Path) -> list[RawDocument]:
    """Treat every ``*.pdf`` under ``directory`` as a corpus document.

    Useful for tests and for users who want to ingest a local folder
    without going through arxiv.
    """
    directory = Path(directory)
    if not directory.exists():
        return []
    out: list[RawDocument] = []
    for pdf in sorted(directory.glob("**/*.pdf")):
        meta = PaperMeta(
            source_id=f"local:{pdf.stem}",
            title=pdf.stem.replace("_", " ").replace("-", " "),
        )
        out.append(RawDocument(meta=meta, pdf_path=pdf))
    return out
