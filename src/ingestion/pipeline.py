"""End-to-end ingestion orchestration + Typer CLI.

Concurrency model
-----------------

Per-document fan-out under a bounded semaphore. Each task does:

    parse → summarise → chunk → embed → persist

Embedding batching is left to the embedder (Voyage 3 batches of 64 by
default). For a 500-paper / ~25k-chunk corpus this strikes a good balance
between throughput and memory while keeping the failure blast-radius to
one document.

CLI
---

::

    rag-ingest run --from-arxiv --max-docs 50
    rag-ingest run --from-dir tests/fixtures/pdfs --fake-embeddings
    rag-ingest status
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from src.ingestion.contextual_chunk import chunk_document, chunk_text_for_embedding
from src.ingestion.download_corpus import (
    discover_local_pdfs,
    download_pdfs,
    search_arxiv_async,
)
from src.ingestion.embed import Embedder, build_embedder
from src.ingestion.models import EmbeddedChunk, IngestionResult
from src.ingestion.parse import parse_pdf
from src.ingestion.persist import (
    finish_ingestion_run,
    list_recent_runs,
    replace_chunks,
    start_ingestion_run,
    update_run_progress,
    upsert_document,
)
from src.ingestion.summarize import summarize
from src.settings import get_settings
from src.storage.db import close_pool, get_pool
from src.storage.migrations import apply_pending

if TYPE_CHECKING:
    from collections.abc import Callable

    import asyncpg

    from src.ingestion.models import RawDocument

log = logging.getLogger(__name__)
console = Console()

app = typer.Typer(
    add_completion=False,
    help="Offline ingestion pipeline for the RAG corpus.",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# Single-document worker
# ---------------------------------------------------------------------------


async def _process_one(
    raw: RawDocument,
    embedder: Embedder,
    pool: asyncpg.Pool,
) -> int:
    """Parse → summarise → chunk → embed → persist a single document.

    Returns the number of chunks written.
    """
    parsed = await parse_pdf(raw)
    summary = await summarize(parsed)
    chunks = chunk_document(parsed, summary=summary)
    if not chunks:
        log.warning("no chunks produced for %s — skipping", raw.meta.source_id)
        return 0

    embed_inputs = [chunk_text_for_embedding(c) for c in chunks]
    vectors = await embedder.embed_documents(embed_inputs)
    if len(vectors) != len(chunks):
        msg = (
            f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks "
            f"(source_id={raw.meta.source_id})"
        )
        raise RuntimeError(msg)

    embedded = [EmbeddedChunk(chunk=c, embedding=v) for c, v in zip(chunks, vectors, strict=True)]
    total_tokens = sum(c.token_count for c in chunks)

    doc_id = await upsert_document(
        pool,
        raw.meta,
        summary=summary,
        token_count=total_tokens,
    )
    return await replace_chunks(pool, doc_id, embedded)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def ingest(
    raws: list[RawDocument],
    *,
    corpus_name: str,
    concurrency: int,
    progress_cb: Callable[[int, int], None] | None = None,
) -> IngestionResult:
    """Run the full ingestion pipeline against an already-downloaded corpus."""
    pool = await get_pool()
    embedder = build_embedder()
    log.info(
        "starting ingestion: corpus=%s docs=%d embedder=%s concurrency=%d",
        corpus_name,
        len(raws),
        embedder.model,
        concurrency,
    )

    run_id = await start_ingestion_run(pool, corpus_name=corpus_name, docs_total=len(raws))
    sem = asyncio.Semaphore(concurrency)
    docs_done = 0
    chunks_written = 0
    errors: list[str] = []
    start = time.perf_counter()
    lock = asyncio.Lock()

    async def _worker(raw: RawDocument) -> None:
        nonlocal docs_done, chunks_written
        async with sem:
            try:
                n = await _process_one(raw, embedder, pool)
            except Exception as exc:
                log.exception("ingestion failed for %s", raw.meta.source_id)
                async with lock:
                    errors.append(f"{raw.meta.source_id}: {exc}")
                    docs_done += 1
                    if progress_cb:
                        progress_cb(docs_done, chunks_written)
                    await update_run_progress(
                        pool, run_id, docs_done=docs_done, chunks_written=chunks_written
                    )
                return
            async with lock:
                docs_done += 1
                chunks_written += n
                if progress_cb:
                    progress_cb(docs_done, chunks_written)
                await update_run_progress(
                    pool, run_id, docs_done=docs_done, chunks_written=chunks_written
                )

    status = "succeeded"
    error_str: str | None = None
    try:
        async with asyncio.TaskGroup() as tg:
            for raw in raws:
                tg.create_task(_worker(raw))
    except* Exception as eg:  # pragma: no cover — TaskGroup wraps everything
        status = "failed"
        error_str = "; ".join(str(e) for e in eg.exceptions)[:2000]

    if errors and status == "succeeded":
        # A worker swallowed an error per-doc — report partial success but mark
        # the run as failed for visibility. We can soften this later if needed.
        status = "failed"
        error_str = "; ".join(errors)[:2000]

    await finish_ingestion_run(
        pool,
        run_id,
        status=status,
        docs_done=docs_done,
        chunks_written=chunks_written,
        error=error_str,
    )

    duration = time.perf_counter() - start
    log.info(
        "ingestion finished in %.2fs: docs_done=%d chunks_written=%d status=%s",
        duration,
        docs_done,
        chunks_written,
        status,
    )
    return IngestionResult(
        run_id=str(run_id),
        docs_total=len(raws),
        docs_done=docs_done,
        chunks_written=chunks_written,
        duration_seconds=duration,
        errors=tuple(errors),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _set_env_override(name: str, value: str) -> None:
    """Set an environment variable + bust the settings cache."""
    os.environ[name] = value
    get_settings.cache_clear()


async def _gather_corpus(
    *,
    from_arxiv: bool,
    from_dir: Path | None,
    max_docs: int | None,
    download_dir: Path,
) -> list[RawDocument]:
    if from_dir is not None:
        raws = discover_local_pdfs(from_dir)
        if max_docs:
            raws = raws[:max_docs]
        console.print(f"[dim]Discovered {len(raws)} local PDFs in {from_dir}[/dim]")
        return raws

    if from_arxiv:
        settings = get_settings()
        cap = max_docs or settings.corpus_max_docs
        console.print(f"[dim]Searching arxiv ({settings.corpus_name}, max={cap})…[/dim]")
        metas = await search_arxiv_async(category="cs.CL", max_results=cap)
        console.print(f"[dim]Downloading {len(metas)} PDFs to {download_dir}…[/dim]")
        return await download_pdfs(metas, download_dir, concurrency=6)

    msg = "must specify either --from-arxiv or --from-dir"
    raise typer.BadParameter(msg)


@app.command("run")
def cli_run(
    from_arxiv: bool = typer.Option(False, "--from-arxiv", help="Pull latest cs.CL papers."),
    from_dir: Path | None = typer.Option(
        None, "--from-dir", help="Ingest every PDF under this directory."
    ),
    max_docs: int | None = typer.Option(None, "--max-docs", help="Cap the number of documents."),
    download_dir: Path | None = typer.Option(
        None, "--download-dir", help="Where to cache downloaded PDFs. Defaults to settings."
    ),
    fake_embeddings: bool = typer.Option(
        False, "--fake-embeddings", help="Use deterministic in-process embedder."
    ),
    fake_summarizer: bool = typer.Option(
        False, "--fake-summarizer", help="Skip LLM summaries — use the extractive fallback."
    ),
    concurrency: int | None = typer.Option(None, "--concurrency", help="Per-document parallelism."),
    skip_migrations: bool = typer.Option(
        False, "--skip-migrations", help="Don't auto-apply migrations before running."
    ),
) -> None:
    """Run the ingestion pipeline."""
    if fake_embeddings:
        _set_env_override("USE_FAKE_EMBEDDINGS", "true")
    if fake_summarizer:
        _set_env_override("USE_FAKE_SUMMARIZER", "true")

    settings = get_settings()
    dl_dir = download_dir or Path(settings.corpus_download_dir)
    conc = concurrency or settings.ingestion_concurrency

    async def _main() -> IngestionResult:
        try:
            if not skip_migrations:
                await apply_pending()
            raws = await _gather_corpus(
                from_arxiv=from_arxiv,
                from_dir=from_dir,
                max_docs=max_docs,
                download_dir=dl_dir,
            )
            if not raws:
                console.print("[yellow]No documents to ingest.[/yellow]")
                return IngestionResult(
                    run_id="-",
                    docs_total=0,
                    docs_done=0,
                    chunks_written=0,
                    duration_seconds=0.0,
                )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("• {task.fields[chunks]} chunks"),
                TimeElapsedColumn(),
                console=console,
            ) as prog:
                task = prog.add_task("Ingesting", total=len(raws), chunks=0)

                def _cb(done: int, written: int) -> None:
                    prog.update(task, completed=done, chunks=written)

                return await ingest(
                    raws,
                    corpus_name=settings.corpus_name,
                    concurrency=conc,
                    progress_cb=_cb,
                )
        finally:
            await close_pool()

    result = asyncio.run(_main())

    table = Table(title="Ingestion summary", show_header=False)
    table.add_row("Run ID", str(result.run_id))
    table.add_row("Documents", f"{result.docs_done} / {result.docs_total}")
    table.add_row("Chunks written", str(result.chunks_written))
    table.add_row("Duration", f"{result.duration_seconds:.2f}s")
    if result.errors:
        table.add_row("Errors", f"{len(result.errors)} (first: {result.errors[0]})")
    console.print(table)

    if result.errors:
        raise typer.Exit(code=1)


@app.command("status")
def cli_status(limit: int = typer.Option(10, "--limit")) -> None:
    """Print the most recent ingestion runs."""

    async def _main() -> list[dict[str, object]]:
        try:
            pool = await get_pool()
            return await list_recent_runs(pool, limit=limit)
        finally:
            await close_pool()

    runs = asyncio.run(_main())
    if not runs:
        console.print("[dim]No ingestion runs recorded yet.[/dim]")
        return

    table = Table(title="Recent ingestion runs")
    table.add_column("Started", overflow="fold")
    table.add_column("Status")
    table.add_column("Docs", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Corpus")
    table.add_column("Run ID", overflow="fold")
    for r in runs:
        started_at = r["started_at"]
        if isinstance(started_at, datetime):
            started = started_at.isoformat(timespec="seconds")
        else:
            started = "-"
        docs = f"{r['docs_done']}/{r['docs_total'] or '?'}"
        table.add_row(
            started,
            str(r["status"]),
            docs,
            str(r["chunks_written"]),
            str(r["corpus_name"]),
            str(r["id"]),
        )
    console.print(table)


if __name__ == "__main__":
    app()
