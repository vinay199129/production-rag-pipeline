"""CI helper: seed deterministic corpus, run eval, write a snapshot.

This script is the bridge between the CI workflow and the eval suite.
It:

1. Sets the fake-everything env so no external LLM/embedding APIs are touched.
2. Applies pending migrations against the configured Postgres.
3. Wipes any leftover ``local:%`` documents from prior runs.
4. Writes the seed PDFs from :mod:`evals.seed_corpus` to a temp dir.
5. Ingests them through the real pipeline.
6. Runs :func:`evals.run_eval.run_eval` against ``evals/ci_questions.jsonl``.
7. Saves the resulting snapshot to ``--out``.

It's intentionally side-effect heavy (DB writes) so do not run it
outside CI or an ephemeral local stack.

Usage::

    uv run python -m scripts.ci_seed_and_eval --out evals/baselines/ci-snapshot.json
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path

import typer

log = logging.getLogger("ci_seed_and_eval")
app = typer.Typer(add_completion=False, help="Seed corpus + run eval for CI.")


def _force_fake_env() -> None:
    os.environ["API_KEY"] = os.environ.get("API_KEY", "ci-eval-key")
    os.environ["USE_FAKE_EMBEDDINGS"] = "true"
    os.environ["USE_FAKE_SUMMARIZER"] = "true"
    os.environ["USE_FAKE_REWRITER"] = "true"
    os.environ["USE_FAKE_RERANKER"] = "true"
    os.environ["USE_FAKE_SYNTHESIZER"] = "true"
    os.environ["USE_FAKE_RAGAS"] = "true"
    os.environ["ANSWER_CACHE_ENABLED"] = "false"
    os.environ["OBSERVABILITY_ENABLED"] = "false"
    os.environ["RATE_LIMIT_PER_MINUTE"] = "1000"


async def _seed_and_run(out_path: Path, dataset: Path) -> None:
    from evals.models import save_snapshot
    from evals.run_eval import run_eval
    from evals.seed_corpus import build_seed_pdfs
    from src.ingestion.download_corpus import discover_local_pdfs
    from src.ingestion.pipeline import ingest
    from src.settings import get_settings
    from src.storage import db as db_mod
    from src.storage.migrations import apply_pending

    get_settings.cache_clear()
    await apply_pending()
    pool = await db_mod.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_id LIKE 'local:%'")

    with tempfile.TemporaryDirectory(prefix="ci-seed-") as tmp:
        pdf_dir = Path(tmp)
        paths = build_seed_pdfs(pdf_dir)
        log.info("built %d seed PDFs in %s", len(paths), pdf_dir)
        raws = discover_local_pdfs(pdf_dir)
        result = await ingest(raws, corpus_name="ci-eval-corpus", concurrency=2)
        log.info(
            "ingested: docs_done=%d chunks_written=%d errors=%s",
            result.docs_done,
            result.chunks_written,
            list(result.errors),
        )
        if result.docs_done == 0:
            msg = "ingestion produced 0 documents; aborting eval"
            raise RuntimeError(msg)

        snapshot = await run_eval(
            dataset,
            api_key=os.environ["API_KEY"],
            use_fake_scorer=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_snapshot(out_path, snapshot)
    log.info(
        "wrote snapshot to %s (questions=%d errors=%d)",
        out_path,
        snapshot.aggregates.question_count,
        snapshot.aggregates.error_count,
    )
    if snapshot.aggregates.error_count > 0:
        msg = f"eval produced {snapshot.aggregates.error_count} per-question errors"
        raise RuntimeError(msg)


@app.command()
def main(
    out: Path = typer.Option(..., "--out", "-o", help="Where to write the eval snapshot."),
    dataset: Path = typer.Option(
        Path("evals/ci_questions.jsonl"),
        "--dataset",
        "-d",
        help="Eval question set (JSONL).",
    ),
) -> None:
    """Seed the corpus and run the eval, writing the snapshot to ``--out``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    _force_fake_env()
    asyncio.run(_seed_and_run(out, dataset))


if __name__ == "__main__":
    app()
