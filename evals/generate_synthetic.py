"""Generate a synthetic eval set from the ingested corpus.

Two paths:

* **Fake mode** (default in CI / no LLM key) — sample chunks from
  Postgres and build templated paraphrase questions deterministically.
  Useful for smoke-testing the pipeline end-to-end without spending
  LLM tokens.
* **RAGAS mode** — wire RAGAS TestsetGenerator on top of an actual
  LangChain chat model. Heavy imports are deferred so the module
  loads cheaply in test environments.

Run with::

    uv run python -m evals.generate_synthetic --count 50 --out evals/synthetic_set.jsonl

The output is JSONL of :class:`evals.models.EvalQuestion` rows.
"""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path

import typer
from src.settings import get_settings
from src.storage import db

from evals.models import EvalQuestion, save_questions

log = logging.getLogger(__name__)

app = typer.Typer(add_completion=False, help="Generate evals/synthetic_set.jsonl.")


_TEMPLATES = (
    "What does the passage describe about {topic}?",
    "Summarise the section that discusses {topic}.",
    "Explain {topic} as it appears in the corpus.",
    "According to the source, how is {topic} characterised?",
    "What claim does the corpus make about {topic}?",
)


def _topic_from_chunk(content: str, max_words: int = 6) -> str:
    """Pick a noun-ish phrase from the chunk for the template slot."""
    words = [w.strip(".,;:()[]") for w in content.split() if w]
    interesting = [w for w in words if len(w) > 4 and w[0].isupper()]
    pool = interesting or [w for w in words if len(w) > 4]
    if not pool:
        return "the topic above"
    return " ".join(pool[:max_words]).lower()


async def _sample_chunks(count: int) -> list[tuple[str, str]]:
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT c.id::text AS chunk_id, c.content
            FROM chunks c
            ORDER BY random()
            LIMIT $1
            """,
            count,
        )
    return [(r["chunk_id"], r["content"]) for r in rows]


def _build_fake_questions(samples: list[tuple[str, str]]) -> list[EvalQuestion]:
    rng = random.Random(42)
    out: list[EvalQuestion] = []
    for idx, (chunk_id, content) in enumerate(samples, start=1):
        topic = _topic_from_chunk(content)
        template = rng.choice(_TEMPLATES)
        out.append(
            EvalQuestion(
                id=f"s{idx:03d}",
                query=template.format(topic=topic),
                reference_answer=None,
                reference_contexts=(content[:500],),
                tags=("synthetic", "fake", f"chunk:{chunk_id[:8]}"),
            )
        )
    return out


async def _build_ragas_questions(count: int) -> list[EvalQuestion]:
    """Real RAGAS TestsetGenerator path; falls back to fake on any error."""
    try:
        # Heavy imports kept local — see ragas_scorer.py for the pattern.
        from langchain_core.documents import Document

        samples = await _sample_chunks(max(count * 2, count + 10))
        _docs = [Document(page_content=text) for _, text in samples]
        # NOTE: a full RAGAS TestsetGenerator wiring needs a chat model,
        # an embedding model, and a knowledge graph build. We expose the
        # seam here but fall back to the fake builder so the module is
        # safe to import in CI without an LLM key. Production users
        # should wire their own ``TestsetGenerator.from_langchain`` and
        # call ``.generate_with_langchain_docs(_docs, testset_size=count)``.
        log.warning(
            "RAGAS TestsetGenerator path is not wired in this repo; "
            "falling back to the fake question builder."
        )
        return _build_fake_questions(samples[:count])
    except Exception:
        log.exception("RAGAS testset generation failed; falling back to fake")
        samples = await _sample_chunks(count)
        return _build_fake_questions(samples)


async def _amain(count: int, out: Path, *, use_fake: bool) -> int:
    if use_fake:
        samples = await _sample_chunks(count)
        questions = _build_fake_questions(samples)
    else:
        questions = await _build_ragas_questions(count)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = save_questions(out, questions)
    log.info("wrote %d synthetic questions to %s", n, out)
    return n


@app.command()
def main(
    count: int = typer.Option(50, "--count", "-n", min=1, max=500),
    out: Path = typer.Option(
        Path("evals/synthetic_set.jsonl"),
        "--out",
        "-o",
        help="Output JSONL file.",
    ),
    use_fake: bool = typer.Option(
        False,
        "--fake/--ragas",
        help="Force the deterministic fake builder (skips ragas imports).",
    ),
) -> None:
    """Build a synthetic eval set from the ingested corpus."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if not use_fake and settings.use_fake_ragas:
        use_fake = True
    n = asyncio.run(_amain(count, out, use_fake=use_fake))
    typer.echo(f"wrote {n} questions to {out}")


if __name__ == "__main__":
    app()
