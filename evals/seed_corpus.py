"""Deterministic fixture corpus used by CI eval regression.

CI ingests these PDFs (via :func:`build_seed_pdfs`) into a fresh Postgres,
runs the eval against ``evals/ci_questions.jsonl``, and compares the
resulting snapshot to ``evals/baselines/ci-snapshot.json``.

The PDF content is intentionally static so that — with fake embeddings,
fake summariser, fake synthesizer, and the fake faithfulness scorer —
every CI run produces the same per-question scores. Latencies still
vary so the regression gate uses a lax latency threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


@dataclass(frozen=True)
class SeedDoc:
    """One deterministic seed PDF: filename + title + body paragraphs."""

    filename: str
    title: str
    body: str


SEED_DOCS: Final[tuple[SeedDoc, ...]] = (
    SeedDoc(
        filename="attention.pdf",
        title="Attention Mechanisms in Transformer Models",
        body=(
            "Scaled dot-product attention is the core primitive of the transformer "
            "architecture. It computes a weighted sum of value vectors where the "
            "weights are derived from the softmax of scaled query-key dot products. "
            "This formulation lets each position in a sequence attend to every other "
            "position in parallel, enabling transformers to model long-range "
            "dependencies far more efficiently than recurrent networks. Multi-head "
            "attention runs several attention operations in parallel with different "
            "learned projections so the model can jointly attend to information from "
            "different representation subspaces at different positions."
        ),
    ),
    SeedDoc(
        filename="rag.pdf",
        title="Retrieval Augmented Generation for Knowledge Grounding",
        body=(
            "Retrieval augmented generation, commonly abbreviated as RAG, combines a "
            "parametric language model with a non-parametric retrieval index to ground "
            "generated text in verifiable source documents. A typical RAG pipeline "
            "rewrites the user query, retrieves passages with hybrid lexical and dense "
            "search, reranks the candidates with a cross-encoder, then streams an "
            "answer that cites each retrieved chunk. RAG reduces hallucination by "
            "constraining the model to evidence drawn from the corpus and lets "
            "operators update knowledge without retraining the underlying model."
        ),
    ),
    SeedDoc(
        filename="hybrid_retrieval.pdf",
        title="Hybrid Retrieval with BM25 and Dense Vectors",
        body=(
            "Hybrid retrieval combines sparse lexical signals from BM25 with dense "
            "semantic similarity from learned embedding models. BM25 excels at exact "
            "keyword matches, rare term discrimination, and proper-noun queries; "
            "dense vectors capture paraphrase and synonym relationships that BM25 "
            "misses. Reciprocal rank fusion merges the two ranked lists by summing "
            "the reciprocal of each candidate's rank in either list, producing a "
            "single relevance ordering that is robust to score-scale mismatches "
            "between the two retrievers."
        ),
    ),
)


def build_seed_pdfs(target_dir: Path) -> list[Path]:
    """Write the deterministic seed PDFs to ``target_dir``.

    Returns the list of written paths in :data:`SEED_DOCS` order. Existing
    files are overwritten. The output is byte-stable across runs on a
    given PyMuPDF version (the layout uses ``insert_textbox`` with a
    fixed font and margin).
    """
    import fitz

    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in SEED_DOCS:
        path = target_dir / spec.filename
        doc = fitz.open()
        page = doc.new_page()
        text = (
            f"{spec.title}\n\n"
            f"Abstract\n\n"
            f"We present {spec.title.lower()}.\n\n"
            f"Introduction\n\n"
            f"{spec.body}\n\n"
            f"Conclusion\n\n"
            f"We demonstrate that {spec.title.lower()} works as described.\n"
        )
        rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
        page.insert_textbox(rect, text, fontsize=11)
        doc.save(str(path))
        doc.close()
        written.append(path)
    return written


__all__ = ["SEED_DOCS", "SeedDoc", "build_seed_pdfs"]
