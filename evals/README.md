# Evals

Production eval suite for `production-rag-pipeline`. See the
[**Evaluation suite** section of the root README](../README.md#evaluation-suite)
for the full walkthrough.

Layout:

* `golden_set.jsonl` — 20 hand-curated Q&A pairs.
* `synthetic_set.jsonl` — seed synthetic set (5 rows).
* `generate_synthetic.py` — Typer CLI that grows the synthetic set
  from the ingested corpus (fake builder by default, RAGAS
  `TestsetGenerator` seam exposed).
* `run_eval.py` — runs queries through `/chat` (in-process ASGI),
  scores with `FakeFaithfulnessScorer` or `RagasFaithfulnessScorer`,
  emits `eval-snapshot.json`.
* `regression_check.py` — compares two snapshots; exits non-zero
  on a quality drop or a latency blow-up.
* `models.py` — `EvalQuestion`, `EvalResult`, `EvalSnapshot`
  dataclasses plus JSON/JSONL serdes.

Snapshots are pretty-printed JSON so PR diffs are reviewable. The
suite is what gates merges into `main` via the CI regression job
(Phase 9.10).
