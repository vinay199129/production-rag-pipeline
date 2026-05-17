# Evals

Phase 9.9 will populate:

- `golden_set.jsonl` — ~50 hand-curated Q&A pairs
- `synthetic_set.jsonl` — ~250 RAGAS Testset Generator outputs
- `run_eval.py` — runs all queries through `/chat`, scores with RAGAS, emits `eval-snapshot.json`
- `regression_check.py` — fetches baseline snapshot from `main`, compares, exits non-zero on > `EVAL_REGRESSION_THRESHOLD` regression
