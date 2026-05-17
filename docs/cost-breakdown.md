# Cost breakdown

To be populated in Phase 9.12 with per-query costs across:

- Embedding (Voyage 3 — $/M tokens × avg tokens/query)
- Reranking (Cohere Rerank 3.5 — $/1k searches)
- Generation (Claude Sonnet 4.5 — $/M input + output tokens)
- Hosting (Fly.io VM + Postgres + Redis)

Includes warm-cache vs. cold-cache scenarios.
