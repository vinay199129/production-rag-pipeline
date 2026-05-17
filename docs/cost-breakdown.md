# Cost breakdown

Per-query and per-month cost ballpark for `production-rag-pipeline`
running on Fly.io with the production stack (Voyage embeddings,
Cohere rerank, Anthropic generation, Langfuse self-hosted on Fly).

> **Pricing snapshot:** May 2026. Always recheck on the providers'
> sites before relying on these numbers — list prices change.
> The methodology is what's stable; the dollars are not.

---

## Per-query costs (cold cache)

Cold-cache means every layer runs end-to-end: embed the query, hit
Postgres twice (BM25 + dense), rerank with Cohere, synthesise with
Claude. This is the worst-case per-query cost.

Assumptions for a "typical" technical question over the cs.CL corpus:

| Knob | Value |
|---|---|
| Query token count | ~30 tokens |
| Chunks retrieved (BM25 + dense) | 40 + 40 |
| Chunks reranked | 20 |
| Chunks in synthesis prompt | 5 × ~480 tokens (chunk + header) = ~2400 tokens |
| Synthesis prompt overhead (system + instructions) | ~600 tokens |
| Synthesis output | ~300 tokens |

| Layer | Provider | Unit price | Per-query units | Per-query cost |
|---|---|---|---|---|
| Query embedding | Voyage 3 | $0.06 / 1M input tokens | 30 tokens | $0.0000018 |
| Rerank | Cohere Rerank 3.5 | $2.00 / 1k searches | 1 search | $0.0020 |
| Generation input | Claude Sonnet 4.5 | $3.00 / 1M input tokens | 3000 tokens | $0.0090 |
| Generation output | Claude Sonnet 4.5 | $15.00 / 1M output tokens | 300 tokens | $0.0045 |
| **Total per cold query** | | | | **~$0.016** |

Embedding cost is rounding error — Voyage at $0.06/M is essentially
free at portfolio scale. The synthesis input tokens dominate, then
rerank, then synthesis output. That's the order to attack if you need
to cut costs.

---

## Per-query costs (warm cache)

A semantic-cache hit replays the stored answer as a synthetic SSE
stream without re-running retrieval or synthesis. The only LLM-side
cost is the query embedding (still ~$0.000002).

| Layer | Per-query cost |
|---|---|
| Query embedding | $0.0000018 |
| Redis read | (free, hosted Redis pricing is per-month not per-op) |
| **Total per warm query** | **~$0.000002** |

That's a **~8000× cost reduction** on a cache hit. At a 30% hit rate
the blended cost-per-query drops to:

```
blended = 0.70 × $0.0160 + 0.30 × $0.000002 ≈ $0.0112
```

A 30% hit rate is realistic for an FAQ-shaped workload where the
similarity threshold (0.95) gates rephrases of common questions into
the same cache slot.

---

## Monthly cost at different traffic volumes

Combining query cost + idle infrastructure baseline (~$20/mo from
[`deployment.md`](deployment.md) — Fly Postgres + machines + volume +
Upstash free Redis):

| Queries / month | Variable cost (cold) | Variable cost (30% warm) | + Infra | **Total** |
|---|---|---|---|---|
| 100        | $1.60   | $1.12   | $20 | **~$21** |
| 1 000      | $16     | $11     | $20 | **~$31** |
| 10 000     | $160    | $112    | $20 | **~$132** |
| 100 000    | $1 600  | $1 120  | $20 | **~$1 140** |
| 1 000 000  | $16 000 | $11 200 | $20 | **~$11 220** |

The crossover where variable cost overtakes infra is around 1k
queries/month. Above that, the cost-per-query game starts to matter;
below that, infra dominates.

---

## Ingestion costs (one-time per corpus refresh)

Indexing the default 500-paper arxiv-cs.CL corpus. PDFs average ~10
pages or ~6k tokens of body text each. After contextual chunking that
becomes ~15 chunks per paper @ ~480 tokens each.

| Layer | Provider | Unit price | Per-paper units | Per-paper cost | Per-corpus |
|---|---|---|---|---|---|
| Document summary | Claude Haiku 4.5 | $0.25 / 1M input + $1.25 / 1M output | 6k in, 250 out | $0.0019 | $0.94 |
| Chunk embeddings | Voyage 3 | $0.06 / 1M tokens | 15 chunks × 480 = 7200 tokens | $0.00043 | $0.22 |
| **Per-paper total** | | | | **~$0.0023** | **~$1.16** |

So refreshing the entire corpus costs about **$1.20**. Setting
`USE_FAKE_SUMMARIZER=true` + `USE_FAKE_EMBEDDINGS=true` brings it to
$0 for hermetic dev runs and CI.

---

## Where to attack costs (in order)

1. **Synthesis input tokens are 56% of cold-query cost.** Smaller
   `top_k` (5 → 3), tighter chunks (400 → 250), or a summarised
   context block instead of raw chunks all bite directly into this.
2. **Rerank is 12% of cold-query cost.** Cohere is the most expensive
   per-query API at this scale. Switching to a self-hosted
   cross-encoder (e.g. `bge-reranker-base`) trades latency for
   $0/query.
3. **Synthesis output tokens are 28% of cold-query cost.** Cap
   `synthesis_max_tokens` lower (1024 → 512) if your answers are
   typically short. Be careful — this is also what bounds answer
   quality.
4. **Cache more aggressively.** Dropping the cosine threshold from
   0.95 to 0.92 substantially increases hit rate at the cost of some
   on-topic-but-different answers being mis-served.
5. **Use Haiku for generation when you can.** Sonnet → Haiku is a
   ~10× cost cut on both input and output. The `generation_fallback_model`
   setting + a quality gate per query class lets you route easy
   queries through the cheaper model.

---

## Where the numbers come from

- [Voyage AI pricing](https://www.voyageai.com/pricing) for `voyage-3`.
- [Cohere pricing](https://cohere.com/pricing) for Rerank 3.5.
- [Anthropic pricing](https://www.anthropic.com/pricing) for Claude
  Sonnet 4.5 and Claude Haiku 4.5.
- [Fly.io pricing](https://fly.io/docs/about/pricing/) for the
  `shared-cpu-1x` machine, Fly Postgres, and `rag_data` volume.
- [Upstash Redis pricing](https://upstash.com/pricing) — we use the
  free tier; paid tiers start at $0.20 / 100k commands.

Every number in this doc is a list-price ballpark. Real bills depend
on your traffic shape, prompt structure, and contract pricing.
