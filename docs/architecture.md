# Architecture

This document will be expanded in Phase 9.12. For now, see the mermaid diagram in [`../README.md`](../README.md) and the detailed plan in [`../PLAN.md`](../PLAN.md).

## Topics to cover

- Why pgvector + tsvector in a single Postgres (vs. a dedicated vector DB)
- Contextual chunking: the Anthropic pattern and why it improves recall
- RRF fusion math and the chosen `k=60`
- Reranker placement and the latency/quality trade-off
- Streaming with citation post-processing (avoid hallucinated cites)
- Self-hosted Langfuse vs. SaaS — operational implications
- The eval-regression CI gate and snapshot comparison protocol
