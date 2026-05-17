"""Reciprocal Rank Fusion.

Given several ranked candidate lists, RRF assigns each item a fused
score of::

    score(item) = Σ over lists L containing item: 1 / (k + rank_L(item))

We keep ``k = settings.rrf_k`` (default 60, per the original paper). The
function below is pure and side-effect-free so it can be unit-tested
without any DB.

Tie-breaking is by the first rank an item achieved (lower is better), then
by chunk id for stable ordering.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.retrieval.types import RetrievedChunk


def rrf_fuse(
    result_lists: Iterable[list[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse ranked lists with reciprocal rank fusion.

    Returns a new ranked list. Each output chunk carries:
      * ``score`` = the fused RRF score
      * ``rank``  = its 0-based position in the fused ranking
      * ``source`` = ``"hybrid"`` (since it came from multiple retrievers)
    """
    scores: dict[object, float] = defaultdict(float)
    best_rank: dict[object, int] = {}
    representatives: dict[object, RetrievedChunk] = {}

    for ranked in result_lists:
        for chunk in ranked:
            cid = chunk.chunk_id
            scores[cid] += 1.0 / (k + chunk.rank + 1)  # +1 → ranks are 1-indexed in RRF
            if cid not in best_rank or chunk.rank < best_rank[cid]:
                best_rank[cid] = chunk.rank
                representatives[cid] = chunk

    fused: list[tuple[float, int, object, RetrievedChunk]] = [
        (scores[cid], best_rank[cid], cid, representatives[cid]) for cid in representatives
    ]
    # Sort: higher score first, then earlier original rank, then stable on chunk id.
    fused.sort(key=lambda t: (-t[0], t[1], str(t[2])))

    out: list[RetrievedChunk] = []
    for i, (score, _orig_rank, _cid, chunk) in enumerate(fused):
        out.append(chunk.with_(score=score, rank=i, source="hybrid"))
        if top_k is not None and len(out) >= top_k:
            break
    return out
