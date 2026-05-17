"""Reranker — Cohere Rerank 3.5 with an in-process fake fallback.

Two backends behind a common Protocol so the pipeline can swap them
without conditionals:

* :class:`CohereReranker` — uses the Cohere async client with tenacity
  retries; preserves chunk objects and reorders by Cohere's relevance score.
* :class:`FakeReranker` — identity passthrough that just re-numbers ranks
  and truncates to ``top_n``. Used when ``USE_FAKE_RERANKER`` is set or
  no Cohere key is configured. Keeps tests hermetic.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol

from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.retrieval.types import RetrievedChunk

log = logging.getLogger(__name__)


class Reranker(Protocol):
    """Async reranker contract."""

    @property
    def model(self) -> str: ...

    async def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]: ...


# ---------------------------------------------------------------------------
# Fake (identity) reranker
# ---------------------------------------------------------------------------


class FakeReranker:
    """Identity reranker: preserves the input order, just truncates to ``top_n``.

    Useful for hermetic tests and for any deployment that wants to operate
    without paying the Cohere bill — RRF fusion alone is already quite
    strong, the reranker just adds the last ~5 points of nDCG.
    """

    def __init__(self, *, model: str = "fake-identity") -> None:
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    async def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        _ = query  # unused — identity reranker
        out: list[RetrievedChunk] = []
        for i, chunk in enumerate(list(chunks)[:top_n]):
            out.append(chunk.with_(rank=i, source="rerank"))
        return out


# ---------------------------------------------------------------------------
# Cohere reranker
# ---------------------------------------------------------------------------


class CohereReranker:
    """Cohere Rerank 3.5 backend with tenacity retries."""

    def __init__(self, *, api_key: str, model: str) -> None:
        try:
            import cohere
        except ImportError as e:
            msg = "cohere not installed - `uv add cohere`"
            raise RuntimeError(msg) from e
        self._client = cohere.AsyncClientV2(api_key=api_key)
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    async def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        documents = [_chunk_text_for_rerank(c) for c in chunks]
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        ):
            with attempt:
                response = await self._client.rerank(
                    model=self._model,
                    query=query,
                    documents=documents,
                    top_n=min(top_n, len(documents)),
                )
        out: list[RetrievedChunk] = []
        for i, item in enumerate(response.results):
            original = chunks[item.index]
            out.append(
                original.with_(
                    score=float(item.relevance_score),
                    rank=i,
                    source="rerank",
                )
            )
        return out


def _chunk_text_for_rerank(chunk: RetrievedChunk) -> str:
    if chunk.contextual_prefix:
        return f"{chunk.contextual_prefix}\n\n{chunk.content}"
    return chunk.content


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_reranker() -> Reranker:
    """Construct a Reranker from current settings."""
    settings = get_settings()
    if settings.use_fake_reranker:
        return FakeReranker()
    api_key = settings.cohere_api_key.get_secret_value() if settings.cohere_api_key else ""
    if not api_key:
        log.warning(
            "no COHERE_API_KEY set - falling back to FakeReranker. "
            "Set USE_FAKE_RERANKER=true to silence this warning."
        )
        return FakeReranker()
    return CohereReranker(api_key=api_key, model=settings.rerank_model)
