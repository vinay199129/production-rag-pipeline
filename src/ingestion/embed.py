"""Embedding providers.

Two backends:

* **VoyageEmbedder** — real Voyage 3 client, batched and retried.
* **FakeEmbedder** — deterministic, sha256-seeded, unit-norm vectors.
  Selected via ``USE_FAKE_EMBEDDINGS=true`` (env / settings). Used in
  tests and offline CLI smoke runs so the full pipeline can be exercised
  without any paid API.

Both backends expose the same async ``embed_documents`` interface so the
pipeline can swap them without conditionals.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Protocol

import numpy as np
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.settings import get_settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    """Async embedding provider."""

    @property
    def dimensions(self) -> int: ...

    @property
    def model(self) -> str: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


# ---------------------------------------------------------------------------
# Fake (deterministic) embedder
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Deterministic, in-process embedder.

    Vectors are seeded by sha256 of the input text, drawn from a standard
    normal, then L2-normalised. Same text → same vector across processes,
    which is exactly what we need for reproducible tests.
    """

    def __init__(self, *, dimensions: int, model: str = "fake-deterministic") -> None:
        self._dim = dimensions
        self._model = model

    @property
    def dimensions(self) -> int:
        return self._dim

    @property
    def model(self) -> str:
        return self._model

    def _embed_one(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big", signed=False) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self._dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        out: list[float] = vec.tolist()
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


# ---------------------------------------------------------------------------
# Voyage embedder
# ---------------------------------------------------------------------------


class VoyageEmbedder:
    """Voyage 3 embedder with batched, retried requests."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int = 64,
    ) -> None:
        try:
            import voyageai
        except ImportError as e:
            msg = "voyageai not installed - `uv add voyageai`"
            raise RuntimeError(msg) from e
        self._client = voyageai.AsyncClient(api_key=api_key)  # type: ignore[attr-defined]
        self._model = model
        self._dim = dimensions
        self._batch_size = batch_size

    @property
    def dimensions(self) -> int:
        return self._dim

    @property
    def model(self) -> str:
        return self._model

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        ):
            with attempt:
                result = await self._client.embed(batch, model=self._model, input_type="document")
                vectors: list[list[float]] = list(result.embeddings)  # type: ignore[arg-type]
                if any(len(v) != self._dim for v in vectors):
                    msg = (
                        f"voyage returned vectors of unexpected dimension; "
                        f"expected {self._dim}, got {len(vectors[0]) if vectors else 0}"
                    )
                    raise ValueError(msg)
                return vectors
        return []  # unreachable; tenacity reraises

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            vectors = await self._embed_batch(batch)
            out.extend(vectors)
            # mild pacing to stay under rate limit when running large corpora
            await asyncio.sleep(0)
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_embedder() -> Embedder:
    """Construct an Embedder from current settings."""
    settings = get_settings()
    if settings.use_fake_embeddings or settings.embedding_model.startswith("fake"):
        return FakeEmbedder(dimensions=settings.embedding_dimensions)
    api_key = settings.voyage_api_key.get_secret_value() if settings.voyage_api_key else ""
    if not api_key:
        log.warning(
            "no VOYAGE_API_KEY set — falling back to FakeEmbedder. "
            "Set USE_FAKE_EMBEDDINGS=true to silence this warning."
        )
        return FakeEmbedder(dimensions=settings.embedding_dimensions)
    return VoyageEmbedder(
        api_key=api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
    )
