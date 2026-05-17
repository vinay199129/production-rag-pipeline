"""Semantic answer cache (Redis-backed).

Caches synthesised answers keyed by the *meaning* of the user query rather
than its exact string. Lookup flow:

    1. Embed the incoming query.
    2. ``SCAN`` every key under the cache prefix in Redis.
    3. For each entry, decode its stored embedding and compute cosine
       similarity against the query vector.
    4. Return the best entry whose similarity is at or above the
       configured threshold (default ``0.95``), else ``None``.

Embeddings are L2-normalised, so cosine similarity reduces to a dot
product. The same :class:`~src.ingestion.embed.Embedder` used at ingest
time is used here, which means switching embedding models invalidates the
cache (correct behaviour — vectors are not comparable across models).

Storage layout (one Redis key per cached answer)::

    key:   rag:answer-cache:<uuid>
    value: JSON object
           {
             "query":      <original query string>,
             "answer":     <cleaned answer text>,
             "citations":  [ {index, chunk_id, source_id, title}, ... ],
             "embedding":  <base64-encoded float32 vector>,
             "created_at": <unix epoch seconds>,
           }

Per-key TTL (``answer_cache_ttl_seconds``) handles eviction.

The :func:`lookup` / :func:`store` module-level functions wrap a singleton
:class:`SemanticAnswerCache` and respect ``answer_cache_enabled``. They
also bump module-local hit/miss/store counters that the route layer (and
the Phase 9.7 observability layer) can read via :func:`get_cache_stats`.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.ingestion.embed import build_embedder
from src.settings import get_settings
from src.storage.redis_client import get_redis

if TYPE_CHECKING:
    from collections.abc import Sequence

    from redis.asyncio import Redis

    from src.ingestion.embed import Embedder

log = logging.getLogger(__name__)

CACHE_KEY_PREFIX = "rag:answer-cache:"


# ---------------------------------------------------------------------------
# Public value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CachedCitation:
    """A citation pulled from a cached answer."""

    index: int
    chunk_id: str
    source_id: str
    title: str


@dataclass(frozen=True, slots=True)
class CachedAnswer:
    """A previously-synthesised answer recovered from the cache."""

    query: str
    answer: str
    citations: tuple[CachedCitation, ...]
    created_at: float
    similarity: float = 0.0


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Snapshot of cache hit/miss/store counters."""

    hits: int = 0
    misses: int = 0
    stores: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _encode_vec(vec: Sequence[float]) -> str:
    arr = np.asarray(vec, dtype=np.float32)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_vec(encoded: str) -> np.ndarray:
    raw = base64.b64decode(encoded.encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32).copy()


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        return vec
    return vec / norm


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two unit-norm vectors (dot product)."""
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Cache class
# ---------------------------------------------------------------------------


class SemanticAnswerCache:
    """Embedding-similarity answer cache backed by Redis."""

    def __init__(
        self,
        redis: Redis[bytes],
        embedder: Embedder,
        *,
        threshold: float,
        ttl_seconds: int,
        prefix: str = CACHE_KEY_PREFIX,
    ) -> None:
        self._redis = redis
        self._embedder = embedder
        self._threshold = threshold
        self._ttl = ttl_seconds
        self._prefix = prefix

    @property
    def threshold(self) -> float:
        return self._threshold

    async def _embed_query(self, query: str) -> np.ndarray:
        [raw] = await self._embedder.embed_documents([query])
        return _normalize(np.asarray(raw, dtype=np.float32))

    async def get(self, query: str) -> CachedAnswer | None:
        """Return the best cached answer for ``query`` or ``None`` on miss."""
        qarr = await self._embed_query(query)
        best: tuple[float, CachedAnswer] | None = None

        async for key in self._redis.scan_iter(match=f"{self._prefix}*", count=100):
            raw = await self._redis.get(key)
            if raw is None:
                continue
            entry = _parse_entry(raw)
            if entry is None:
                continue
            cached_vec, payload = entry
            if cached_vec.shape != qarr.shape:
                continue
            sim = _cosine(qarr, _normalize(cached_vec))
            if sim < self._threshold:
                continue
            if best is None or sim > best[0]:
                best = (sim, _payload_to_answer(payload, similarity=sim))

        if best is None:
            return None
        log.debug("answer-cache hit similarity=%.4f query=%r", best[0], query)
        return best[1]

    async def set(
        self,
        query: str,
        answer: str,
        citations: Sequence[CachedCitation],
    ) -> str:
        """Store ``answer`` for ``query`` and return the Redis key written."""
        qarr = await self._embed_query(query)
        payload = {
            "query": query,
            "answer": answer,
            "citations": [asdict(c) for c in citations],
            "embedding": _encode_vec(qarr.tolist()),
            "created_at": time.time(),
        }
        key = f"{self._prefix}{uuid.uuid4().hex}"
        await self._redis.set(key, json.dumps(payload).encode("utf-8"), ex=self._ttl)
        log.debug("answer-cache stored key=%s ttl=%ds", key, self._ttl)
        return key

    async def clear(self) -> int:
        """Delete every entry under the cache prefix. Returns the count."""
        keys = [k async for k in self._redis.scan_iter(match=f"{self._prefix}*", count=100)]
        if not keys:
            return 0
        await self._redis.delete(*keys)
        return len(keys)


def _parse_entry(raw: bytes | str) -> tuple[np.ndarray, dict[str, object]] | None:
    """Decode a Redis value into (embedding, payload). ``None`` on malformed."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        payload = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    encoded = payload.get("embedding")
    if not isinstance(encoded, str):
        return None
    try:
        vec = _decode_vec(encoded)
    except ValueError:
        return None
    return vec, payload


def _payload_to_answer(payload: dict[str, object], *, similarity: float) -> CachedAnswer:
    raw_citations = payload.get("citations") or []
    citations: list[CachedCitation] = []
    if isinstance(raw_citations, list):
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            try:
                citations.append(
                    CachedCitation(
                        index=int(item["index"]),
                        chunk_id=str(item["chunk_id"]),
                        source_id=str(item["source_id"]),
                        title=str(item["title"]),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
    return CachedAnswer(
        query=str(payload.get("query", "")),
        answer=str(payload.get("answer", "")),
        citations=tuple(citations),
        created_at=float(payload.get("created_at", 0.0) or 0.0),  # type: ignore[arg-type]
        similarity=similarity,
    )


# ---------------------------------------------------------------------------
# Module-level stats + facade
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _StatsCounter:
    hits: int = 0
    misses: int = 0
    stores: int = 0


_stats = _StatsCounter()


def get_cache_stats() -> CacheStats:
    """Return a snapshot of cache counters."""
    return CacheStats(hits=_stats.hits, misses=_stats.misses, stores=_stats.stores)


def reset_cache_stats() -> None:
    """Reset cache counters. Tests call this between cases."""
    _stats.hits = 0
    _stats.misses = 0
    _stats.stores = 0


async def build_cache() -> SemanticAnswerCache:
    """Construct a cache wired to the shared Redis client + embedder."""
    settings = get_settings()
    redis = await get_redis()
    embedder = build_embedder()
    return SemanticAnswerCache(
        redis,
        embedder,
        threshold=settings.answer_cache_similarity_threshold,
        ttl_seconds=settings.answer_cache_ttl_seconds,
    )


async def lookup(query: str) -> CachedAnswer | None:
    """Cache lookup facade. Respects ``answer_cache_enabled``.

    Updates module-level hit/miss counters on each call.
    """
    settings = get_settings()
    if not settings.answer_cache_enabled:
        return None
    try:
        cache = await build_cache()
        entry = await cache.get(query)
    except Exception:
        log.exception("answer-cache lookup failed; treating as miss")
        _stats.misses += 1
        return None
    if entry is None:
        _stats.misses += 1
    else:
        _stats.hits += 1
    return entry


async def store(
    query: str,
    answer: str,
    citations: Sequence[CachedCitation],
) -> None:
    """Cache write facade. Respects ``answer_cache_enabled``."""
    settings = get_settings()
    if not settings.answer_cache_enabled:
        return
    if not answer.strip():
        return
    try:
        cache = await build_cache()
        await cache.set(query, answer, citations)
    except Exception:
        log.exception("answer-cache store failed; continuing without caching")
        return
    _stats.stores += 1
