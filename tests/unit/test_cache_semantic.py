"""Unit tests for src/cache/semantic_answer.py.

Uses an in-memory async Redis double so the test suite stays hermetic.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from src.cache import semantic_answer as cache_mod
from src.cache.semantic_answer import (
    CachedCitation,
    SemanticAnswerCache,
    build_cache,
    get_cache_stats,
    lookup,
    reset_cache_stats,
    store,
)
from src.ingestion.embed import FakeEmbedder
from src.settings import get_settings


class _FakeRedis:
    """Minimal async Redis double: get/set/delete/scan_iter."""

    def __init__(self) -> None:
        self._kv: dict[str, bytes] = {}
        self._expiry: dict[str, float] = {}

    async def set(self, key: str, value: bytes, *, ex: int | None = None, **_: Any) -> bool:
        self._kv[key] = value
        if ex is not None:
            self._expiry[key] = time.time() + ex
        return True

    async def get(self, key: str) -> bytes | None:
        if key in self._expiry and self._expiry[key] < time.time():
            self._kv.pop(key, None)
            self._expiry.pop(key, None)
            return None
        return self._kv.get(key)

    async def delete(self, *keys: str) -> int:
        n = 0
        for k in keys:
            if self._kv.pop(k, None) is not None:
                n += 1
            self._expiry.pop(k, None)
        return n

    async def scan_iter(
        self, match: str | None = None, count: int | None = None
    ) -> AsyncIterator[str]:
        del count
        prefix = (match or "").rstrip("*")
        for k in list(self._kv.keys()):
            if k.startswith(prefix):
                yield k


@pytest.fixture(autouse=True)
def _force_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_FAKE_EMBEDDINGS", "true")
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "true")
    monkeypatch.setenv("ANSWER_CACHE_SIMILARITY_THRESHOLD", "0.95")
    monkeypatch.setenv("ANSWER_CACHE_TTL_SECONDS", "60")
    get_settings.cache_clear()
    reset_cache_stats()


@pytest.fixture
def fake_redis(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeRedis]:
    fr = _FakeRedis()

    async def _get_redis() -> _FakeRedis:
        return fr

    monkeypatch.setattr(cache_mod, "get_redis", _get_redis)
    yield fr


def _make_cache(redis: _FakeRedis, *, threshold: float = 0.95) -> SemanticAnswerCache:
    return SemanticAnswerCache(
        redis,  # type: ignore[arg-type]
        FakeEmbedder(dimensions=64),
        threshold=threshold,
        ttl_seconds=60,
    )


async def test_set_then_get_identical_query_hits(fake_redis: _FakeRedis) -> None:
    cache = _make_cache(fake_redis)
    cit = CachedCitation(index=1, chunk_id="c1", source_id="local:paper", title="Paper")
    await cache.set("how does attention work", "Answer with [1]", [cit])

    hit = await cache.get("how does attention work")
    assert hit is not None
    assert hit.answer == "Answer with [1]"
    assert hit.citations == (cit,)
    assert hit.similarity == pytest.approx(1.0, abs=1e-5)
    assert hit.created_at > 0


async def test_get_miss_when_below_threshold(fake_redis: _FakeRedis) -> None:
    # FakeEmbedder is sha256-seeded → two unrelated strings produce
    # essentially-orthogonal unit vectors. Cosine ≈ 0, well below 0.95.
    cache = _make_cache(fake_redis, threshold=0.95)
    await cache.set("first question", "first answer", [])

    miss = await cache.get("a completely unrelated question about cats")
    assert miss is None


async def test_threshold_zero_returns_anything(fake_redis: _FakeRedis) -> None:
    # FakeEmbedder produces signed Gaussian projections, so cosine for
    # unrelated strings can be slightly negative. Use a -1.0 floor so the
    # threshold genuinely admits everything.
    cache = _make_cache(fake_redis, threshold=-1.0)
    await cache.set("query a", "answer a", [])
    await cache.set("query b", "answer b", [])

    hit = await cache.get("unrelated probe text")
    assert hit is not None
    assert hit.answer in {"answer a", "answer b"}


async def test_ttl_passed_to_redis(fake_redis: _FakeRedis) -> None:
    cache = SemanticAnswerCache(
        fake_redis,  # type: ignore[arg-type]
        FakeEmbedder(dimensions=64),
        threshold=0.95,
        ttl_seconds=1,
    )
    await cache.set("ttl probe", "ttl answer", [])

    # Fast-forward expiry by mutating the FakeRedis bookkeeping.
    for key in list(fake_redis._expiry.keys()):
        fake_redis._expiry[key] = time.time() - 1.0

    miss = await cache.get("ttl probe")
    assert miss is None


async def test_clear_removes_all_entries(fake_redis: _FakeRedis) -> None:
    cache = _make_cache(fake_redis)
    await cache.set("q1", "a1", [])
    await cache.set("q2", "a2", [])

    removed = await cache.clear()
    assert removed == 2

    hit = await cache.get("q1")
    assert hit is None


async def test_lookup_facade_increments_counters(fake_redis: _FakeRedis) -> None:
    assert get_cache_stats().hits == 0
    miss = await lookup("nothing here")
    assert miss is None
    assert get_cache_stats().misses == 1

    await store("how does attention work", "Cached.", [])
    assert get_cache_stats().stores == 1

    hit = await lookup("how does attention work")
    assert hit is not None
    assert hit.answer == "Cached."
    assert get_cache_stats().hits == 1


async def test_disabled_flag_short_circuits(
    fake_redis: _FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed an entry first while enabled.
    await store("seed query", "seed answer", [])

    # Now disable the cache and verify lookup / store are no-ops.
    monkeypatch.setenv("ANSWER_CACHE_ENABLED", "false")
    get_settings.cache_clear()
    reset_cache_stats()

    miss = await lookup("seed query")
    assert miss is None
    assert get_cache_stats().hits == 0
    assert get_cache_stats().misses == 0  # short-circuit ≠ miss

    await store("another query", "another answer", [])
    assert get_cache_stats().stores == 0


async def test_build_cache_uses_settings(
    fake_redis: _FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANSWER_CACHE_SIMILARITY_THRESHOLD", "0.5")
    monkeypatch.setenv("ANSWER_CACHE_TTL_SECONDS", "123")
    get_settings.cache_clear()
    cache = await build_cache()
    assert cache.threshold == pytest.approx(0.5)
    assert cache._ttl == 123


async def test_store_skips_empty_answer(fake_redis: _FakeRedis) -> None:
    await store("query with empty answer", "   ", [])
    assert get_cache_stats().stores == 0
    assert await lookup("query with empty answer") is None
