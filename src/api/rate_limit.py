"""In-memory token-bucket rate limiter, scoped per API key.

This is intentionally small and dependency-free — Redis-backed limiting
arrives with the deployment story in Phase 9.11. Until then a single
process is enough (FastAPI behind one uvicorn worker for dev, one or two
in CI). The bucket is created lazily per key on first hit.

The limiter is exposed as a FastAPI ``Depends`` so endpoints opt in by
adding ``Depends(rate_limit)`` to their signature. Tests that need to
exercise the limit can ``reset_rate_limiter()`` between cases.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from fastapi import Depends, HTTPException, status

from src.api.auth import require_api_key
from src.settings import get_settings


@dataclass(slots=True)
class _Bucket:
    capacity: float
    tokens: float
    refill_per_second: float
    last_refill: float = field(default_factory=time.monotonic)

    def take(self, cost: float = 1.0) -> tuple[bool, float]:
        """Try to consume ``cost`` tokens.

        Returns ``(allowed, retry_after_seconds)``. ``retry_after`` is 0
        when allowed; otherwise it's the wait until enough tokens are
        available for the requested cost.
        """
        now = time.monotonic()
        elapsed = now - self.last_refill
        if elapsed > 0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_second)
            self.last_refill = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        deficit = cost - self.tokens
        retry_after = deficit / self.refill_per_second if self.refill_per_second else float("inf")
        return False, retry_after


class TokenBucketLimiter:
    """Per-key token bucket with lazy creation."""

    def __init__(self) -> None:
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, key: str, *, capacity: int) -> None:
        """Consume one token for ``key`` or raise ``HTTPException(429)``."""
        refill = capacity / 60.0  # tokens per second from per-minute quota
        async with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None or bucket.capacity != capacity:
                bucket = _Bucket(capacity=capacity, tokens=capacity, refill_per_second=refill)
                self._buckets[key] = bucket
            allowed, retry_after = bucket.take()
        if not allowed:
            wait_seconds = max(1, round(retry_after))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(wait_seconds)},
            )

    def reset(self) -> None:
        """Drop all buckets — exposed for tests."""
        self._buckets.clear()


_limiter = TokenBucketLimiter()


def get_limiter() -> TokenBucketLimiter:
    return _limiter


def reset_rate_limiter() -> None:
    """Test helper: forget every cached bucket."""
    _limiter.reset()


async def rate_limit(api_key: str = Depends(require_api_key)) -> str:
    """FastAPI dependency: consume one token per request for this API key."""
    capacity = get_settings().rate_limit_per_minute
    await _limiter.acquire(api_key, capacity=capacity)
    return api_key
