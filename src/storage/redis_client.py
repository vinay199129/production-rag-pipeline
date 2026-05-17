"""Async Redis client (redis.asyncio)."""

from __future__ import annotations

from redis.asyncio import Redis, from_url

from src.settings import get_settings

_redis: Redis[bytes] | None = None


async def get_redis() -> Redis[bytes]:
    """Return the shared async Redis client (lazy-initialised)."""
    global _redis
    if _redis is None:
        _redis = from_url(
            get_settings().effective_redis_url,
            encoding="utf-8",
            decode_responses=False,
            socket_timeout=5,
            socket_connect_timeout=5,
            health_check_interval=30,
        )
    return _redis


async def close_redis() -> None:
    """Close the Redis client. Safe to call multiple times."""
    global _redis
    if _redis is not None:
        # aclose() supersedes close() as of redis-py 5.0.1 but isn't in stubs yet.
        await _redis.aclose()  # type: ignore[attr-defined]
        _redis = None


async def healthcheck() -> bool:
    """Return True if Redis answers PING."""
    try:
        client = await get_redis()
        pong = await client.ping()
        return bool(pong)
    except (OSError, ConnectionError):
        return False
