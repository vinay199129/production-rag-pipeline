"""Async Postgres pool with pgvector codec registration.

We use asyncpg directly (no SQLAlchemy) because:
  * The retrieval hot path is a handful of carefully-tuned SQL statements
    that benefit from the lower overhead.
  * pgvector ships an asyncpg codec — registering it on every new connection
    lets us pass / receive `list[float]` transparently.

Important sequencing: migrations install the `vector` extension. If a pool
connection is opened before that has happened, codec registration would fail.
We therefore (a) keep migrations on a separate, codec-less connection and
(b) make the pool's init hook tolerant of a missing `vector` type.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import asyncpg
from pgvector.asyncpg import register_vector

from src.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Awaitable

log = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Per-connection init hook — register pgvector codec if available."""
    try:
        await register_vector(conn)
    except ValueError as exc:
        # Thrown when the `vector` type isn't (yet) installed. Safe to skip:
        # callers that need embeddings will get a clearer error later, and
        # the typical cause is "migrations haven't been applied yet".
        log.warning("pgvector codec not registered: %s", exc)


def _asyncpg_dsn() -> str:
    """asyncpg wants `postgresql://` not `postgresql+asyncpg://`."""
    s = get_settings()
    if s.database_url:
        return s.database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    return (
        f"postgresql://{s.postgres_user}:{s.postgres_password.get_secret_value()}@"
        f"{s.postgres_host}:{s.postgres_port}/{s.postgres_db}"
    )


async def connect_one() -> asyncpg.Connection:
    """Open a single connection without pgvector codec registration.

    Used by the migration runner before the extension exists.
    """
    return await asyncpg.connect(dsn=_asyncpg_dsn())


async def get_pool() -> asyncpg.Pool:
    """Lazily create and return the global connection pool."""
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=_asyncpg_dsn(),
            min_size=1,
            max_size=10,
            command_timeout=30,
            init=_init_connection,
        )
        assert _pool is not None  # narrow for mypy
    return _pool


async def close_pool() -> None:
    """Close the pool. Safe to call multiple times."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def healthcheck() -> bool:
    """Return True if Postgres answers `SELECT 1`."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            value: int = await conn.fetchval("SELECT 1")
            return value == 1
    except (asyncpg.PostgresError, OSError):
        return False


def reset_pool_for_tests() -> Awaitable[None]:
    """Test helper — close + null the global pool so the next call recreates it."""
    return close_pool()
