"""Integration tests: real Postgres (pgvector) + real Redis from docker-compose.

Run with:
    docker compose up -d postgres redis
    POSTGRES_HOST=localhost REDIS_HOST=localhost \
        uv run pytest tests/integration -m integration -q

Each test runs in its own schema or with explicit cleanup to avoid bleed-over.
"""

from __future__ import annotations

import os
import uuid

import pytest
from src.settings import get_settings
from src.storage import db as db_mod
from src.storage import redis_client as redis_mod
from src.storage.migrations import apply_pending, list_applied

pytestmark = pytest.mark.integration


def _services_available() -> bool:
    # Only run when explicitly opted in via env var.
    return os.environ.get("RUN_INTEGRATION") == "1"


pytest_skip = pytest.mark.skipif(
    not _services_available(),
    reason="set RUN_INTEGRATION=1 with docker compose services up to run",
)


@pytest.fixture(autouse=True)
def _reset_singletons() -> None:
    get_settings.cache_clear()


@pytest_skip
async def test_migrations_apply_and_are_idempotent() -> None:
    try:
        first = await apply_pending()
        second = await apply_pending()
        applied = await list_applied()
        assert "001" in applied
        # second run applies nothing new
        assert {m.version for m in second} == set()
        # first run should have applied at least 001 (only on a clean DB)
        assert all(m.version in applied for m in first)
    finally:
        await db_mod.close_pool()


@pytest_skip
async def test_insert_and_query_chunk_with_embedding_and_fulltext() -> None:
    await apply_pending()
    pool = await db_mod.get_pool()
    try:
        async with pool.acquire() as conn:
            doc_id = await conn.fetchval(
                """
                INSERT INTO documents (source_id, title, abstract)
                VALUES ($1, $2, $3)
                RETURNING id
                """,
                f"test-{uuid.uuid4()}",
                "Test document about transformers",
                "A short abstract.",
            )

            # Insert a chunk with a fake 1024-dim embedding (all 0.1)
            embedding = [0.1] * 1024
            chunk_id = await conn.fetchval(
                """
                INSERT INTO chunks
                    (document_id, chunk_index, content, contextual_prefix, token_count, embedding)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING id
                """,
                doc_id,
                0,
                "Attention is all you need.",
                "From the paper on transformer architectures.",
                10,
                embedding,
            )
            assert chunk_id is not None

            # Full-text query hits the GIN index
            ft_row = await conn.fetchrow(
                """
                SELECT id FROM chunks
                WHERE tsv @@ plainto_tsquery('english', $1)
                LIMIT 1
                """,
                "attention transformer",
            )
            assert ft_row is not None and ft_row["id"] == chunk_id

            # Vector query hits the HNSW index
            vec_row = await conn.fetchrow(
                """
                SELECT id, 1 - (embedding <=> $1) AS score
                FROM chunks
                WHERE document_id = $2
                ORDER BY embedding <=> $1
                LIMIT 1
                """,
                embedding,
                doc_id,
            )
            assert vec_row is not None and vec_row["id"] == chunk_id
            assert vec_row["score"] == pytest.approx(1.0, abs=1e-6)

            # Clean up so re-runs stay deterministic
            await conn.execute("DELETE FROM documents WHERE id = $1", doc_id)
    finally:
        await db_mod.close_pool()


@pytest_skip
async def test_redis_roundtrip() -> None:
    try:
        client = await redis_mod.get_redis()
        await client.set("rag:test:key", b"hello", ex=10)
        value = await client.get("rag:test:key")
        assert value == b"hello"
        await client.delete("rag:test:key")
    finally:
        await redis_mod.close_redis()
