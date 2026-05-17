"""Unit tests for the asyncpg DSN helper."""

from __future__ import annotations

import pytest
from src.settings import Settings, get_settings
from src.storage import db as db_mod


def test_asyncpg_dsn_built_from_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "pg.local")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    monkeypatch.setenv("POSTGRES_DB", "rag")
    monkeypatch.setenv("POSTGRES_USER", "rag")
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cret")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_settings.cache_clear()

    dsn = db_mod._asyncpg_dsn()
    assert dsn == "postgresql://rag:s3cret@pg.local:6543/rag"


def test_asyncpg_dsn_strips_sqlalchemy_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@h:5432/d")
    get_settings.cache_clear()
    dsn = db_mod._asyncpg_dsn()
    assert dsn == "postgresql://u:p@h:5432/d"


def test_settings_effective_redis_url_default() -> None:
    s = Settings()
    assert s.effective_redis_url == f"redis://{s.redis_host}:{s.redis_port}/{s.redis_db}"
