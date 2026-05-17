"""Settings smoke tests — Phase 9.0."""

from __future__ import annotations

from src.settings import Settings, get_settings


def test_settings_defaults_smoke() -> None:
    """Defaults should construct without error and expose derived URLs."""
    settings = Settings()
    assert settings.app_env == "local"
    assert "postgresql+asyncpg://" in settings.effective_database_url
    assert settings.effective_redis_url.startswith("redis://")


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
