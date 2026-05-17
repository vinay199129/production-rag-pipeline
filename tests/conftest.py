"""Shared pytest config / fixtures.

Ensures every unit test starts with empty cached settings so env-var
monkeypatching is honoured.
"""

from __future__ import annotations

import pytest
from src.settings import get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> None:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
