"""Unit tests for src/api/rate_limit.py."""

from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from src.api.rate_limit import rate_limit, reset_rate_limiter
from src.settings import get_settings


@pytest.fixture(autouse=True)
def _reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    get_settings.cache_clear()
    reset_rate_limiter()


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()

    @app.get("/limited")
    async def limited(_: str = Depends(rate_limit)) -> dict[str, str]:
        return {"status": "ok"}

    return TestClient(app)


def test_first_n_requests_pass_then_429(client: TestClient) -> None:
    headers = {"X-API-Key": "k"}
    for _ in range(3):
        r = client.get("/limited", headers=headers)
        assert r.status_code == 200
    r = client.get("/limited", headers=headers)
    assert r.status_code == 429
    assert "Retry-After" in r.headers
    assert int(r.headers["Retry-After"]) >= 1


def test_different_keys_have_independent_buckets(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Allow two distinct keys by widening the accepted set via two settings runs.
    # The auth layer only accepts settings.api_key, so we exercise two
    # distinct allowed keys by toggling settings between requests.
    monkeypatch.setenv("API_KEY", "k1")
    get_settings.cache_clear()
    for _ in range(3):
        assert client.get("/limited", headers={"X-API-Key": "k1"}).status_code == 200
    assert client.get("/limited", headers={"X-API-Key": "k1"}).status_code == 429

    monkeypatch.setenv("API_KEY", "k2")
    get_settings.cache_clear()
    # k2 has its own fresh bucket
    assert client.get("/limited", headers={"X-API-Key": "k2"}).status_code == 200
