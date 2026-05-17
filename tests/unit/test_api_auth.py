"""Unit tests for src/api/auth.py."""

from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from src.api.auth import require_api_key
from src.settings import get_settings


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("API_KEY", "test-key-123")
    get_settings.cache_clear()
    app = FastAPI()

    @app.get("/protected")
    async def protected(_: str = Depends(require_api_key)) -> dict[str, str]:
        return {"status": "ok"}

    return TestClient(app)


def test_missing_api_key_returns_401(client: TestClient) -> None:
    r = client.get("/protected")
    assert r.status_code == 401
    assert "X-API-Key" in r.json()["detail"]
    assert r.headers.get("WWW-Authenticate") == "ApiKey"


def test_wrong_api_key_returns_403(client: TestClient) -> None:
    r = client.get("/protected", headers={"X-API-Key": "nope"})
    assert r.status_code == 403


def test_correct_api_key_passes(client: TestClient) -> None:
    r = client.get("/protected", headers={"X-API-Key": "test-key-123"})
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
