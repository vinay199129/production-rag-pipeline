"""Smoke tests for the FastAPI app — health and readiness probes."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from src import __version__
from src.api.main import app
from src.storage import db as db_mod
from src.storage import redis_client as redis_mod


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Disable startup migration apply so unit tests don't require a live DB."""

    async def _noop_apply():  # type: ignore[no-untyped-def]
        return []

    monkeypatch.setattr("src.api.main.apply_pending", _noop_apply)
    with TestClient(app) as c:
        yield c


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_ready_returns_200_when_all_deps_healthy(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _ok() -> bool:
        return True

    monkeypatch.setattr(db_mod, "healthcheck", _ok)
    monkeypatch.setattr(redis_mod, "healthcheck", _ok)

    response = client.get("/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["version"] == __version__
    deps = {d["name"]: d["ok"] for d in payload["dependencies"]}
    assert deps == {"postgres": True, "redis": True}


def test_ready_returns_503_when_a_dep_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _ok() -> bool:
        return True

    async def _down() -> bool:
        return False

    monkeypatch.setattr(db_mod, "healthcheck", _ok)
    monkeypatch.setattr(redis_mod, "healthcheck", _down)

    response = client.get("/ready")
    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    deps = {d["name"]: d["ok"] for d in payload["dependencies"]}
    assert deps == {"postgres": True, "redis": False}


def test_openapi_schema_available_in_local(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "production-rag-pipeline"
