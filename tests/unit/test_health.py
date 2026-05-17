"""Smoke tests for the FastAPI app — Phase 9.0 bootstrap verification."""

from __future__ import annotations

from fastapi.testclient import TestClient
from src import __version__
from src.api.main import app


def test_health_endpoint_returns_ok() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload == {"status": "ok", "version": __version__}


def test_ready_endpoint_returns_ready() -> None:
    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_openapi_schema_available_in_local() -> None:
    client = TestClient(app)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "production-rag-pipeline"
