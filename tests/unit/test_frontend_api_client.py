"""Unit tests for the frontend HTTP client wrappers."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from frontend.api_client import FrontendConfig, get_stats, stream_chat


def _client_transport(handler):  # type: ignore[no-untyped-def]
    return httpx.MockTransport(handler)


@pytest.fixture
def cfg() -> FrontendConfig:
    return FrontendConfig(base_url="http://test", api_key="k")


def test_frontend_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_BASE_URL", "http://example.com/")
    monkeypatch.setenv("API_KEY", "secret")
    cfg = FrontendConfig.from_env()
    assert cfg.base_url == "http://example.com"
    assert cfg.api_key == "secret"
    assert cfg.headers()["X-API-Key"] == "secret"


def test_frontend_config_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE_URL", raising=False)
    cfg = FrontendConfig.from_env()
    assert cfg.api_key is None
    assert "X-API-Key" not in cfg.headers()


def test_get_stats_returns_payload(monkeypatch: pytest.MonkeyPatch, cfg: FrontendConfig) -> None:
    snapshot = {"documents_total": 7, "chunks_total": 42, "cache": {"hits": 0}}

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/stats"
        return httpx.Response(200, json=snapshot)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr("frontend.api_client.httpx.Client", fake_client)
    assert get_stats(cfg) == snapshot


def test_get_stats_returns_empty_on_error(
    monkeypatch: pytest.MonkeyPatch, cfg: FrontendConfig
) -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        "frontend.api_client.httpx.Client",
        lambda *a, **k: real_client(*a, **{**k, "transport": transport}),
    )
    assert get_stats(cfg) == {}


def test_stream_chat_yields_events(monkeypatch: pytest.MonkeyPatch, cfg: FrontendConfig) -> None:
    body = (
        b'event: token\ndata: {"type": "token", "text": "hi"}\n\n'
        b'event: done\ndata: {"type": "done", "answer": "hi"}\n\n'
    )

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("X-API-Key") == "k"
        assert req.headers.get("Accept") == "text/event-stream"
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        "frontend.api_client.httpx.Client",
        lambda *a, **k: real_client(*a, **{**k, "transport": transport}),
    )

    events = list(stream_chat("hello", config=cfg))
    names = [e[0] for e in events]
    assert names == ["token", "done"]


def test_stream_chat_yields_error_on_non_200(
    monkeypatch: pytest.MonkeyPatch, cfg: FrontendConfig
) -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="too many requests")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        "frontend.api_client.httpx.Client",
        lambda *a, **k: real_client(*a, **{**k, "transport": transport}),
    )

    events = list(stream_chat("q", config=cfg))
    assert len(events) == 1
    name, payload = events[0]
    assert name == "error"
    assert "429" in payload["message"]


def test_stream_chat_converts_transport_errors_to_event(
    monkeypatch: pytest.MonkeyPatch, cfg: FrontendConfig
) -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        "frontend.api_client.httpx.Client",
        lambda *a, **k: real_client(*a, **{**k, "transport": transport}),
    )

    events = list(stream_chat("q", config=cfg))
    assert len(events) == 1
    assert events[0][0] == "error"
    assert "ConnectError" in events[0][1]["message"]
