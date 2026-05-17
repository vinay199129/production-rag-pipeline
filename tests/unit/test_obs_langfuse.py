"""Unit tests for src/observability/langfuse_client.py.

Uses a mock Langfuse client so the tests never touch a real server.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from src.observability import langfuse_client as obs
from src.settings import get_settings


@pytest.fixture(autouse=True)
def _reset_obs(monkeypatch: pytest.MonkeyPatch) -> None:
    obs.reset_langfuse()
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://test-langfuse:3000")
    get_settings.cache_clear()
    yield
    obs.reset_langfuse()


def _install_mock_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the Langfuse class so init returns a controllable Mock."""
    mock_client = MagicMock(name="LangfuseClient")

    @contextmanager
    def _span_cm(**_: Any):
        yield MagicMock(name="LangfuseSpan")

    mock_client.start_as_current_observation.side_effect = lambda **_: _span_cm()

    mock_module = MagicMock()
    mock_module.Langfuse = MagicMock(return_value=mock_client)
    monkeypatch.setitem(__import__("sys").modules, "langfuse", mock_module)
    return mock_client


def test_disabled_when_keys_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    get_settings.cache_clear()
    obs.reset_langfuse()
    assert obs.get_langfuse() is None
    assert obs.is_enabled() is False


def test_disabled_when_observability_flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "false")
    get_settings.cache_clear()
    obs.reset_langfuse()
    assert obs.get_langfuse() is None


def test_observe_noop_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "false")
    get_settings.cache_clear()
    obs.reset_langfuse()
    with obs.observe("retrieve", input={"q": "x"}) as span:
        span.set_output({"ok": True})
        span.add_metadata(foo="bar")


def test_observe_calls_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _install_mock_client(monkeypatch)

    with obs.observe("retrieve", input={"q": "hi"}, as_type="retriever") as span:
        span.set_output({"chunks": 3})

    mock_client.start_as_current_observation.assert_called_once()
    call_kwargs = mock_client.start_as_current_observation.call_args.kwargs
    assert call_kwargs["name"] == "retrieve"
    assert call_kwargs["as_type"] == "retriever"
    assert call_kwargs["input"] == {"q": "hi"}
    mock_client.update_current_span.assert_called_with(output={"chunks": 3})


def test_score_forwards_to_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _install_mock_client(monkeypatch)

    obs.score("cache_hit", value=1, comment="warm")

    mock_client.score_current_trace.assert_called_once_with(
        name="cache_hit", value=1, comment="warm"
    )


def test_score_silent_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OBSERVABILITY_ENABLED", "false")
    get_settings.cache_clear()
    obs.reset_langfuse()
    obs.score("cache_hit", value=1)  # must not raise


def test_set_trace_io_forwards(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _install_mock_client(monkeypatch)

    obs.set_trace_io(input={"q": "x"}, output={"a": "y"})
    mock_client.set_current_trace_io.assert_called_once_with(input={"q": "x"}, output={"a": "y"})


def test_flush_forwards(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _install_mock_client(monkeypatch)
    obs.flush()
    mock_client.flush.assert_called_once()


def test_observe_swallows_init_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = _install_mock_client(monkeypatch)
    mock_client.start_as_current_observation.side_effect = RuntimeError("boom")
    # observe() must not raise even though the span CM init fails.
    with obs.observe("retrieve") as span:
        span.set_output({"ok": True})


def test_init_failure_falls_back_to_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    fake_mod = MagicMock()
    fake_mod.Langfuse = MagicMock(side_effect=RuntimeError("ctor boom"))
    monkeypatch.setitem(sys.modules, "langfuse", fake_mod)
    obs.reset_langfuse()

    assert obs.get_langfuse() is None
    assert obs.is_enabled() is False
