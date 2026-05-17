"""Unit tests for the SSE parser used by the Streamlit frontend."""

from __future__ import annotations

from collections.abc import Iterable

import pytest
from frontend.sse import iter_sse_bytes, iter_sse_lines


def _split(text: str) -> Iterable[str]:
    # Split keeping no trailing newline — emulates a typical iter_lines source.
    return text.split("\n")


def test_iter_sse_lines_parses_single_event() -> None:
    raw = 'event: token\ndata: {"type": "token", "text": "hi"}\n\n'
    events = list(iter_sse_lines(_split(raw)))
    assert events == [("token", {"type": "token", "text": "hi"})]


def test_iter_sse_lines_default_event_is_message() -> None:
    raw = 'data: {"k": 1}\n\n'
    events = list(iter_sse_lines(_split(raw)))
    assert events == [("message", {"k": 1})]


def test_iter_sse_lines_ignores_comments_and_unknown_fields() -> None:
    raw = ': this is a heartbeat\nevent: token\nid: 99\ndata: {"type": "token", "text": "x"}\n\n'
    events = list(iter_sse_lines(_split(raw)))
    assert events == [("token", {"type": "token", "text": "x"})]


def test_iter_sse_lines_handles_multiple_events() -> None:
    raw = (
        'event: token\ndata: {"text": "a"}\n\n'
        'event: token\ndata: {"text": "b"}\n\n'
        'event: done\ndata: {"answer": "ab"}\n\n'
    )
    events = list(iter_sse_lines(_split(raw)))
    names = [e[0] for e in events]
    assert names == ["token", "token", "done"]
    assert events[-1][1]["answer"] == "ab"


def test_iter_sse_lines_drops_malformed_json(caplog: pytest.LogCaptureFixture) -> None:
    raw = 'event: token\ndata: not-json\n\nevent: token\ndata: {"x": 1}\n\n'
    with caplog.at_level("WARNING", logger="frontend.sse"):
        events = list(iter_sse_lines(_split(raw)))
    assert events == [("token", {"x": 1})]
    assert any("malformed" in r.getMessage().lower() for r in caplog.records)


def test_iter_sse_lines_flushes_event_without_trailing_blank() -> None:
    raw = 'event: token\ndata: {"text": "tail"}'
    events = list(iter_sse_lines(raw.split("\n")))
    assert events == [("token", {"text": "tail"})]


def test_iter_sse_lines_strips_carriage_returns() -> None:
    raw = 'event: token\r\ndata: {"text": "crlf"}\r\n\r\n'
    events = list(iter_sse_lines(raw.split("\n")))
    assert events == [("token", {"text": "crlf"})]


def test_iter_sse_bytes_handles_split_chunks() -> None:
    full = b'event: token\ndata: {"text": "hello"}\n\nevent: done\ndata: {"answer": "hello"}\n\n'
    # Slice into many small chunks at arbitrary boundaries.
    chunks = [full[i : i + 7] for i in range(0, len(full), 7)]
    events = list(iter_sse_bytes(chunks))
    assert events == [
        ("token", {"text": "hello"}),
        ("done", {"answer": "hello"}),
    ]


def test_iter_sse_bytes_decodes_utf8() -> None:
    full = 'event: token\ndata: {"text": "héllo"}\n\n'.encode()
    events = list(iter_sse_bytes([full]))
    assert events == [("token", {"text": "héllo"})]


def test_iter_sse_bytes_handles_empty_input() -> None:
    assert list(iter_sse_bytes([])) == []


def test_iter_sse_bytes_emits_final_event_without_blank_line() -> None:
    full = b'event: done\ndata: {"answer": "x"}'
    events = list(iter_sse_bytes([full]))
    assert events == [("done", {"answer": "x"})]
