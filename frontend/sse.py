"""Server-Sent Events parser used by the Streamlit frontend.

The FastAPI ``/chat`` endpoint emits SSE frames shaped like::

    event: token
    data: {"type": "token", "text": "hello"}

    event: citation
    data: {"type": "citation", "index": 1, "chunk_id": "...", "source_id": "...", "title": "..."}

    event: done
    data: {"type": "done", "answer": "...", "citations": [...], "timings_ms": {...}}

This module implements an ``iter_sse`` generator that consumes a stream
of raw text lines (or chunks) and yields ``(event_name, payload)``
tuples, parsing each ``data:`` field as JSON. Keeping the parser
separate from the HTTP client makes it trivial to unit test against
hand-crafted byte streams.

The parser follows the SSE wire format (https://html.spec.whatwg.org/
multipage/server-sent-events.html#parsing-an-event-stream):

* lines starting with ``:`` are comments and ignored
* ``event: NAME`` sets the event name for the next dispatch
* ``data: VALUE`` lines accumulate (joined with ``\\n``)
* a blank line dispatches the buffered event and resets the buffer
* ``event`` defaults to ``"message"`` between dispatches
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

log = logging.getLogger(__name__)

_DEFAULT_EVENT = "message"


def iter_sse_lines(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse SSE-formatted ``lines`` into ``(event_name, payload)`` pairs.

    ``lines`` should already be split on newlines (trailing ``\\r``
    tolerated). Lines whose ``data:`` payload is not valid JSON are
    skipped with a warning so a malformed frame can't crash the UI
    mid-stream.
    """
    event_name = _DEFAULT_EVENT
    data_lines: list[str] = []

    for raw in lines:
        line = raw.rstrip("\r\n")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                try:
                    yield event_name, json.loads(payload)
                except json.JSONDecodeError:
                    log.warning("dropping malformed SSE data: %r", payload)
            event_name = _DEFAULT_EVENT
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())

    if data_lines:
        payload = "\n".join(data_lines)
        try:
            yield event_name, json.loads(payload)
        except json.JSONDecodeError:
            log.warning("dropping malformed SSE data at EOF: %r", payload)


def iter_sse_bytes(
    chunks: Iterable[bytes], encoding: str = "utf-8"
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream-decode ``chunks`` into SSE events.

    Buffers across chunk boundaries so an event split mid-line (a
    routine occurrence with chunked-transfer responses) is still parsed
    correctly. Pass an iterable produced by ``httpx.Response.iter_bytes``.
    """
    buffer = ""
    event_name = _DEFAULT_EVENT
    data_lines: list[str] = []

    def _dispatch() -> Iterator[tuple[str, dict[str, Any]]]:
        if data_lines:
            payload = "\n".join(data_lines)
            try:
                yield event_name, json.loads(payload)
            except json.JSONDecodeError:
                log.warning("dropping malformed SSE data: %r", payload)

    for chunk in chunks:
        buffer += chunk.decode(encoding, errors="replace")
        while True:
            idx = buffer.find("\n")
            if idx == -1:
                break
            line, buffer = buffer[:idx].rstrip("\r"), buffer[idx + 1 :]
            if line == "":
                yield from _dispatch()
                event_name = _DEFAULT_EVENT
                data_lines = []
            elif line.startswith(":"):
                continue
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].lstrip())

    # Final flush — trailing buffer treated as one more line, then dispatch.
    if buffer:
        line = buffer.rstrip("\r")
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())
    yield from _dispatch()
