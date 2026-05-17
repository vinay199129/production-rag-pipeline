"""SSE serialisation for synthesis events.

``sse-starlette`` expects each yielded item to be a dict with ``event``
and ``data`` keys (it handles the wire framing). This module is the one
place that maps ``SynthEvent`` dataclasses into those dicts, so route
handlers don't need to know the SSE shape and the synthesis layer
doesn't need to know about FastAPI.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.synthesis.stream import SynthEvent


def synth_event_to_sse(event: SynthEvent) -> dict[str, str]:
    """Return the ``{event, data}`` dict for an ``EventSourceResponse`` yield."""
    payload = asdict(event)
    # ``type`` is redundant once the event name is in the SSE frame; keep
    # it inside ``data`` too so non-SSE consumers (logs, websocket later)
    # can still discriminate.
    return {"event": event.type, "data": json.dumps(payload, default=str)}


def error_event(message: str) -> dict[str, str]:
    """SSE frame for unrecoverable errors mid-stream."""
    return {"event": "error", "data": json.dumps({"message": message})}
