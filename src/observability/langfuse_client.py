"""Langfuse instrumentation facade.

The rest of the codebase tracks spans through this module so that:

* Langfuse is **optional**. When keys are not configured or
  ``observability_enabled`` is false, every helper short-circuits to a
  no-op — the application never crashes because the observability
  backend is unavailable.
* OpenTelemetry context (used by Langfuse 4.x under the hood) is
  inherited across ``await`` boundaries automatically, so a top-level
  ``observe("chat")`` span in the route handler becomes the parent of
  any ``observe("retrieve")`` opened deeper in the call stack — even
  though the latter runs inside ``asyncio.create_task``.
* Errors from Langfuse never propagate. A misbehaving collector must
  never bring down the API.

Typical usage::

    with langfuse.observe("retrieve", input={"query": q}) as span:
        result = await hybrid_retrieve(q)
        span.set_output({"chunks": len(result.chunks)})

    langfuse.score("cache_hit", value=1)
    langfuse.flush()  # at request end
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

from src.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator

log = logging.getLogger(__name__)

ObservationType = Literal[
    "span",
    "generation",
    "embedding",
    "agent",
    "tool",
    "chain",
    "retriever",
    "evaluator",
    "guardrail",
]

# Module-level singleton. ``None`` means "observability disabled / not
# configured / failed to initialise". We do NOT raise on init failures.
_client: Any | None = None
_initialised: bool = False


# ---------------------------------------------------------------------------
# Client lifecycle
# ---------------------------------------------------------------------------


def get_langfuse() -> Any | None:
    """Return the cached Langfuse client, or ``None`` if disabled."""
    global _client, _initialised
    if _initialised:
        return _client

    _initialised = True
    settings = get_settings()
    if not settings.observability_enabled:
        log.debug("observability disabled by setting")
        _client = None
        return None
    public = settings.langfuse_public_key.get_secret_value()
    secret = settings.langfuse_secret_key.get_secret_value()
    if not public or not secret:
        log.debug("langfuse keys not configured; observability is a no-op")
        _client = None
        return None
    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=public,
            secret_key=secret,
            host=settings.langfuse_host,
        )
        log.info("langfuse client initialised host=%s", settings.langfuse_host)
    except Exception:
        log.exception("langfuse client init failed; tracing disabled")
        _client = None
    return _client


def is_enabled() -> bool:
    """``True`` iff a Langfuse client is configured and ready."""
    return get_langfuse() is not None


def reset_langfuse() -> None:
    """Drop the cached client. Tests call this between cases."""
    global _client, _initialised
    if _client is not None:
        try:
            _client.shutdown()
        except Exception:
            log.exception("langfuse shutdown failed during reset")
    _client = None
    _initialised = False


def flush() -> None:
    """Flush queued events. Safe to call from request finalisers."""
    client = get_langfuse()
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        log.exception("langfuse flush failed")


# ---------------------------------------------------------------------------
# Span / trace helpers
# ---------------------------------------------------------------------------


class _NoopSpan:
    """Returned in place of a real LangfuseSpan when observability is off."""

    def set_output(self, output: Any) -> None:
        return

    def add_metadata(self, **_: Any) -> None:
        return

    def update(self, **_: Any) -> None:
        return


class _ObserveHandle:
    """Thin wrapper around a Langfuse span with fail-open semantics."""

    __slots__ = ("_client", "_span")

    def __init__(self, client: Any, span: Any) -> None:
        self._client = client
        self._span = span

    def set_output(self, output: Any) -> None:
        try:
            self._client.update_current_span(output=output)
        except Exception:
            log.exception("langfuse update_current_span failed")

    def add_metadata(self, **kwargs: Any) -> None:
        if not kwargs:
            return
        try:
            self._client.update_current_span(metadata=kwargs)
        except Exception:
            log.exception("langfuse update_current_span(metadata) failed")

    def update(self, **kwargs: Any) -> None:
        if not kwargs:
            return
        try:
            self._client.update_current_span(**kwargs)
        except Exception:
            log.exception("langfuse update_current_span(**kw) failed")


@contextmanager
def observe(
    name: str,
    *,
    input: Any = None,
    as_type: ObservationType = "span",
    **metadata: Any,
) -> Iterator[_ObserveHandle | _NoopSpan]:
    """Open a Langfuse observation. No-op when observability is disabled.

    Nested calls automatically attach as children of the surrounding span
    (Langfuse uses OpenTelemetry context which propagates across asyncio
    awaits — no manual plumbing required).
    """
    client = get_langfuse()
    if client is None:
        yield _NoopSpan()
        return
    try:
        cm = client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=input,
            metadata=metadata or None,
        )
    except Exception:
        log.exception("langfuse start_as_current_observation(%s) failed", name)
        yield _NoopSpan()
        return
    try:
        with cm as span:
            yield _ObserveHandle(client, span)
    except Exception:
        # The application raised inside the with-block. Langfuse marks
        # the span as errored automatically (via OTEL semantics) — we
        # just re-raise so the caller's error path is preserved.
        raise


def set_trace_io(*, input: Any = None, output: Any = None) -> None:
    """Set inputs/outputs on the *trace* (the root observation)."""
    client = get_langfuse()
    if client is None:
        return
    try:
        client.set_current_trace_io(input=input, output=output)
    except Exception:
        log.exception("langfuse set_current_trace_io failed")


def score(
    name: str,
    value: float | str,
    *,
    comment: str | None = None,
) -> None:
    """Attach a score to the *current* trace."""
    client = get_langfuse()
    if client is None:
        return
    try:
        client.score_current_trace(name=name, value=value, comment=comment)
    except Exception:
        log.exception("langfuse score_current_trace(%s) failed", name)


def update_current_output(output: Any) -> None:
    """Convenience: write ``output`` to the current span without nesting."""
    client = get_langfuse()
    if client is None:
        return
    try:
        client.update_current_span(output=output)
    except Exception:
        log.exception("langfuse update_current_span(output) failed")
