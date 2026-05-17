"""HTTP client wrappers used by the Streamlit frontend.

Thin layer over ``httpx`` so the UI module stays focused on layout.
Keeps configuration in one place: the API base URL and the API key are
read from environment variables (or Streamlit ``secrets``) once at
module load.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from frontend.sse import iter_sse_bytes

if TYPE_CHECKING:
    from collections.abc import Iterator

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:8000"


def _default_timeout() -> httpx.Timeout:
    return httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)


@dataclass(frozen=True, slots=True)
class FrontendConfig:
    """Frontend HTTP settings resolved from environment."""

    base_url: str
    api_key: str | None
    timeout: httpx.Timeout = field(default_factory=_default_timeout)

    @classmethod
    def from_env(cls) -> FrontendConfig:
        return cls(
            base_url=os.environ.get("API_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            api_key=os.environ.get("API_KEY") or None,
        )

    def headers(self) -> dict[str, str]:
        h = {"Accept": "text/event-stream"}
        if self.api_key:
            h["X-API-Key"] = self.api_key
        return h


def get_stats(config: FrontendConfig | None = None) -> dict[str, Any]:
    """Fetch ``GET /stats``; returns ``{}`` on any failure."""
    cfg = config or FrontendConfig.from_env()
    try:
        with httpx.Client(base_url=cfg.base_url, timeout=cfg.timeout) as client:
            resp = client.get("/stats")
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data
    except Exception as exc:
        log.warning("failed to fetch /stats: %s", exc)
        return {}


def stream_chat(
    query: str,
    *,
    top_k: int = 5,
    rerank: bool = True,
    config: FrontendConfig | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream chat events from ``POST /chat`` as ``(event_name, payload)``.

    Yields tuples until the server closes the connection. Exceptions
    are converted into a final ``("error", {...})`` event so the UI
    layer can keep its render path consistent (no try/except around the
    consumer loop).
    """
    cfg = config or FrontendConfig.from_env()
    payload = {"query": query, "top_k": top_k, "rerank": rerank}
    try:
        with (
            httpx.Client(
                base_url=cfg.base_url, timeout=cfg.timeout, headers=cfg.headers()
            ) as client,
            client.stream("POST", "/chat", json=payload) as resp,
        ):
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")
                yield (
                    "error",
                    {"message": f"HTTP {resp.status_code}: {body[:200]}"},
                )
                return
            yield from iter_sse_bytes(resp.iter_bytes())
    except httpx.HTTPError as exc:
        yield "error", {"message": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        log.exception("stream_chat failed")
        yield "error", {"message": f"{type(exc).__name__}: {exc}"}
