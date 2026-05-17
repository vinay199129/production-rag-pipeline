"""Production-RAG Streamlit chat UI.

Run with::

    API_BASE_URL=http://localhost:8000 API_KEY=dev-key \\
        uv run streamlit run frontend/streamlit_app.py

The app keeps state in ``st.session_state`` and streams responses from
the FastAPI ``/chat`` SSE endpoint via :mod:`frontend.api_client`. It
deliberately does no business logic of its own — every retrieval,
synthesis, and citation decision happens server-side.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, cast

import streamlit as st

from frontend.api_client import FrontendConfig, get_stats, stream_chat

if TYPE_CHECKING:
    from collections.abc import Iterator


def _config() -> FrontendConfig:
    if "_frontend_config" not in st.session_state:
        st.session_state["_frontend_config"] = FrontendConfig.from_env()
    return cast("FrontendConfig", st.session_state["_frontend_config"])


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_query", None)
    st.session_state.setdefault("pending", None)


def _render_sidebar() -> None:
    cfg = _config()
    st.sidebar.title("📚 Corpus")
    if st.sidebar.button("Refresh stats", use_container_width=True):
        st.session_state.pop("_stats_cache", None)

    if "_stats_cache" not in st.session_state:
        st.session_state["_stats_cache"] = get_stats(cfg)
    snapshot: dict[str, Any] = st.session_state["_stats_cache"] or {}

    if not snapshot:
        st.sidebar.warning(f"Could not reach API at `{cfg.base_url}`. Is the FastAPI service up?")
    else:
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Documents", snapshot.get("documents_total", 0))
        col2.metric("Chunks", snapshot.get("chunks_total", 0))
        last = snapshot.get("last_ingested_at")
        if last:
            try:
                ts = dt.datetime.fromisoformat(last.replace("Z", "+00:00"))
                st.sidebar.caption(
                    f"Last ingested: **{ts.strftime('%Y-%m-%d %H:%M UTC')}** "
                    f"({snapshot.get('last_corpus') or '—'})"
                )
            except ValueError:
                st.sidebar.caption(f"Last ingested: {last}")
        cache = snapshot.get("cache") or {}
        hits = cache.get("hits", 0)
        misses = cache.get("misses", 0)
        stores = cache.get("stores", 0)
        total = hits + misses
        hit_rate = (hits / total * 100.0) if total else 0.0
        st.sidebar.markdown("---")
        st.sidebar.subheader("Answer cache")
        c1, c2, c3 = st.sidebar.columns(3)
        c1.metric("Hits", hits)
        c2.metric("Misses", misses)
        c3.metric("Stores", stores)
        st.sidebar.caption(f"Hit rate: **{hit_rate:.1f}%**")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Retrieval")
    st.sidebar.slider("top_k", min_value=1, max_value=20, value=5, key="top_k")
    st.sidebar.toggle("Rerank (Cohere)", value=True, key="rerank")


def _render_citations(citations: list[dict[str, Any]], timings: dict[str, Any]) -> None:
    if not citations and not timings:
        return
    with st.expander(f"📎 {len(citations)} citation(s) · timings"):
        for c in citations:
            idx = c.get("index")
            title = c.get("title") or c.get("source_id") or "(untitled)"
            source = c.get("source_id") or ""
            st.markdown(f"**[{idx}]** {title}  \n`{source}`")
        if timings:
            st.caption("Timings (ms): " + ", ".join(f"{k}={v}" for k, v in timings.items()))


def _stream_tokens(events: Iterator[tuple[str, dict[str, Any]]]) -> Iterator[str]:
    """Adapter for ``st.write_stream``: yields tokens, captures rest in state."""
    citations: list[dict[str, Any]] = []
    timings: dict[str, Any] = {}
    answer = ""
    error: str | None = None

    for event_name, payload in events:
        if event_name == "token":
            text = payload.get("text", "")
            answer += text
            yield text
        elif event_name == "citation":
            citations.append(payload)
        elif event_name == "done":
            answer = payload.get("answer", answer)
            timings = payload.get("timings_ms", {}) or {}
        elif event_name == "error":
            error = payload.get("message", "unknown error")
            yield f"\n\n**Error:** {error}"
            break

    st.session_state["pending"] = {
        "answer": answer,
        "citations": citations,
        "timings": timings,
        "error": error,
    }


def _render_history() -> None:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations(msg.get("citations") or [], msg.get("timings") or {})


def _run_query(query: str) -> None:
    cfg = _config()
    top_k = int(st.session_state.get("top_k", 5))
    rerank = bool(st.session_state.get("rerank", True))
    st.session_state["last_query"] = query
    st.session_state["messages"].append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        stream = stream_chat(query, top_k=top_k, rerank=rerank, config=cfg)
        st.write_stream(_stream_tokens(stream))
        pending = st.session_state.pop("pending", None) or {}
        _render_citations(pending.get("citations") or [], pending.get("timings") or {})

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": pending.get("answer", "") if pending else "",
            "citations": pending.get("citations") if pending else [],
            "timings": pending.get("timings") if pending else {},
        }
    )
    # Stats may have changed (a miss bumps stores) — invalidate the cache.
    st.session_state.pop("_stats_cache", None)


def main() -> None:
    st.set_page_config(page_title="production-rag-pipeline", page_icon="📑", layout="wide")
    _init_state()
    _render_sidebar()

    st.title("📑 production-rag-pipeline")
    st.caption(
        "Hybrid RAG over arxiv-cs.CL — BM25 + pgvector + RRF + Cohere rerank, "
        "streamed citations, semantic cache, Langfuse traces."
    )
    _render_history()

    col_a, _col_b = st.columns([1, 6])
    regenerate = col_a.button(
        "🔁 Regenerate",
        disabled=st.session_state.get("last_query") is None,
        use_container_width=True,
    )
    if regenerate and st.session_state["last_query"]:
        _run_query(st.session_state["last_query"])
        st.rerun()

    query = st.chat_input("Ask a question about the corpus…")
    if query:
        _run_query(query)
        st.rerun()


if __name__ == "__main__":
    main()
