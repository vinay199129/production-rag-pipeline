# Frontend

The production Streamlit chat UI lives in
[`streamlit_app.py`](streamlit_app.py). It streams from the FastAPI
`/chat` SSE endpoint, renders citations in an expander per message,
and shows a corpus-stats sidebar fed by `GET /stats`.

Run locally:

```bash
API_BASE_URL=http://localhost:8000 API_KEY=dev-key \
    uv run streamlit run frontend/streamlit_app.py
```

Modules:

* `streamlit_app.py` — UI layout, session state, render loop.
* `api_client.py` — `httpx`-based wrappers (`get_stats`,
  `stream_chat`) reading config from env.
* `sse.py` — pure-Python SSE parser (`iter_sse_lines`,
  `iter_sse_bytes`) — testable without httpx or Streamlit.

See the README *Frontend* section for configuration and the project
architecture overview.
