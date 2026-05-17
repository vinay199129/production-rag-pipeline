# Lessons learned

> Filled in as each phase completes. Empty during Phase 9.0.

## Phase 9.1 — Storage layer

- **Migration**: `001_init.sql` enables `vector` + `pg_trgm`, creates `documents`,
  `chunks` (with `embedding vector(1024)` and a STORED weighted `tsv` tsvector),
  and `ingestion_runs`. Indexes: HNSW on the embedding column, GIN on the
  tsvector, b-tree on `documents.published_at`, GIN/jsonb_path on metadata.
- **Single-table embeddings**: kept the embedding and tsvector colocated on
  `chunks` to avoid joins on the retrieval hot path. The plan listed them as
  logical entities, not separate tables.
- **Migration runner**: `src/storage/migrations.py` uses a one-off direct
  asyncpg connection (not the pooled one) to avoid a chicken-and-egg with
  pgvector codec registration. Pool's `init` hook tolerates a missing `vector`
  type so the pool can be created safely even before migrations run.

## Phase 9.2 — Ingestion pipeline

- **Contextual chunking, the cheap version**: Anthropic's contextual retrieval
  pattern asks an LLM to rewrite each chunk *with* its document context, which
  is excellent and very expensive (~1 cache-read per chunk per ingest). The
  pipeline ships a structured `Document / Summary / Section` prefix instead —
  one LLM call per document for the summary, then deterministic prefixes per
  chunk. The same prefix flows into the `tsv` GENERATED column (weight A) so
  BM25 benefits too. A per-chunk LLM strategy can be added behind a flag later.
- **Strict fakes for hermetic tests**: `FakeEmbedder` (sha256-seeded, unit-norm
  numpy) and `USE_FAKE_SUMMARIZER` let the full ingest → chunk → embed →
  persist → search round-trip run with zero external API calls. The integration
  test generates synthetic PDFs with PyMuPDF at `tmp_path` so no binary
  fixtures live in the repo.
- **Per-document parallelism, intra-document batching**: `asyncio.TaskGroup`
  with a `Semaphore(INGESTION_CONCURRENCY=8)` keeps the failure blast radius
  at one document while the embedder still batches its calls (Voyage 3 prefers
  batches up to 128). Re-ingest is idempotent: `documents` is upserted by
  `source_id`, `chunks` are wiped + bulk-reinserted inside one transaction.
- **`ASYNC240` lesson**: ruff's async lints (correctly) flag `Path.mkdir()`
  inside an `async def`. Wrapping in `asyncio.to_thread` is the cheap fix and
  keeps the event loop free of even short blocking syscalls.

## Phase 9.3 — Hybrid retrieval

- **Pipeline shape**: rewrite (decompose + HyDE) → per-sub-question BM25 ∥
  single-vector-on-HyDE-expansion → RRF fuse → optional rerank. BM25 fan-out
  per sub-question gives multi-hop questions more lexical surface area; vector
  retrieval runs once on the HyDE paragraph since HyDE already fuses semantics.
- **RRF that survives ties**: `1 / (k + rank + 1)` with `k=60`, tie-break on
  `(−score, earliest_original_rank, str(chunk_id))`. The string-id tiebreaker
  is required for determinism — two chunks with identical scores would
  otherwise flap between runs and break golden eval diffs.
- **Cohere-or-fake reranker**: `build_reranker()` returns `CohereReranker` when
  a key is configured and `USE_FAKE_RERANKER!=true`, otherwise `FakeReranker`
  (identity, retags `source="rerank"`). The Protocol means the pipeline never
  branches on which one it has — same surface, swappable implementation, the
  fake one is what makes 56 unit tests + 3 integration tests run with zero
  external calls.
- **Graceful LLM fallbacks for the rewriter**: `expand_for_vector` /
  `decompose` both check `_llm_unavailable()` (no key OR `USE_FAKE_REWRITER`)
  and return the identity (`query` / `[query]`). Means the retrieval pipeline
  composes end-to-end in CI without ever invoking Anthropic.
- **`CROSS JOIN LATERAL` red herring**: first guess for the integration test
  failure was the `LATERAL plainto_tsquery(...) AS q` aliasing in the BM25 SQL.
  Replaced it with `plainto_tsquery('english', $1)` inlined twice — cleaner
  anyway, but **not** the actual bug.
- **The real bug — PDF text rendering off-page**: the test fixture used
  `page.insert_text((72, 72), text, ...)`, which does **not** wrap. Only the
  first visible line landed inside the page; the body that contained "scaled
  dot-product attention" rendered off-canvas and was silently dropped by the
  parser. Chunks had only the title + abstract + conclusion, so BM25 had no
  body text to match against. Switching to `page.insert_textbox(rect, text)`
  with the page margins fixed it instantly. Lesson: when an integration test
  fails on a "no hits" assertion, dump the chunk content before debugging the
  query path.

## Phase 9.4 — Streaming synthesis with citations

- **One source of citation truth**: `prompt.py` produces the *only* numbered
  citation map (1..N over the retrieved chunks). Every downstream stage
  (stream, citation events, done payload) refers to those indices. The model
  never sees chunk_ids, ranks, or scores — only the title + source_id + body
  text — so it cannot leak internals and cannot invent a "magic" index that
  happens to match a uuid.
- **`SynthEvent` discriminated union**: tokens stream as `TokenEvent`,
  validated citations follow as `CitationEvent`, terminal `DoneEvent` carries
  the cleaned answer and stage timings. Mapping cleanly to SSE later (in
  Phase 9.5) is `event: token / data: {text: …}` etc — no SSE shape leaks
  into the synthesizer itself.
- **Hallucinated-citation defence as a regex, not a prompt**: the prompt
  asks the model to behave, `strip_invalid_citations` enforces it. Groups
  like `[1, 7, 2]` with valid `{1, 2}` reduce to `[1, 2]`; entirely-invalid
  groups (`[7]`) are removed along with their adjacent whitespace so the
  surrounding prose stays readable. Sentinel-based replacement
  (`\x00DROP\x00`) makes the whitespace cleanup a single deterministic pass.
- **Cite-only-what-you-used**: `used_citations(text, citation_map)` walks
  the cleaned answer and returns Citations only for indices that actually
  appear, sorted + de-duped. Sources retrieved but never referenced in the
  text are dropped from the rendered citation footer — keeps the UI honest.
- **Deterministic fake synthesizer**: `USE_FAKE_SYNTHESIZER=true` (or no
  Anthropic key) substitutes an in-process generator that echoes the first
  sentence of each chunk with a `[i]` marker and streams it in 8-char
  chunks. This is what makes the integration test (and CI) cover
  retrieve → synth → cite end-to-end without ever calling Anthropic.

## Phase 9.5 — FastAPI /chat SSE endpoint

- **Three small layers, one route**: `auth.require_api_key` ➜
  `rate_limit.rate_limit` (Depends on auth) ➜ `chat.chat` (Depends on
  rate_limit). Endpoints opt into both with a single `Depends(rate_limit)`
  because the auth dependency is transitive. Tests can swap any layer
  without touching the others.
- **`hmac.compare_digest` for the API key**: the obvious string `==` is a
  timing oracle. The cost of switching is one import — there is no excuse.
- **Token bucket with lazy keys**: `_buckets[key]` is created on first hit,
  refilled at `capacity/60` tokens per second (per-minute quota expressed
  as a continuous rate so a burst of N≤capacity goes through and the
  long-run average matches the quota). `reset_rate_limiter()` is exported
  purely for tests — production never needs it.
- **SSE without coupling**: `sse.synth_event_to_sse(event)` is the *only*
  place that knows about both `SynthEvent` dataclasses and sse-starlette's
  `{event, data}` dict shape. The route handler maps 1:1 over the
  synthesis stream and never imports `dataclasses.asdict`; the synthesis
  layer never imports FastAPI. The `type` field is duplicated inside the
  JSON `data` so non-SSE consumers (logs, eventual websocket bridge) can
  still discriminate.
- **Mid-stream errors become events, not HTTP failures**: the response
  status is already 200 by the time tokens start flowing. Raising would
  truncate the SSE connection awkwardly. The route catches and emits a
  terminal `error` frame instead — the client sees a clean stream that
  ends with `{event: error, data: {message: …}}`.
- **`TestClient` doesn't share an event loop with async fixtures**. The
  first attempt at the integration test hit "Future attached to a
  different loop" because `_seeded_db` created the asyncpg pool in
  pytest-asyncio's loop and `TestClient` ran the ASGI app in its own
  AnyIO loop. Switching to `httpx.AsyncClient(transport=ASGITransport(app))`
  inside an async test puts the pool acquire and the ASGI handler on the
  same loop. Lesson: any test that mixes an async fixture creating
  long-lived resources with an HTTP client should use `httpx.AsyncClient`
  not `fastapi.TestClient`.

## Phase 9.6 — Semantic answer cache

- **Embed-then-scan, not vector-DB-as-cache**: with a portfolio-scale
  corpus the cache holds tens of entries at most, so the lookup is a
  plain `SCAN MATCH rag:answer-cache:*` followed by an in-process cosine
  comparison against each stored embedding. No HNSW, no Redis search
  module, no extra index to keep in sync — and the same answer vector
  bytes (`float32` base64) round-trip without precision loss.
- **Reuse the corpus embedder**: `build_cache()` calls `build_embedder()`,
  so cache hits use whichever provider produced the corpus embeddings.
  This means switching embedding models implicitly invalidates the cache
  (vectors aren't comparable across models) — exactly the behaviour you
  want, with zero version-tagging code.
- **Decoded payloads must always re-normalise**: the L2-norm of a stored
  vector may drift by ~1e-7 after a base64 round-trip. Re-normalising on
  the read path makes the dot-product an honest cosine and keeps the
  `>= threshold` check stable.
- **Replay a cached answer as a synthetic stream**: instead of inventing
  a new "cache" SSE event, the route slices the cached answer into 32-char
  `TokenEvent`s and re-emits the stored `CitationEvent`s + a `DoneEvent`
  carrying `timings_ms.cache_similarity`. Clients see the exact same
  shape on hit vs. miss; only the timings betray the difference. Means
  the Streamlit frontend (Phase 9.8) does not need a separate code path.
- **Fail-open on cache errors**: `lookup()` and `store()` wrap every
  Redis interaction in `try / except` and log + fall through to "miss"
  on failure. A cache outage must never take the `/chat` endpoint down —
  the cache is an optimisation, not a hard dependency.
- **The Redis singleton is loop-bound**: `redis.asyncio.Redis` ties its
  connection pool to whichever event loop first awaited it. pytest-asyncio
  spins a fresh loop per test, so the second integration test that hit
  the cache crashed with `Event loop is closed` mid-`SCAN`. Fix:
  `_force_fakes` resets `src.storage.redis_client._redis = None` before
  each test, and the cache-clearing fixture drops the singleton at the
  end *without* awaiting `aclose()` (the loop is already on its way out).
  Same hazard applies to any module-level async client — pool it
  per-test or reset before each test.

## Phase 9.7 — Observability (Langfuse instrumentation + RAGAS scorer)

- **A thin facade is worth the boilerplate.** Every call site goes
  through src.observability.langfuse_client — never imports
  `langfuse` directly. That gives one place to (a) handle a missing
  SDK / missing keys / network failure with `try` → no-op, (b) swap
  the SDK out for a `MagicMock` in integration tests, and (c)
  centralise the choice of `as_type` strings (`chain` /
  `retriever` / `generation` /...). Hot paths now read
  `with obs.observe("retrieve", as_type="retriever") as span: ...`
  which is hard to misuse and trivial to remove if we ever switch
  vendors.
- **OTEL context propagates across `await` for free.** Langfuse SDK
  v4 uses OpenTelemetry under the hood, so
  `start_as_current_observation` is a *sync* context manager that
  still parents correctly when child spans are opened from deep inside
  an async generator (`event_stream` in the chat route). No
  `contextvars` plumbing, no manual `trace_id` passing — the parent
  `chat` span sees `rewrite` / `retrieve` / `synthesize` as
  children automatically. Tested with a `MagicMock` SDK that records
  span names in order.
- **Fail-open every single call.** A telemetry outage must never take
  down the API. The facade wraps every SDK call in
  `try / except Exception` + `log.exception` and returns
  `_NoopSpan` whenever the client is `None`. The unit suite covers
  the disabled path, the init-failure path, *and* the live path with a
  mock client so all three branches stay honest.
- **Score the cache hit, score everything.** The chat route emits
  `score_current_trace("cache_hit", value=0|1)` per request, so cache
  effectiveness shows up on the same dashboard as latency and token
  cost. The offline RAGAS scorer adds `faithfulness` on a delay —
  separating the cheap-and-online dimensions (latency, cache, cost)
  from the expensive-and-offline ones (LLM-graded faithfulness) keeps
  the hot path fast.
- **Inline vs. offline evaluation is a real architectural choice.**
  Running RAGAS during `/chat` would double the latency and triple
  the cost. Instead, `src/observability/ragas_scorer.py` is a Typer
  CLI that pulls the last *N* traces from Langfuse, scores them in
  batch via `ragas.evaluate`, and writes the score back through
  `client.create_score`. It is the kind of job a nightly cron or a
  Fly machine on a schedule should run — not a per-request hook.
- **Deferred heavy imports keep unit tests fast.** `ragas` pulls in
  `langchain`, `langchain_core`, `datasets`, etc. — several
  hundred milliseconds of import time. `RagasFaithfulnessScorer`
  imports them inside `score()` instead of at module top level, so
  the unit tests that only exercise `FakeFaithfulnessScorer` import
  in tens of milliseconds. Same trick already used in
  `query_rewriter.py` and `reranker.py` for `anthropic` /
  `cohere`; standardise on it.
- **SDK / server version skew is a known hazard.** The
  `docker-compose.yml` pins `langfuse/langfuse:2` but the installed
  Python client is `langfuse==4.6.1`. The v4 client talks to the v2
  server via the stable public HTTP API — fine for now — but a future
  bump on either side could break `client.api.trace.list(...)` shape.
  Mitigation: the integration test uses a mock client (no real server
  required), and the RAGAS scorer treats every field as optional in
  `_trace_to_sample` so a schema drift degrades to "skip this
  trace" rather than a crash.

## Phase 9.8 - Streamlit frontend

- **Separate the SSE parser from the HTTP client.** `frontend/sse.py`
  is a pure-Python generator that turns `Iterable[bytes]` (or
  `Iterable[str]`) into `(event_name, payload)` tuples - no
  httpx, no Streamlit, no async. That makes it trivial to unit-test
  with hand-crafted byte streams sliced at awkward boundaries, and it
  means the same parser can power a future React/HTMX client without
  rewriting the framing logic.
- **Buffer SSE across chunk boundaries.** A naive parser that splits
  each `httpx` chunk on newlines and dispatches immediately drops
  half of every event because servers love to flush mid-line. The
  fix is a single rolling buffer plus state (current event_name +
  accumulated data lines); only blank lines trigger dispatch. The
  unit test that slices a 100-byte body into 7-byte chunks would have
  caught this in production the hard way.
- **Streamlit `st.write_stream` takes a generator of strings.** The
  trick is that the generator's side effects (mutating
  `st.session_state`) run inline, so capturing the final `done`
  frame's answer / citations / timings just requires writing them
  into session state from inside the adapter and reading them back
  after `write_stream` returns. No callbacks, no globals.
- **Frontend stats endpoint must be fail-open.** `GET /stats`
  catches every database exception and degrades to zero counts +
  in-process cache snapshot. A status panel that 503s during a brief
  Postgres blip is worse than one that shows stale zeros - the panel
  exists *because* operators want to know if something is wrong, and
  the way they look is the page itself, which has to load.
- **Streamlit + `from __future__ import annotations` interaction.**
  Pydantic `BaseModel` (used by the `/stats` response) resolves
  annotations via `get_type_hints` at class-creation time, which
  needs the symbols importable at runtime. Moving
  `from datetime import datetime` into a `TYPE_CHECKING` block
  breaks the schema with `NameError`. Keep runtime imports for
  Pydantic-touched types; only `collections.abc.Iterator` /
  `Iterable` (consumed only by mypy) can safely live in the
  type-checking branch.
- **Frozen dataclasses can't take `httpx.Timeout` as a class-level
  default**: `ValueError: mutable default ... is not allowed: use
  default_factory`. Fix with `field(default_factory=...)` - one
  more reason to always reach for `field()` when a default isn't
  `None` / a tuple / a primitive.
- **Decoupling the regenerate button from the input box** is what
  finally made the UX feel right. A regenerate button that pushes a
  new user message would double the chat history; instead, we keep
  `last_query` in `st.session_state` and rerun it as if the user
  retyped it - same code path, no duplicate history. The button is
  disabled until the first query is sent, so the UI never offers a
  meaningless action.

## Phase 9.9 - Evaluation suite

- **Drive the API through ASGI, not over the network.** The eval
  runner uses `httpx.ASGITransport` to call `/chat` in-process.
  That cuts a uvicorn process out of CI, keeps the FastAPI lifespan
  semantics intact, and lets the same code path run under
  `pytest-asyncio` as a regular test. The runner is also faster
  because there is no TCP handshake / event-loop bridge per request.
- **Snapshot files are PR artefacts, not blobs.** Every eval result
  is written as pretty-printed JSON (`indent=2`) sorted in a stable
  order. Reviewers can read the diff in a PR comment and ask "why did
  q014 go from 0.82 to 0.61?" without having to download an artefact.
  Per-result `latency_ms` is rounded to 0.01 and scores to 0.0001 to
  keep diffs focused on signal rather than noise.
- **Two scorers, one interface.** `FakeFaithfulnessScorer` and
  `RagasFaithfulnessScorer` share the same async `score(samples)`
  Protocol from Phase 9.7. The eval runner picks the fake when
  `USE_FAKE_RAGAS=true` or no LLM key is set, falls through to
  RAGAS otherwise, and *both backends* return `faithfulness`
  + `answer_relevancy` keys so the snapshot shape is identical
  across environments. The CI regression check does not need to
  know which scorer ran.
- **Regression check has to handle new metrics.** When the team adds
  a new RAGAS metric, it should appear in candidate snapshots before
  it appears in baselines. The check treats `baseline = 0.0` for
  any metric missing on the baseline side, so a positive value on
  candidate is logged as an improvement, not a regression. The
  *reverse* case (metric on baseline missing on candidate) is a hard
  error - silently dropping a metric must not pass.
- **Latency regressions are relative, never absolute.** A 50 ms p95
  growth is huge if the baseline was 100 ms, trivial if it was 5000
  ms. We gate on relative growth (`delta / baseline`) with a 20%
  default. We also guard against zero baselines (no data) so a
  fresh dataset cannot trigger a false latency regression.
- **B008 and PLC0415 are the Typer / lazy-import tax.** Typer CLIs
  define defaults with `typer.Option(...)` in function signatures
  (B008) and the eval runner / synthetic generator both defer heavy
  imports (PLC0415). Both warnings are intentional in this directory,
  so `evals/**/*.py` gets a per-file ignore list of
  `["PLR2004", "B008", "PLC0415", "TC003", "SIM105"]`.
  Same pattern already used by `src/ingestion/pipeline.py` and
  `src/observability/ragas_scorer.py`.
- **Hand-curated > synthetic for portfolio gating.** The golden set
  is 20 questions covering retrieval, generation, observability, and
  evaluation themes. RAGAS-generated synthetic tests are useful for
  coverage but they grade themselves, so a tiny hand-curated set
  with known-good reference contexts is what catches *real* model
  regressions reliably. Synthetic generation lives behind a separate
  CLI (`generate_synthetic.py`) and is not run in CI - it's a
  developer convenience.
- **ASCII over fancy Unicode in CLI output.** The first version of
  `regression_check.py` used `->` / arrows / dots in the verdict
  table. On Windows + `cp1252` consoles the unicode arrows crashed
  with `UnicodeEncodeError` mid-print. Plain ASCII (`->`, `^`,
  `v`, `=`) renders identically everywhere, and CI logs don't
  benefit from typographic flair. Keep the wire format boring.


## Phase 9.10 - CI/CD with eval-regression gate

- **Service containers > docker-compose for CI.** GitHub Actions
  exposes `services:` blocks that boot Postgres + Redis with health
  checks before the steps run. That's simpler and faster than booting
  `docker compose` from inside a step, and the same env vars
  (`POSTGRES_HOST=localhost`, `REDIS_HOST=localhost`) work
  identically to the local dev flow.
- **Determinism is bought by pinning every fake.** The eval job uses
  `USE_FAKE_EMBEDDINGS`, `USE_FAKE_SUMMARIZER`, `USE_FAKE_REWRITER`,
  `USE_FAKE_RERANKER`, `USE_FAKE_SYNTHESIZER`, `USE_FAKE_RAGAS`,
  and `ANSWER_CACHE_ENABLED=false` plus a fixed seed corpus.
  With those constraints the per-question `faithfulness` and
  `answer_relevancy` scores are byte-identical across runs.
  Latency is not - so the latency threshold is 5.0 (500%) in CI.
- **Ship the baseline as JSON; don't generate it on the fly.** The
  baseline `evals/baselines/ci-snapshot.json` is committed to git.
  Regeneration is a one-liner (`scripts.ci_seed_and_eval`) gated
  behind a manual workflow. This means a CI run produces a single
  diffable artifact (the candidate snapshot), and `main` always
  has a reproducible reference point.
- **Latency thresholds need 5x headroom on shared runners.** A first
  pass used the regression check's default 20%. GitHub-hosted runners
  fluctuate 2-3x easily under load, so the eval job sets
  `--latency-threshold 5.0`. Quality threshold stays at 0.05 so
  any real metric regression still fails the build.
- **Lazy-import + `B008` ignores apply to `scripts/` too.** The
  CI helper is a Typer CLI that defers heavy imports (`src.ingestion`,
  `evals.*`) until inside the command. Added `scripts/**/*.py` to
  the same per-file ignore list as `evals/`.
- **`fitz` has no stubs.** PyMuPDF ships no `py.typed` marker so
  mypy strict fails with `import-untyped` on every `import fitz`.
  Added it to the `ignore_missing_imports` overrides in pyproject.
- **Deploy workflow is gated behind a repo variable, not a branch
  trigger.** `deploy.yml` runs on every push to `main` but the
  job body is wrapped in
  `if: ${{ vars.FLY_DEPLOY_ENABLED == 'true' }}`. Phase 9.11
  flips that variable; until then the deploy workflow always
  succeeds with no resources changed, which keeps the GitHub UI green
  without provisioning Fly.io prematurely.


## Phase 9.11 - Fly.io deployment

- `release_command` is the cleanest place for migrations. Fly runs a
  one-off machine with the same image but no traffic, executes the
  command, then rolls out new app machines. Putting `rag-migrate up`
  there means every deploy reapplies pending migrations idempotently
  before any user request hits the new code - and a migration failure
  fails the deploy without affecting the running fleet.
- Liveness and readiness are different. `/health` returns 200 as
  long as the Python process is up. `/ready` pings Postgres + Redis
  and returns 503 if either is sick. Fly's two `http_service.checks`
  blocks distinguish them: liveness restarts a machine, readiness pulls
  it from the load balancer. Conflating them caused restart loops in
  earlier iterations when a transient Redis hiccup killed the whole
  fleet.
- Production turns `app_env = production` which disables the lifespan
  auto-migration in `src.api.main` - the release command owns
  migrations exclusively, and the app refuses to mutate schema on
  startup. This matches the 12-factor admin-process discipline and
  avoids races when several app machines start in parallel.
- `DATABASE_URL` schemes: Fly Postgres provides `postgres://` URLs.
  asyncpg accepts both `postgres://` and `postgresql://` but our
  effective_database_url helper had emitted `postgresql+asyncpg://`
  for SQLAlchemy parity. The `_asyncpg_dsn` helper normalises by
  stripping `+asyncpg` so the same Settings object works in local
  dev (where we assemble from parts) and on Fly (where Fly's
  `flyctl postgres attach` injects the secret).
- Idle cost matters for portfolio projects. `auto_stop_machines =
  stop` + `auto_start_machines = true` + `min_machines_running =
  1` keeps a single warm machine that suspends when idle. With
  Upstash free Redis and the smallest Fly Postgres, the baseline is
  ~/month. The runbook documents this explicitly so readers know
  the project doesn't require a /mo cluster to evaluate.
- `processes` in `fly.toml` doubles as the ingestion runner. The
  `ingest` process runs `rag-ingest run --from-arxiv --max-docs
  500` and is scaled to 0 by default. Bumping it to 1 wakes a
  machine that ingests then dies, so on-demand corpus refreshes don't
  need a separate Dockerfile or a CronJob - they reuse the same image
  and same secrets that the API uses.
- Deploy workflow is gated behind a repo variable, not just a branch
  filter. `vars.FLY_DEPLOY_ENABLED == 'true'` lets us land the
  workflow + secrets in Phase 9.10 but defer the actual `flyctl
  deploy` to Phase 9.11 with a single setting toggle in the GitHub
  UI - no commit, no PR, just a click. The smoke test polls
  `/health` (not `/healthz`, which we never defined) for up to
  2.5 minutes to catch the cold-start case.


## Phase 9.12 - Polish and retrospective

The final phase landed nothing new functionally. It split into three
documentation efforts plus a retrospective entry.

What I learned from the polish pass itself:

- README hero is real estate. The first commit had a perfectly good
  README but readers had to scroll three screens before they hit a
  command they could run. The polished version puts `Run it in 3
  commands` and an at-a-glance table inside the first viewport.
  Everything below that is reference, not pitch.
- **docs/architecture.md was overdue.** A placeholder file with a
  bullet list of topics had been sitting in the repo since Phase 9.0.
  When I sat down to write the real document I realised every section
  could open with a literal one-sentence `Decision.` line and then
  explain `Why`. That format kept me honest - if I could not state
  the decision in one line I did not actually understand why I built
  it that way.
- **docs/cost-breakdown.md mattered more than I expected.** Working
  out the per-query math (~\.016 cold, ~\.000002 warm) made the
  semantic answer cache feel like the highest-leverage thing in the
  whole project from a unit-economics angle. The ranked list of
  cost-attack targets (synthesis input tokens > rerank > output
  tokens > cache aggressively > switch model) is now actionable
  guidance rather than vibes.

What I would change next time:

- **Start with the eval suite, not finish with it.** Phase 9.9 came
  ninth out of twelve. Every prior phase made retrieval and synthesis
  decisions whose quality I could not measure. Building the golden
  set and the regression check first would have made phases 9.2-9.7
  feel less like gut-feel engineering.
- **Wire deploy.yml in Phase 9.0, not 9.10.** A no-op deploy workflow
  (skip on missing secrets) is one file and gives every PR a green
  `deploy` check from day one. Phase 9.10 had to add it as a
  scaffold and Phase 9.11 had to flip it on; doing it once at the
  start would have removed a context switch.
- **Per-phase verification scripts would have saved hours.** The
  `ruff check . && ruff format . && mypy src frontend evals &&
  pytest tests/unit && (docker compose up; pytest tests/integration;
  docker compose down)` sequence ran at the end of every phase. A
  single `scripts/verify.ps1` (and its bash twin) would have made
  the gates one command rather than a tabbed-out checklist.
- **More automation in commit message generation.** Every phase
  ended with a hand-written conventional-commits message of 30-60
  lines. The `conventional-commit` skill exists; wiring it in
  during Phase 9.0 would have saved meaningful time. Locked in for
  the next portfolio repo.

What turned out better than expected:

- **Postgres-only storage.** Carrying BM25, dense, documents, runs,
  and migrations through a single transactional surface paid off
  every time I needed to re-ingest a document or recover from a
  failed run. The pgvector + tsvector combination has zero
  operational drift versus the docker-compose dev environment.
- **FakeFaithfulnessScorer + USE_FAKE_RAGAS.** Token-overlap is a
  terrible production metric but a great CI signal - it is
  deterministic, fast, and proportional enough to real faithfulness
  that a 5% regression on it usually does mean a 5% regression on
  the real thing. The split (real RAGAS for production, fake for
  CI) is the pattern I will reach for in every future eval pipeline.
- **release_command for migrations.** Putting migrations in Fly's
  release_command (rather than the app's startup lifespan in
  production) eliminated a class of bugs I have hit before:
  multi-machine startups racing on schema changes. Production must
  refuse to mutate schema on app boot, full stop.

Numbers at handoff:

- 12 phases, all green.
- ~54 source files (src/ + frontend/ + evals/ + scripts/).
- 176 unit tests, 14 integration tests, 4 CI eval questions.
- 5 docs: architecture.md, cost-breakdown.md, deployment.md, lessons-learned.md, plus the README.
- ~$0.016 / cold query, ~$0.000002 / warm query, ~$20/mo idle.

This is the end of Phase 9 for production-rag-pipeline.
