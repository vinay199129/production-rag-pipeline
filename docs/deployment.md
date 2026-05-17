# Fly.io deployment runbook

This is the one-time bootstrap + day-2 operations guide for deploying
`production-rag-pipeline` to [Fly.io](https://fly.io). The CI/CD
pipeline (`.github/workflows/deploy.yml`) handles every subsequent
deploy automatically — you only need this runbook to:

- Stand the app up the first time.
- Rotate credentials or change topology.
- Recover after a catastrophic outage.

Everything below assumes you have `flyctl` ≥ 0.3 installed and an
authenticated Fly account.

---

## 1. Prerequisites

```bash
flyctl auth login
flyctl orgs list                                   # confirm your org name
```

You also need API keys for the production LLM / embedding / rerank
providers — these are the *real* secrets, not the fakes used in CI:

| Secret | Used by |
|---|---|
| `ANTHROPIC_API_KEY` | Generation (`claude-sonnet-4-5`) |
| `OPENAI_API_KEY` | Fallback generation + fallback embeddings |
| `VOYAGE_API_KEY` | Embeddings (`voyage-3`) |
| `COHERE_API_KEY` | Rerank (`rerank-v3.5`) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Observability traces |
| `API_KEY` | Bearer token for `/chat` |

Generate `API_KEY` with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

---

## 2. Create the app (one-time)

```bash
cd production-rag-pipeline
flyctl launch --no-deploy --copy-config --name production-rag-pipeline --region iad
```

`--copy-config` keeps the committed `fly.toml` instead of regenerating
it. `--no-deploy` is important — we still need to provision Postgres
and set secrets before the first deploy.

---

## 3. Provision Postgres

We use [Fly Postgres](https://fly.io/docs/postgres/) for managed pgvector:

```bash
flyctl postgres create \
  --name production-rag-pipeline-db \
  --region iad \
  --vm-size shared-cpu-1x \
  --volume-size 10 \
  --initial-cluster-size 1
```

Then **link** the database to the app — this injects `DATABASE_URL` as
a secret and grants network access between the two:

```bash
flyctl postgres attach production-rag-pipeline-db --app production-rag-pipeline
```

The cluster image already has the `vector` extension available; our
`migrations/0001_init.sql` enables it with `CREATE EXTENSION IF NOT
EXISTS vector`, which is run by the `release_command = "rag-migrate up"`
hook in `fly.toml` on every deploy.

> **Heads up:** Fly Postgres's `DATABASE_URL` uses the `postgres://`
> scheme. Our `_asyncpg_dsn()` helper accepts both `postgres://` and
> `postgresql+asyncpg://` and normalises to whatever asyncpg expects.

---

## 4. Provision Redis

Easiest path: Upstash via Fly:

```bash
flyctl redis create \
  --name production-rag-pipeline-cache \
  --region iad \
  --no-replicas \
  --enable-eviction \
  --plan free
```

Take the connection URL printed at the end and set it as a secret:

```bash
flyctl secrets set REDIS_URL="rediss://default:...@fly-production-rag-pipeline-cache.upstash.io:6379" \
  --app production-rag-pipeline
```

> If you'd rather self-host Redis on a Fly machine, see
> `docker-compose.yml` for the configuration — but Upstash's free tier
> covers the answer cache footprint for portfolio-scale workloads.

---

## 5. Persistent volume for ingested corpus

`fly.toml` mounts `/data` from a Fly Volume named `rag_data`. Create it
before the first deploy:

```bash
flyctl volumes create rag_data \
  --region iad \
  --size 10 \
  --no-encryption \
  --app production-rag-pipeline
```

10 GB is enough for ~500 arxiv PDFs plus their chunks + embeddings.
Bump it later with `flyctl volumes extend`.

---

## 6. Set the application secrets

```bash
flyctl secrets set \
  API_KEY="<generated bearer token>" \
  ANTHROPIC_API_KEY="<anthropic key>" \
  OPENAI_API_KEY="<openai key>" \
  VOYAGE_API_KEY="<voyage key>" \
  COHERE_API_KEY="<cohere key>" \
  LANGFUSE_PUBLIC_KEY="<langfuse public>" \
  LANGFUSE_SECRET_KEY="<langfuse secret>" \
  LANGFUSE_HOST="https://cloud.langfuse.com" \
  --app production-rag-pipeline
```

Secrets are encrypted at rest and exposed to the app process as
environment variables. Use `flyctl secrets list` to confirm — values
are never displayed, only fingerprints.

---

## 7. First deploy

```bash
flyctl deploy --remote-only --app production-rag-pipeline
```

What happens:

1. Fly builds the Docker image from `Dockerfile` on its remote builder.
2. The `release_command` machine starts and runs `rag-migrate up`,
   applying every SQL file under `migrations/`.
3. New app machines start, pass the `/health` liveness check, then the
   `/ready` readiness check (which pings Postgres + Redis), and are
   added to the load balancer.
4. Old machines drain and stop.

Confirm:

```bash
curl -fsS https://production-rag-pipeline.fly.dev/health
curl -fsS https://production-rag-pipeline.fly.dev/ready
```

`/health` should return `{"status": "ok", "version": "..."}`.
`/ready` should return 200 with `postgres: true` and `redis: true`.

---

## 8. Seed the corpus

Production has no PDFs until you ingest. Two options:

**A) One-shot ingestion machine (cheap, recommended):**

```bash
flyctl scale count ingest=1 --app production-rag-pipeline
# wait for it to finish (watch logs)
flyctl logs --app production-rag-pipeline | grep ingestion
flyctl scale count ingest=0 --app production-rag-pipeline
```

The `ingest` process defined in `fly.toml` runs `rag-ingest run
--from-arxiv --max-docs 500` against the production DB and shuts down
when complete.

**B) SSH from your laptop:**

```bash
flyctl ssh console --app production-rag-pipeline -C "rag-ingest run --from-arxiv --max-docs 500"
```

---

## 9. Enable the deploy workflow

In the GitHub repo settings under **Variables → Actions**:

| Variable | Value |
|---|---|
| `FLY_DEPLOY_ENABLED` | `true` |
| `FLY_APP_NAME` | `production-rag-pipeline` |

Under **Secrets → Actions**:

| Secret | How to obtain |
|---|---|
| `FLY_API_TOKEN` | `flyctl auth token` |

Once these are set, every push to `main` that passes CI will
automatically run `flyctl deploy --remote-only` and then poll
`/health` for up to 2.5 minutes. Set
`FLY_DEPLOY_ENABLED=false` to pause auto-deploys without removing the
secret.

---

## 10. Day-2 operations

```bash
# Tail logs
flyctl logs --app production-rag-pipeline

# Open an interactive shell on a running machine
flyctl ssh console --app production-rag-pipeline

# Connect to Postgres directly
flyctl postgres connect --app production-rag-pipeline-db

# Roll a single machine (canary)
flyctl machine restart <machine-id> --app production-rag-pipeline

# Scale horizontally
flyctl scale count app=2 --app production-rag-pipeline

# Rotate the API key
flyctl secrets set API_KEY="<new token>" --app production-rag-pipeline

# Manually trigger a deploy without pushing to main
gh workflow run deploy.yml --ref main
```

---

## 11. Disaster recovery

- **Lost the app**: re-run sections 2 + 5 + 6 + 7. Postgres data
  survives in the Fly Postgres cluster as long as it wasn't destroyed.
- **Lost Postgres**: restore from Fly's automated daily snapshots
  (`flyctl postgres backup list`), then deploy — the release command
  reapplies migrations idempotently.
- **Lost the corpus volume**: re-run section 8 to rebuild from arxiv.

---

## 12. Cost ballpark (May 2026, US East)

| Component | Tier | $/mo |
|---|---|---|
| App machines (1 × shared-cpu-1x, 1 GB) | Auto-stop when idle | ~$2-5 |
| Fly Postgres (shared-cpu-1x, 10 GB) | Always-on | ~$15 |
| Upstash Redis | Free tier | $0 |
| Fly Volume (10 GB) | | ~$1.50 |
| Anthropic + Voyage + Cohere | Per-query | depends on traffic |
| **Idle infrastructure baseline** | | **~$20/mo** |

See `docs/cost-breakdown.md` (added in Phase 9.12) for per-query
pricing including all third-party APIs.
