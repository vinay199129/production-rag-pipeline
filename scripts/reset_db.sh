#!/usr/bin/env bash
# Drop + recreate the rag database (local/dev only).
#
# Usage:
#   ./scripts/reset_db.sh            # uses values from .env
#   POSTGRES_DB=foo ./scripts/reset_db.sh
#
# Safe-guard: refuses to run when APP_ENV=production.
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ROOT="$( cd "${SCRIPT_DIR}/.." && pwd )"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

if [[ "${APP_ENV:-local}" == "production" ]]; then
  echo "Refusing to reset DB while APP_ENV=production" >&2
  exit 2
fi

PGHOST="${POSTGRES_HOST:-localhost}"
PGPORT="${POSTGRES_PORT:-5432}"
PGUSER="${POSTGRES_USER:-rag}"
PGPASSWORD="${POSTGRES_PASSWORD:-rag-local-password}"
PGDB="${POSTGRES_DB:-rag}"
export PGPASSWORD

# When running via docker compose, prefer exec'ing psql inside the container.
if command -v docker >/dev/null 2>&1 && docker compose ps --status running postgres >/dev/null 2>&1; then
  echo "==> resetting DB ${PGDB} via docker compose exec"
  docker compose exec -T postgres psql -U "${PGUSER}" -d postgres -v ON_ERROR_STOP=1 <<SQL
DROP DATABASE IF EXISTS ${PGDB} WITH (FORCE);
CREATE DATABASE ${PGDB} OWNER ${PGUSER};
SQL
else
  echo "==> resetting DB ${PGDB} via psql on ${PGHOST}:${PGPORT}"
  psql -h "${PGHOST}" -p "${PGPORT}" -U "${PGUSER}" -d postgres -v ON_ERROR_STOP=1 <<SQL
DROP DATABASE IF EXISTS ${PGDB} WITH (FORCE);
CREATE DATABASE ${PGDB} OWNER ${PGUSER};
SQL
fi

echo "==> applying migrations"
uv run rag-migrate up
