"""Lightweight migration runner.

Discovery rule: every `*.sql` file in MIGRATIONS_DIR whose name starts with
a 3-digit version (e.g. `001_init.sql`). Files are applied in lexicographic
order, each in its own transaction. Application is tracked in a
`_migrations` table seeded on first run.

The runner uses a single direct ``asyncpg.connect()`` rather than the shared
pool to avoid bootstrapping the pgvector codec on the pool before the
extension exists.

Why not Alembic?
  * The plan calls for raw-SQL migrations; the schema is small and stable.
  * Removes a heavyweight runtime dep and the autogenerate footgun.
  * Keeps migrations reviewable by anyone who reads SQL.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.storage.db import connect_one

if TYPE_CHECKING:
    import asyncpg

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
_VERSION_RE = re.compile(r"^(\d{3,})_[a-z0-9_]+\.sql$", re.IGNORECASE)

_CREATE_TRACKING_TABLE = """
CREATE TABLE IF NOT EXISTS _migrations (
    version     TEXT        PRIMARY KEY,
    name        TEXT        NOT NULL,
    checksum    TEXT        NOT NULL,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


@dataclass(frozen=True, slots=True)
class Migration:
    """A discovered migration file."""

    version: str
    name: str
    path: Path
    sql: str
    checksum: str

    @classmethod
    def from_path(cls, path: Path) -> Migration | None:
        m = _VERSION_RE.match(path.name)
        if not m:
            return None
        sql = path.read_text(encoding="utf-8")
        return cls(
            version=m.group(1),
            name=path.stem,
            path=path,
            sql=sql,
            checksum=hashlib.sha256(sql.encode("utf-8")).hexdigest(),
        )


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Return all migrations under ``directory`` ordered by version."""
    if not directory.exists():
        return []
    found = (Migration.from_path(p) for p in sorted(directory.iterdir()))
    return [m for m in found if m is not None]


async def _ensure_tracking_table(conn: asyncpg.Connection) -> None:
    await conn.execute(_CREATE_TRACKING_TABLE)


async def list_applied() -> set[str]:
    """Versions present in the ``_migrations`` table."""
    conn = await connect_one()
    try:
        await _ensure_tracking_table(conn)
        rows = await conn.fetch("SELECT version FROM _migrations")
        return {r["version"] for r in rows}
    finally:
        await conn.close()


async def list_pending(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Migrations on disk that have not yet been applied."""
    discovered = discover(directory)
    applied = await list_applied()
    return [m for m in discovered if m.version not in applied]


async def apply_pending(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Apply all pending migrations. Returns the list that was applied."""
    discovered = discover(directory)
    if not discovered:
        log.info("no migrations found in %s", directory)
        return []

    conn = await connect_one()
    applied: list[Migration] = []
    try:
        await _ensure_tracking_table(conn)
        already = {r["version"] for r in await conn.fetch("SELECT version FROM _migrations")}

        for migration in discovered:
            if migration.version in already:
                log.debug("skipping %s — already applied", migration.version)
                continue
            log.info("applying migration %s (%s)", migration.version, migration.name)
            async with conn.transaction():
                await conn.execute(migration.sql)
                await conn.execute(
                    "INSERT INTO _migrations (version, name, checksum) VALUES ($1, $2, $3)",
                    migration.version,
                    migration.name,
                    migration.checksum,
                )
            applied.append(migration)
    finally:
        await conn.close()

    log.info("applied %d migration(s)", len(applied))
    return applied
