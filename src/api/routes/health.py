"""Health endpoints — liveness and readiness probes."""

from __future__ import annotations

from fastapi import APIRouter, Response, status
from pydantic import BaseModel

from src import __version__
from src.storage import db, redis_client

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Liveness payload."""

    status: str
    version: str


class DependencyStatus(BaseModel):
    """Per-dependency readiness status."""

    name: str
    ok: bool


class ReadyResponse(BaseModel):
    """Readiness payload — surfaces per-dependency status."""

    status: str
    version: str
    dependencies: list[DependencyStatus]


@router.get("/health", status_code=status.HTTP_200_OK, response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness probe. Returns 200 if the process is up."""
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready", response_model=ReadyResponse)
async def ready(response: Response) -> ReadyResponse:
    """Readiness probe — checks Postgres and Redis.

    Returns 200 when all dependencies are healthy, 503 otherwise.
    """
    pg_ok, redis_ok = await db.healthcheck(), await redis_client.healthcheck()
    all_ok = pg_ok and redis_ok
    response.status_code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(
        status="ready" if all_ok else "degraded",
        version=__version__,
        dependencies=[
            DependencyStatus(name="postgres", ok=pg_ok),
            DependencyStatus(name="redis", ok=redis_ok),
        ],
    )
