"""Health endpoints — liveness and readiness probes."""

from __future__ import annotations

from fastapi import APIRouter, status
from pydantic import BaseModel

from src import __version__

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Health-check payload."""

    status: str
    version: str


@router.get("/health", status_code=status.HTTP_200_OK, response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness probe. Returns 200 if the process is up."""
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready", status_code=status.HTTP_200_OK, response_model=HealthResponse)
async def ready() -> HealthResponse:
    """Readiness probe. Phase 9.0 stub — Phase 9.1 will check Postgres + Redis."""
    return HealthResponse(status="ready", version=__version__)
