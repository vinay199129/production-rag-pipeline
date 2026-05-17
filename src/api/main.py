"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from src import __version__
from src.api.routes import chat, health, stats
from src.settings import get_settings
from src.storage import close_pool, close_redis
from src.storage.migrations import apply_pending

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: auto-apply migrations in non-prod, manage clients."""
    settings = get_settings()
    if settings.app_env != "production":
        try:
            applied = await apply_pending()
            if applied:
                log.info(
                    "Auto-applied %d migration(s) on startup: %s",
                    len(applied),
                    ", ".join(m.version for m in applied),
                )
        except Exception:
            # Don't crash the API if migrations fail at boot — surface via /ready.
            log.exception("startup migration apply failed")
    try:
        yield
    finally:
        await close_pool()
        await close_redis()


def create_app() -> FastAPI:
    """Build the FastAPI app. Called by uvicorn and by tests."""
    settings = get_settings()

    app = FastAPI(
        title="production-rag-pipeline",
        version=__version__,
        description="Production hybrid RAG over arxiv-cs.CL.",
        docs_url="/docs" if settings.app_env != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(stats.router)

    return app


app = create_app()
