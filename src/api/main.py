"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from src import __version__
from src.api.routes import health
from src.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: place to wire up DB pools, Redis, Langfuse, etc."""
    # Phase 9.0 stub: no resources yet.
    yield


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

    return app


app = create_app()
