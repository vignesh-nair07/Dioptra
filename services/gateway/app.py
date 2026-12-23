"""FastAPI application factory for Dioptra Gateway."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from services.gateway.router import router

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle management."""
    # Phase 1 stub: Lifecycle initialization for caches or shared pools
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="Dioptra Gateway",
        description="Explainable, Two-Tier Multi-Modal Phishing Detection Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": "dioptra-gateway",
            "status": "ok",
            "health": "/api/v1/health",
            "docs": "/docs",
            "icon": "/static/dioptra-icon.png",
        }

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> FileResponse:
        return FileResponse(_STATIC_DIR / "dioptra-icon-128.png", media_type="image/png")

    app.include_router(router)
    return app


app = create_app()
