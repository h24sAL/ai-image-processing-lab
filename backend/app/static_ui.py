"""Serve the Vite production build (frontend/dist) from the FastAPI app."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

# backend/app/static_ui.py → repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

# Paths that must never fall through to the SPA index.
_SPA_EXCLUDED_PREFIXES = ("api", "docs", "redoc")
_SPA_EXCLUDED_EXACT = frozenset({"openapi.json", "docs", "redoc", "api"})


def resolve_frontend_dist() -> Path | None:
    """Return frontend/dist when index.html exists; otherwise None."""
    index = FRONTEND_DIST / "index.html"
    if FRONTEND_DIST.is_dir() and index.is_file():
        return FRONTEND_DIST
    return None


def _is_excluded(full_path: str) -> bool:
    path = full_path.strip("/")
    if not path:
        return False
    if path in _SPA_EXCLUDED_EXACT:
        return True
    first = path.split("/", 1)[0]
    return first in _SPA_EXCLUDED_PREFIXES


def mount_frontend(app: FastAPI) -> None:
    """Mount built assets and SPA fallback after API routers are registered."""
    dist = resolve_frontend_dist()
    if dist is None:
        logger.warning(
            "frontend/dist not found (expected %s). "
            "API/docs still work; build the UI with: cd frontend && npm run build",
            FRONTEND_DIST,
        )
        return

    assets_dir = dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/")
    async def spa_root() -> FileResponse:
        return FileResponse(dist / "index.html")

    @app.get("/{full_path:path}")
    async def spa_fallback(full_path: str) -> FileResponse:
        if _is_excluded(full_path):
            raise HTTPException(status_code=404, detail="Not Found")

        candidate = (dist / full_path).resolve()
        try:
            candidate.relative_to(dist.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not Found") from exc

        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(dist / "index.html")

    logger.info("Serving frontend from %s", dist)
