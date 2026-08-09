"""Plugin management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.algorithms import get_registry
from app.core.plugins import discover_plugin_dir, load_plugins
from app.core.plugins.loader import install_plugin_zip

router = APIRouter(prefix="/plugins", tags=["plugins"])


@router.get("/status")
def plugin_status() -> dict:
    registry = get_registry()
    plugins = [a.to_metadata() for a in registry.list_all() if a.source == "plugin"]
    return {
        "plugin_dir": str(discover_plugin_dir()),
        "plugin_algorithms": plugins,
        "count": len(plugins),
    }


@router.post("/reload")
def reload_plugins() -> dict:
    report = load_plugins()
    return report


@router.post("/upload")
async def upload_plugin_zip(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        report = install_plugin_zip(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Plugin install failed: {exc}") from exc
    return report
