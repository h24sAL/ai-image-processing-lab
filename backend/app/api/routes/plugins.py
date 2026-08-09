"""Plugin management endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.algorithms import get_registry
from app.core.plugins import discover_plugin_dir, load_plugins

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
