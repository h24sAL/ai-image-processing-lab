"""Discover and load algorithm plugins from a directory.

Plugin contract:
- A .py file in the plugins directory
- Either uses @register_algorithm on BaseAlgorithm subclasses
- Or exposes PLUGIN_ALGORITHMS: list[BaseAlgorithm | type[BaseAlgorithm]]
"""

from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

from app.core.algorithms.base import BaseAlgorithm
from app.core.algorithms.registry import get_registry


def discover_plugin_dir() -> Path:
    # backend/plugins
    return Path(__file__).resolve().parents[3] / "plugins"


def load_plugins(directory: Path | None = None) -> dict[str, Any]:
    """Load plugins and return a status report."""
    root = directory or discover_plugin_dir()
    root.mkdir(parents=True, exist_ok=True)

    loaded: list[str] = []
    failed: list[dict[str, str]] = []
    registered_ids: list[str] = []

    before = set(get_registry().ids())

    for path in sorted(root.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module_name = f"ai_lab_plugin_{path.stem}"
        try:
            module = _import_module_from_path(module_name, path)
            explicit = getattr(module, "PLUGIN_ALGORITHMS", None)
            if explicit:
                for item in explicit:
                    algo = item() if isinstance(item, type) else item
                    if not isinstance(algo, BaseAlgorithm):
                        raise TypeError(f"Invalid plugin algorithm in {path.name}")
                    algo.source = "plugin"
                    get_registry().register(algo, overwrite=True)
                    registered_ids.append(algo.id)
            loaded.append(path.name)
        except Exception as exc:  # noqa: BLE001 - collect plugin errors
            failed.append({"file": path.name, "error": str(exc)})

    after = set(get_registry().ids())
    newly = sorted(after - before)
    # Also include overwrite registrations captured explicitly
    for algo_id in registered_ids:
        if algo_id not in newly:
            newly.append(algo_id)

    return {
        "plugin_dir": str(root),
        "loaded_files": loaded,
        "failed": failed,
        "registered_algorithm_ids": sorted(set(newly + registered_ids)),
    }


def install_plugin_zip(raw: bytes, directory: Path | None = None) -> dict[str, Any]:
    """Extract .py plugin files from a ZIP into the plugins directory, then reload."""
    root = directory or discover_plugin_dir()
    root.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid ZIP file") from exc

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if not name.endswith(".py") or name.startswith("_"):
                continue
            # Path traversal guard: only basename is written.
            target = root / name
            data = zf.read(info.filename)
            if b"\x00" in data[:64]:
                raise ValueError(f"Refusing binary-looking plugin: {name}")
            target.write_bytes(data)
            installed.append(name)

    if not installed:
        raise ValueError("ZIP contained no .py plugin files")

    report = load_plugins(root)
    report["installed_files"] = installed
    return report


def _import_module_from_path(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load plugin: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
