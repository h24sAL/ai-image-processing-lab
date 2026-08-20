"""Load measured determinism audit results (no hardcoded algorithm guesses)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_AUDIT_PATH = Path(__file__).resolve().parents[2] / "data" / "determinism_audit.json"


def audit_registry_path(path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else DEFAULT_AUDIT_PATH


def load_determinism_registry(path: str | Path | None = None) -> dict[str, Any] | None:
    """Return frozen audit JSON if present; otherwise None."""
    target = audit_registry_path(path)
    if not target.is_file():
        return None
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid determinism audit registry at {target}")
    return data


def save_determinism_registry(payload: dict[str, Any], path: str | Path | None = None) -> Path:
    target = audit_registry_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return target


def measured_nondeterministic_ids(path: str | Path | None = None) -> set[str] | None:
    """Set of algorithm ids measured non-equal across runs, or None if no registry file."""
    data = load_determinism_registry(path)
    if data is None:
        return None
    if "nondeterministic" in data and isinstance(data["nondeterministic"], list):
        return {str(x) for x in data["nondeterministic"]}
    algorithms = data.get("algorithms") or {}
    out: set[str] = set()
    for algorithm_id, info in algorithms.items():
        if isinstance(info, dict) and not info.get("all_equal", True):
            out.add(str(algorithm_id))
    return out


def measured_deterministic_ids(path: str | Path | None = None) -> set[str] | None:
    data = load_determinism_registry(path)
    if data is None:
        return None
    if "deterministic" in data and isinstance(data["deterministic"], list):
        return {str(x) for x in data["deterministic"]}
    algorithms = data.get("algorithms") or {}
    out: set[str] = set()
    for algorithm_id, info in algorithms.items():
        if isinstance(info, dict) and info.get("all_equal", False):
            out.add(str(algorithm_id))
    return out
