"""Research dependency preflight checks (P0-2).

Call before starting the lab or enqueuing research_exact detection studies.
Never silently substitute proxy metrics when required packages are missing.
"""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any


def default_install_cmd(*, package: str | None = None) -> str:
    """Windows-oriented install hint used in CLI, API, and UI messages."""
    py = r"backend\.venv\Scripts\python.exe"
    if package:
        return f"{py} -m pip install {package}"
    return f"{py} -m pip install -r requirements.txt"


@dataclass(frozen=True)
class MissingDependency:
    name: str
    import_name: str
    install_cmd: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


# Packages required for research_exact detection / official COCOeval.
_RESEARCH_PACKAGES: tuple[dict[str, str], ...] = (
    {
        "name": "pycocotools",
        "import_name": "pycocotools",
        "install_cmd": default_install_cmd(package="pycocotools>=2.0.7"),
    },
)


def check_research_dependencies(
    *,
    profile: str | None = "research_exact",
    domain: str | None = "detection",
    require_detection_stack: bool | None = None,
) -> dict[str, Any]:
    """Return structured preflight result.

    By default checks packages needed for research_exact + detection.
    Set require_detection_stack=False to only emit warnings (non-blocking).
    """
    profile_l = str(profile or "").strip().lower()
    domain_l = str(domain or "").strip().lower()
    if require_detection_stack is None:
        require_detection_stack = profile_l in {"", "research_exact"} and domain_l in {
            "",
            "detection",
        }

    missing: list[MissingDependency] = []
    warnings: list[str] = []

    for spec in _RESEARCH_PACKAGES:
        try:
            importlib.import_module(spec["import_name"])
        except ImportError:
            item = MissingDependency(
                name=spec["name"],
                import_name=spec["import_name"],
                install_cmd=spec["install_cmd"],
            )
            if require_detection_stack:
                missing.append(item)
            else:
                warnings.append(
                    f"{item.name} not importable (needed for research_exact detection). "
                    f"Install: {item.install_cmd}"
                )

    ok = len(missing) == 0
    if not ok:
        warnings.append(
            "Research acceptance / research_exact detection requires missing packages. "
            f"Bulk install: {default_install_cmd()}"
        )

    return {
        "ok": ok,
        "missing": [m.to_dict() for m in missing],
        "warnings": warnings,
        "profile": profile_l or "research_exact",
        "domain": domain_l or "detection",
        "install_cmd": default_install_cmd(),
    }


def format_missing_message(result: dict[str, Any] | None = None) -> str:
    """Human-readable summary for scripts and HTTP errors."""
    data = result if result is not None else check_research_dependencies()
    if data.get("ok"):
        return "Research dependencies OK."
    lines = ["Missing research dependencies:"]
    for item in data.get("missing") or []:
        lines.append(
            f"  - {item.get('name')} (import {item.get('import_name')}): "
            f"{item.get('install_cmd')}"
        )
    lines.append(f"Or: {data.get('install_cmd') or default_install_cmd()}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    _ = argv
    result = check_research_dependencies()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        print(format_missing_message(result), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
