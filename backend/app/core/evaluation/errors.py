"""Evaluation-layer errors (research dependencies, validity)."""

from __future__ import annotations

from typing import Any


class ResearchDependencyError(ImportError):
    """Raised when a research_exact evaluation requires a missing dependency.

    Never silently fall back to a proxy metric in research_exact mode.
    """

    def __init__(
        self,
        message: str,
        *,
        missing: list[dict[str, Any]] | None = None,
        install_cmd: str | None = None,
    ) -> None:
        super().__init__(message)
        self.missing = list(missing or [])
        self.install_cmd = install_cmd

    def to_api_detail(self) -> dict[str, Any]:
        return {
            "type": "ResearchDependencyError",
            "message": str(self),
            "missing": self.missing,
            "install_cmd": self.install_cmd,
        }
