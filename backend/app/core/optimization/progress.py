"""Progress / budget tracking for optimization runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable


ProgressCallback = Callable[["ProgressEvent"], None]


@dataclass
class ProgressEvent:
    event: str  # started | trial | refine | completed | error
    trial: int
    total_trials: int
    elapsed_ms: float
    best_score: float | None = None
    best_name: str | None = None
    current_name: str | None = None
    current_score: float | None = None
    current_template: list[str] = field(default_factory=list)
    failed: int = 0
    message: str = ""
    budget_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
