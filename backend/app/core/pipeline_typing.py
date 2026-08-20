"""Pre-execution pipeline type validation helpers."""

from __future__ import annotations

from app.core.algorithms.registry import get_registry
from app.core.artifacts.compatibility import validate_pipeline_types
from app.core.pipeline import PipelineStep


def validate_pipeline_step_types(steps: list[PipelineStep]) -> None:
    registry = get_registry()
    algorithms = []
    for step in steps:
        if not step.enabled:
            continue
        algorithms.append(registry.get(step.algorithm_id))
    validate_pipeline_types(algorithms)
