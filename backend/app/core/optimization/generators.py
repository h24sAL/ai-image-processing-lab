"""Automatic pipeline candidate generation from goal templates."""

from __future__ import annotations

from app.core.algorithms.registry import get_registry
from app.core.optimization.goals import GoalDefinition
from app.core.pipeline import PipelineStep


def generate_default_pipelines(goal: GoalDefinition) -> list[list[PipelineStep]]:
    """Create one default-parameter pipeline per template."""
    registry = get_registry()
    pipelines: list[list[PipelineStep]] = []
    for template in goal.pipeline_templates:
        steps: list[PipelineStep] = []
        for algorithm_id in template:
            algorithm = registry.get(algorithm_id)
            steps.append(
                PipelineStep(
                    algorithm_id=algorithm_id,
                    parameters=algorithm.get_defaults(),
                    enabled=True,
                )
            )
        pipelines.append(steps)
    return pipelines


def template_label(template: tuple[str, ...] | list[str]) -> str:
    return " → ".join(template)
