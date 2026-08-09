"""Pipeline execution engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.algorithms.registry import get_registry
from app.core.image_utils import ensure_uint8, to_bgr


@dataclass
class PipelineStep:
    algorithm_id: str
    parameters: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    step_id: str | None = None


@dataclass
class StepExecutionResult:
    step_id: str | None
    algorithm_id: str
    parameters: dict[str, Any]
    enabled: bool
    elapsed_ms: float
    image: np.ndarray | None = None
    error: str | None = None


@dataclass
class PipelineExecutionResult:
    steps: list[StepExecutionResult]
    output_image: np.ndarray
    total_elapsed_ms: float
    intermediate_images: list[np.ndarray]


class PipelineEngine:
    """Execute ordered image-processing steps with timing."""

    def __init__(self) -> None:
        self.registry = get_registry()

    def execute(
        self,
        image: np.ndarray,
        steps: list[PipelineStep],
        *,
        keep_intermediates: bool = True,
    ) -> PipelineExecutionResult:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")

        current = ensure_uint8(to_bgr(image))
        intermediates: list[np.ndarray] = [current.copy()] if keep_intermediates else []
        step_results: list[StepExecutionResult] = []
        total_start = time.perf_counter()

        for step in steps:
            if not step.enabled:
                step_results.append(
                    StepExecutionResult(
                        step_id=step.step_id,
                        algorithm_id=step.algorithm_id,
                        parameters=step.parameters,
                        enabled=False,
                        elapsed_ms=0.0,
                        image=current.copy() if keep_intermediates else None,
                    )
                )
                if keep_intermediates:
                    intermediates.append(current.copy())
                continue

            try:
                algorithm = self.registry.get(step.algorithm_id)
                validated = algorithm.validate_params(step.parameters)
                start = time.perf_counter()
                current = ensure_uint8(algorithm.apply(current, validated))
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                step_results.append(
                    StepExecutionResult(
                        step_id=step.step_id,
                        algorithm_id=step.algorithm_id,
                        parameters=validated,
                        enabled=True,
                        elapsed_ms=elapsed_ms,
                        image=current.copy() if keep_intermediates else None,
                    )
                )
                if keep_intermediates:
                    intermediates.append(current.copy())
            except Exception as exc:  # noqa: BLE001 - surfaced to API clients
                elapsed_ms = 0.0
                step_results.append(
                    StepExecutionResult(
                        step_id=step.step_id,
                        algorithm_id=step.algorithm_id,
                        parameters=step.parameters,
                        enabled=True,
                        elapsed_ms=elapsed_ms,
                        error=str(exc),
                    )
                )
                total_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
                raise RuntimeError(
                    f"Pipeline failed at step '{step.algorithm_id}': {exc}"
                ) from exc

        total_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
        return PipelineExecutionResult(
            steps=step_results,
            output_image=current,
            total_elapsed_ms=total_elapsed_ms,
            intermediate_images=intermediates,
        )
