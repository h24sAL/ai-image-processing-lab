"""Pipeline execution engine with typed artifacts and execution modes."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.algorithms.registry import get_registry
from app.core.artifacts.compatibility import validate_step_connection
from app.core.artifacts.converters import can_convert, convert_artifact
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import artifact_to_preview_bgr
from app.core.artifacts.types import TypedArtifact, artifact_from_ndarray
from app.core.image_utils import ensure_uint8, to_bgr
from app.core.pipeline_mode import ExecutionMode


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
    image: np.ndarray | None = None  # display preview only
    artifact: TypedArtifact | None = None
    error: str | None = None
    input_artifact_metadata: dict[str, Any] | None = None
    output_artifact_metadata: dict[str, Any] | None = None


@dataclass
class PipelineExecutionResult:
    steps: list[StepExecutionResult]
    output_image: np.ndarray  # legacy alias for display preview
    output_artifact: TypedArtifact
    total_elapsed_ms: float
    intermediate_images: list[np.ndarray]
    intermediate_artifacts: list[TypedArtifact] = field(default_factory=list)
    output_preview: np.ndarray | None = None  # dedicated preview field (never raw eval data)
    execution_mode: str = ExecutionMode.COMPATIBILITY.value
    step_artifact_manifest: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.output_preview is None:
            self.output_preview = self.output_image


class PipelineEngine:
    """Execute ordered image-processing steps with typing and timing."""

    def __init__(self, *, execution_mode: ExecutionMode | str = ExecutionMode.COMPATIBILITY) -> None:
        self.registry = get_registry()
        if isinstance(execution_mode, str):
            execution_mode = ExecutionMode(execution_mode)
        self.execution_mode = execution_mode

    def validate_types(
        self,
        steps: list[PipelineStep],
        *,
        initial_kind: ArtifactKind = ArtifactKind.IMAGE_COLOR,
    ) -> None:
        current = initial_kind
        for step in steps:
            if not step.enabled:
                continue
            algorithm = self.registry.get(step.algorithm_id)
            self._assert_algorithm_allowed(algorithm)
            validate_step_connection(
                current,
                algorithm,
                execution_mode=self.execution_mode,
            )
            current = algorithm.output_type

    def _assert_algorithm_allowed(self, algorithm: Any) -> None:
        if self.execution_mode == ExecutionMode.RESEARCH_STRICT:
            if not getattr(algorithm, "types_declared", False) or not algorithm.input_types:
                raise ValueError(
                    f"research_strict rejects undeclared input_types for '{algorithm.id}' "
                    "(plugins without types are compatibility-mode only)"
                )

    def _research_strict_metadata(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        meta = {
            "execution_mode": ExecutionMode.RESEARCH_STRICT.value,
            "forbid_nan_allow": True,
        }
        if extra:
            meta.update(extra)
        # research_strict never permits nan_inf_policy=allow
        if str(meta.get("nan_inf_policy", "")) == "allow":
            meta["nan_inf_policy"] = "reject"
        return meta

    def _prepare_input_artifact(self, image: np.ndarray) -> TypedArtifact:
        if self.execution_mode == ExecutionMode.RESEARCH_STRICT:
            arr = np.asarray(image)
            strict_meta = self._research_strict_metadata()
            if arr.ndim == 2:
                return artifact_from_ndarray(
                    arr, kind=ArtifactKind.IMAGE_GRAY, metadata=strict_meta
                )
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                # Preserve dtype; forbid silent uint8 cast
                if arr.dtype != np.uint8 and not np.issubdtype(arr.dtype, np.floating):
                    raise ValueError(
                        "research_strict: unsupported IMAGE_COLOR dtype "
                        f"{arr.dtype}; provide uint8 or float without implicit cast"
                    )
                return artifact_from_ndarray(
                    arr,
                    kind=ArtifactKind.IMAGE_COLOR,
                    color_space="bgr",
                    metadata=strict_meta,
                )
            raise ValueError(f"research_strict: unsupported input shape {arr.shape}")
        # compatibility: legacy uint8 BGR
        return artifact_from_ndarray(
            ensure_uint8(to_bgr(image)),
            kind=ArtifactKind.IMAGE_COLOR,
        )

    def _stamp_research_strict_artifact(self, artifact: TypedArtifact) -> TypedArtifact:
        """Ensure research_strict metadata forbids nan_inf allow on outputs."""
        if self.execution_mode != ExecutionMode.RESEARCH_STRICT:
            return artifact
        meta = dict(artifact.metadata or {})
        if str(meta.get("nan_inf_policy", "")) == "allow":
            raise ValueError(
                "nan_inf_policy=allow is forbidden; use reject or replace_zero"
            )
        meta["execution_mode"] = ExecutionMode.RESEARCH_STRICT.value
        meta["forbid_nan_allow"] = True
        artifact.metadata = meta
        return artifact

    def _coerce_for_algorithm(
        self,
        artifact: TypedArtifact,
        algorithm: Any,
    ) -> TypedArtifact:
        accepted = tuple(algorithm.input_types or ())
        if not accepted:
            if self.execution_mode == ExecutionMode.RESEARCH_STRICT:
                raise ValueError(f"Algorithm '{algorithm.id}' has undeclared input_types")
            return artifact
        if artifact.kind in accepted:
            return artifact
        if self.execution_mode == ExecutionMode.RESEARCH_STRICT:
            for dst in accepted:
                if can_convert(artifact.kind, dst):
                    # Forbid lossy float/label → display image conversions in strict mode
                    if artifact.kind in {
                        ArtifactKind.VESSELNESS_MAP,
                        ArtifactKind.EDGE_RESPONSE,
                        ArtifactKind.LABEL_MAP,
                    } and dst in {ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY}:
                        raise ValueError(
                            f"research_strict forbids lossy conversion "
                            f"{artifact.kind.value} → {dst.value}"
                        )
                    return convert_artifact(artifact, dst)
            raise ValueError(
                f"research_strict: no registered converter from {artifact.kind.value} "
                f"to accepted inputs of '{algorithm.id}'"
            )
        # compatibility: try registered converter, else leave for legacy ops
        for dst in accepted:
            if can_convert(artifact.kind, dst):
                return convert_artifact(artifact, dst)
        return artifact

    def execute(
        self,
        image: np.ndarray,
        steps: list[PipelineStep],
        *,
        keep_intermediates: bool = True,
        execution_mode: ExecutionMode | str | None = None,
    ) -> PipelineExecutionResult:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")

        mode = self.execution_mode
        if execution_mode is not None:
            mode = ExecutionMode(execution_mode) if isinstance(execution_mode, str) else execution_mode
            # Temporarily override for this call
            previous = self.execution_mode
            self.execution_mode = mode
        else:
            previous = None

        try:
            return self._execute_impl(
                image,
                steps,
                keep_intermediates=keep_intermediates,
                initial_artifact=None,
            )
        finally:
            if previous is not None:
                self.execution_mode = previous

    def execute_from_artifact(
        self,
        artifact: TypedArtifact,
        steps: list[PipelineStep],
        *,
        keep_intermediates: bool = True,
        execution_mode: ExecutionMode | str | None = None,
    ) -> PipelineExecutionResult:
        """Continue a pipeline from a typed artifact produced by a graph parent node."""
        if artifact is None:
            raise ValueError("Input artifact is empty")

        mode = self.execution_mode
        if execution_mode is not None:
            mode = ExecutionMode(execution_mode) if isinstance(execution_mode, str) else execution_mode
            previous = self.execution_mode
            self.execution_mode = mode
        else:
            previous = None

        try:
            return self._execute_impl(
                None,
                steps,
                keep_intermediates=keep_intermediates,
                initial_artifact=artifact,
            )
        finally:
            if previous is not None:
                self.execution_mode = previous

    def _execute_impl(
        self,
        image: np.ndarray | None,
        steps: list[PipelineStep],
        *,
        keep_intermediates: bool,
        initial_artifact: TypedArtifact | None,
    ) -> PipelineExecutionResult:
        if initial_artifact is None:
            if image is None:
                raise ValueError("Input image is empty")
            current_artifact = self._prepare_input_artifact(image)
        else:
            current_artifact = initial_artifact
        self.validate_types(steps, initial_kind=current_artifact.kind)
        preview = artifact_to_preview_bgr(current_artifact)
        intermediates: list[np.ndarray] = [preview.copy()] if keep_intermediates else []
        intermediate_artifacts: list[TypedArtifact] = (
            [current_artifact] if keep_intermediates else []
        )
        step_results: list[StepExecutionResult] = []
        step_manifest: list[dict[str, Any]] = []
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
                        image=artifact_to_preview_bgr(current_artifact).copy()
                        if keep_intermediates
                        else None,
                        artifact=current_artifact if keep_intermediates else None,
                        input_artifact_metadata=current_artifact.to_metadata_dict(),
                        output_artifact_metadata=current_artifact.to_metadata_dict(),
                    )
                )
                if keep_intermediates:
                    intermediates.append(artifact_to_preview_bgr(current_artifact).copy())
                    intermediate_artifacts.append(current_artifact)
                continue

            try:
                algorithm = self.registry.get(step.algorithm_id)
                validated = algorithm.validate_params(step.parameters)
                self._assert_algorithm_allowed(algorithm)
                input_meta = current_artifact.to_metadata_dict()
                coerced = self._coerce_for_algorithm(current_artifact, algorithm)
                validate_step_connection(
                    coerced.kind,
                    algorithm,
                    execution_mode=self.execution_mode,
                )
                start = time.perf_counter()
                current_artifact = algorithm.apply_artifact(coerced, validated)
                current_artifact = self._stamp_research_strict_artifact(current_artifact)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                output_meta = current_artifact.to_metadata_dict()
                preview = artifact_to_preview_bgr(current_artifact)
                step_results.append(
                    StepExecutionResult(
                        step_id=step.step_id,
                        algorithm_id=step.algorithm_id,
                        parameters=validated,
                        enabled=True,
                        elapsed_ms=elapsed_ms,
                        image=preview.copy() if keep_intermediates else None,
                        artifact=current_artifact if keep_intermediates else None,
                        input_artifact_metadata=input_meta,
                        output_artifact_metadata=output_meta,
                    )
                )
                step_manifest.append(
                    {
                        "step_id": step.step_id,
                        "algorithm_id": step.algorithm_id,
                        "parameters": validated,
                        "input_artifact": input_meta,
                        "output_artifact": output_meta,
                        "elapsed_ms": elapsed_ms,
                    }
                )
                if keep_intermediates:
                    intermediates.append(preview.copy())
                    intermediate_artifacts.append(current_artifact)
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
                raise RuntimeError(
                    f"Pipeline failed at step '{step.algorithm_id}': {exc}"
                ) from exc

        total_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
        output_preview = artifact_to_preview_bgr(current_artifact)
        return PipelineExecutionResult(
            steps=step_results,
            output_image=output_preview,
            output_preview=output_preview,
            output_artifact=current_artifact,
            total_elapsed_ms=total_elapsed_ms,
            intermediate_images=intermediates,
            intermediate_artifacts=intermediate_artifacts,
            execution_mode=self.execution_mode.value,
            step_artifact_manifest=step_manifest,
        )
