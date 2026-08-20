"""Pipeline type-connection validation."""

from __future__ import annotations

from app.core.algorithms.base import BaseAlgorithm
from app.core.artifacts.converters import can_convert
from app.core.artifacts.kinds import COMPATIBLE_INPUTS, ArtifactKind
from app.core.pipeline_mode import ExecutionMode


def validate_step_connection(
    previous: ArtifactKind,
    algorithm: BaseAlgorithm,
    *,
    execution_mode: ExecutionMode | str = ExecutionMode.COMPATIBILITY,
) -> None:
    """Raise ValueError if previous artifact cannot feed this algorithm."""
    mode = (
        ExecutionMode(execution_mode)
        if isinstance(execution_mode, str)
        else execution_mode
    )
    accepted = set(algorithm.input_types or ())

    if mode == ExecutionMode.RESEARCH_STRICT:
        if not getattr(algorithm, "types_declared", False) or not accepted:
            raise ValueError(
                f"research_strict: algorithm '{algorithm.id}' must declare input_types"
            )
        if previous in accepted:
            return
        for dst in accepted:
            if can_convert(previous, dst):
                return
        raise ValueError(
            f"Invalid artifact connection (research_strict): {previous.value} cannot feed "
            f"'{algorithm.id}' (accepts {[k.value for k in accepted]}; "
            "only registered converters allowed)"
        )

    # compatibility mode: undeclared types inherit permissive image-like set
    if not accepted:
        accepted = {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.EDGE_RESPONSE,
            ArtifactKind.VESSELNESS_MAP,
            ArtifactKind.LABEL_MAP,
        }
    if previous in accepted:
        return
    for accepted_kind in accepted:
        sources = COMPATIBLE_INPUTS.get(accepted_kind, frozenset())
        if previous in sources or previous == accepted_kind:
            return
        if can_convert(previous, accepted_kind):
            return
    raise ValueError(
        f"Invalid artifact connection: {previous.value} cannot feed "
        f"'{algorithm.id}' (accepts {[k.value for k in accepted]})"
    )


def validate_pipeline_types(
    algorithms: list[BaseAlgorithm],
    *,
    execution_mode: ExecutionMode | str = ExecutionMode.COMPATIBILITY,
) -> None:
    """Validate consecutive algorithm type chain before execution."""
    if not algorithms:
        return
    current = ArtifactKind.IMAGE_COLOR
    for algo in algorithms:
        validate_step_connection(current, algo, execution_mode=execution_mode)
        current = algo.output_type or ArtifactKind.IMAGE_COLOR
