"""Base algorithm interface and unified parameter definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import artifact_to_preview_bgr, ndarray_for_legacy_ops
from app.core.artifacts.types import TypedArtifact, artifact_from_ndarray


class ParameterType(str, Enum):
    INT = "int"
    FLOAT = "float"
    SELECT = "select"
    BOOL = "bool"


class ParameterDefinition(BaseModel):
    """Unified parameter schema used to generate UI dynamically."""

    name: str
    label: str
    type: ParameterType
    default: Any
    description: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[Any] | None = None
    odd_only: bool = False


class BaseAlgorithm(ABC):
    """Contract for all image processing algorithms."""

    id: str
    name: str
    category: str
    description: str
    parameters: list[ParameterDefinition] = []
    phase: int = 1
    source: str = "builtin"  # builtin | plugin | optional
    tags: list[str] = []
    input_types: tuple[ArtifactKind, ...] = ()
    output_type: ArtifactKind = ArtifactKind.IMAGE_COLOR
    types_declared: bool = False

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Merge defaults and validate against parameter definitions."""
        validated: dict[str, Any] = {}
        defs = {p.name: p for p in self.parameters}

        for name, definition in defs.items():
            value = params.get(name, definition.default)

            if definition.type == ParameterType.INT:
                value = int(value)
                if definition.min is not None and value < definition.min:
                    raise ValueError(f"{name} must be >= {definition.min}")
                if definition.max is not None and value > definition.max:
                    raise ValueError(f"{name} must be <= {definition.max}")
                if definition.odd_only and value % 2 == 0:
                    raise ValueError(f"{name} must be odd")
            elif definition.type == ParameterType.FLOAT:
                value = float(value)
                if definition.min is not None and value < definition.min:
                    raise ValueError(f"{name} must be >= {definition.min}")
                if definition.max is not None and value > definition.max:
                    raise ValueError(f"{name} must be <= {definition.max}")
            elif definition.type == ParameterType.BOOL:
                value = bool(value)
            elif definition.type == ParameterType.SELECT:
                if definition.options is not None and value not in definition.options:
                    raise ValueError(f"{name} must be one of {definition.options}")

            validated[name] = value

        unknown = set(params) - set(defs)
        if unknown:
            raise ValueError(f"Unknown parameters for {self.id}: {sorted(unknown)}")

        return validated

    def get_defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.parameters}

    def to_metadata(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "parameters": [p.model_dump() for p in self.parameters],
            "phase": self.phase,
            "source": self.source,
            "tags": list(self.tags),
            "input_types": [k.value for k in self.input_types],
            "output_type": self.output_type.value,
            "types_declared": bool(self.types_declared),
        }

    @abstractmethod
    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        """Legacy ndarray API (BGR/gray). Prefer apply_artifact for typed outputs."""

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        """Typed path: default wraps legacy apply() into typed artifact by output_type."""
        image = ndarray_for_legacy_ops(artifact)
        output = self.apply(image, params)
        kind = self.output_type
        arr = np.asarray(output)
        if kind in {ArtifactKind.EDGE_RESPONSE, ArtifactKind.VESSELNESS_MAP}:
            if not np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float64)
        elif kind == ArtifactKind.MASK_BINARY:
            if arr.ndim == 3:
                from app.core.image_utils import ensure_grayscale

                arr = ensure_grayscale(arr)
            uniq = set(int(v) for v in np.unique(arr).tolist()) if arr.size else set()
            if uniq <= {0, 1}:
                arr = np.where(arr > 0, np.uint8(255), np.uint8(0))
            else:
                arr = arr.astype(np.uint8, copy=False)
        return artifact_from_ndarray(
            arr,
            kind=kind,
            metadata={"algorithm_id": self.id, "legacy_apply": True},
        )


class AlgorithmResult(BaseModel):
    algorithm_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float
