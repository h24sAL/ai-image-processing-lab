"""Base algorithm interface and unified parameter definitions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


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
        }

    @abstractmethod
    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        """Apply the algorithm. Input/output are BGR or grayscale uint8 arrays."""


class AlgorithmResult(BaseModel):
    algorithm_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float
