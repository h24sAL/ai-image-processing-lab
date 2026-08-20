"""Spatial transform metadata for artifacts and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SpatialTransform:
    """Recorded spatial mapping. Never invent aspect-changing resize."""

    kind: str = "identity"
    matrix: list[float] | None = None
    source_shape: tuple[int, int] = (0, 0)
    target_shape: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "matrix": self.matrix,
            "source_shape": list(self.source_shape),
            "target_shape": list(self.target_shape),
        }

    @classmethod
    def identity(cls, shape_hw: tuple[int, int]) -> "SpatialTransform":
        return cls(kind="identity", source_shape=shape_hw, target_shape=shape_hw)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SpatialTransform":
        if not data:
            return cls()
        src = data.get("source_shape") or [0, 0]
        tgt = data.get("target_shape") or [0, 0]
        return cls(
            kind=str(data.get("kind", "identity")),
            matrix=data.get("matrix"),
            source_shape=(int(src[0]), int(src[1])),
            target_shape=(int(tgt[0]), int(tgt[1])),
        )
