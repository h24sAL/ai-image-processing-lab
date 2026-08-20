"""Typed artifacts for research-valid pipeline evaluation."""

from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import artifact_to_preview_bgr, ndarray_for_legacy_ops
from app.core.artifacts.spatial import SpatialTransform
from app.core.artifacts.types import (
    Detection,
    TypedArtifact,
    artifact_from_detections,
    artifact_from_ndarray,
    validate_detections,
)

__all__ = [
    "ArtifactKind",
    "Detection",
    "SpatialTransform",
    "TypedArtifact",
    "artifact_from_detections",
    "artifact_from_ndarray",
    "artifact_to_preview_bgr",
    "ndarray_for_legacy_ops",
    "validate_detections",
]
