"""Artifact kind enumeration for typed pipeline outputs."""

from __future__ import annotations

from enum import Enum


class ArtifactKind(str, Enum):
    IMAGE_COLOR = "IMAGE_COLOR"
    IMAGE_GRAY = "IMAGE_GRAY"
    MASK_BINARY = "MASK_BINARY"
    LABEL_MAP = "LABEL_MAP"
    EDGE_RESPONSE = "EDGE_RESPONSE"
    VESSELNESS_MAP = "VESSELNESS_MAP"
    DETECTIONS = "DETECTIONS"


# Compatible predecessors for each kind (current step input_types).
COMPATIBLE_INPUTS: dict[ArtifactKind, frozenset[ArtifactKind]] = {
    ArtifactKind.IMAGE_COLOR: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.EDGE_RESPONSE,
            ArtifactKind.VESSELNESS_MAP,
            ArtifactKind.LABEL_MAP,
        }
    ),
    ArtifactKind.IMAGE_GRAY: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.EDGE_RESPONSE,
            ArtifactKind.VESSELNESS_MAP,
            ArtifactKind.LABEL_MAP,
        }
    ),
    ArtifactKind.MASK_BINARY: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.EDGE_RESPONSE,
            ArtifactKind.VESSELNESS_MAP,
            ArtifactKind.LABEL_MAP,
        }
    ),
    ArtifactKind.LABEL_MAP: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.LABEL_MAP,
        }
    ),
    ArtifactKind.EDGE_RESPONSE: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.EDGE_RESPONSE,
        }
    ),
    ArtifactKind.VESSELNESS_MAP: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.VESSELNESS_MAP,
        }
    ),
    ArtifactKind.DETECTIONS: frozenset(
        {
            ArtifactKind.IMAGE_COLOR,
            ArtifactKind.IMAGE_GRAY,
            ArtifactKind.MASK_BINARY,
            ArtifactKind.EDGE_RESPONSE,
            ArtifactKind.LABEL_MAP,
        }
    ),
}
