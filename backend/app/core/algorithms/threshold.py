"""Thresholding algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import ndarray_for_legacy_ops
from app.core.artifacts.types import TypedArtifact, artifact_from_ndarray
from app.core.image_utils import ensure_grayscale, ensure_uint8, to_bgr


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return ensure_grayscale(image)
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = ensure_grayscale(ensure_uint8(arr))
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        vmax = float(arr.max()) if arr.size else 0.0
        if vmax <= 1.0 + 1e-9:
            return ensure_uint8(arr)
        return ensure_uint8(arr / max(vmax, 1e-12))
    return ensure_uint8(arr)


@register_algorithm
class OtsuThreshold(BaseAlgorithm):
    id = "otsu"
    name = "Otsu Threshold"
    category = "Thresholding"
    description = "Automatic binary threshold using Otsu's method."
    output_type = ArtifactKind.MASK_BINARY
    input_types = (
        ArtifactKind.IMAGE_COLOR,
        ArtifactKind.IMAGE_GRAY,
        ArtifactKind.EDGE_RESPONSE,
        ArtifactKind.VESSELNESS_MAP,
    )
    types_declared = True
    parameters = []

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        gray = _to_uint8_gray(image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return to_bgr(binary)

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        out = self.apply(ndarray_for_legacy_ops(artifact), params)
        return artifact_from_ndarray(
            ensure_grayscale(out),
            kind=ArtifactKind.MASK_BINARY,
            color_space="mask",
            metadata={"algorithm_id": self.id},
        )


@register_algorithm
class FixedThreshold(BaseAlgorithm):
    id = "threshold"
    name = "Fixed Threshold"
    category = "Thresholding"
    description = "Binary threshold using a fixed intensity value (0-255)."
    output_type = ArtifactKind.MASK_BINARY
    input_types = (
        ArtifactKind.IMAGE_COLOR,
        ArtifactKind.IMAGE_GRAY,
        ArtifactKind.EDGE_RESPONSE,
        ArtifactKind.VESSELNESS_MAP,
    )
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="threshold",
            label="Threshold",
            type=ParameterType.INT,
            default=127,
            min=0,
            max=255,
            step=1,
        ),
        ParameterDefinition(
            name="invert",
            label="Invert",
            type=ParameterType.BOOL,
            default=False,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        validated = self.validate_params(params)
        gray = _to_uint8_gray(image)
        mode = cv2.THRESH_BINARY_INV if validated["invert"] else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, int(validated["threshold"]), 255, mode)
        return to_bgr(binary)

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        out = self.apply(ndarray_for_legacy_ops(artifact), params)
        return artifact_from_ndarray(
            ensure_grayscale(out),
            kind=ArtifactKind.MASK_BINARY,
            color_space="mask",
            metadata={"algorithm_id": self.id},
        )
