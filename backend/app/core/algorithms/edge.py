"""Edge detection algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import ndarray_for_legacy_ops
from app.core.artifacts.types import TypedArtifact, artifact_from_ndarray
from app.core.image_utils import ensure_grayscale, to_bgr


@register_algorithm
class SobelEdge(BaseAlgorithm):
    id = "sobel"
    name = "Sobel"
    category = "Edge Detection"
    description = "Compute Sobel gradient magnitude."
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.EDGE_RESPONSE
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="ksize",
            label="Kernel Size",
            type=ParameterType.SELECT,
            default=3,
            options=[1, 3, 5, 7],
        ),
        ParameterDefinition(
            name="dx",
            label="Order X",
            type=ParameterType.SELECT,
            default=1,
            options=[0, 1, 2],
        ),
        ParameterDefinition(
            name="dy",
            label="Order Y",
            type=ParameterType.SELECT,
            default=1,
            options=[0, 1, 2],
        ),
    ]

    def _magnitude(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        gray = ensure_grayscale(image)
        dx = int(params["dx"])
        dy = int(params["dy"])
        if dx == 0 and dy == 0:
            raise ValueError("At least one of dx or dy must be non-zero")
        grad_x = cv2.Sobel(gray, cv2.CV_64F, dx, 0, ksize=int(params["ksize"]))
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, dy, ksize=int(params["ksize"]))
        return cv2.magnitude(grad_x, grad_y)

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        magnitude = self._magnitude(image, params)
        normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        return to_bgr(normalized.astype(np.uint8))

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        magnitude = self._magnitude(ndarray_for_legacy_ops(artifact), params)
        return artifact_from_ndarray(
            magnitude.astype(np.float64),
            kind=ArtifactKind.EDGE_RESPONSE,
            color_space="edge",
            metadata={"algorithm_id": self.id},
        )


@register_algorithm
class CannyEdge(BaseAlgorithm):
    id = "canny"
    name = "Canny"
    category = "Edge Detection"
    description = "Canny edge detector."
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.EDGE_RESPONSE
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="threshold_low",
            label="Threshold Low",
            type=ParameterType.INT,
            default=50,
            min=0,
            max=255,
            step=1,
        ),
        ParameterDefinition(
            name="threshold_high",
            label="Threshold High",
            type=ParameterType.INT,
            default=150,
            min=0,
            max=255,
            step=1,
        ),
        ParameterDefinition(
            name="aperture_size",
            label="Aperture Size",
            type=ParameterType.SELECT,
            default=3,
            options=[3, 5, 7],
        ),
    ]

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        validated = super().validate_params(params)
        if validated["threshold_low"] > validated["threshold_high"]:
            raise ValueError("threshold_low must be <= threshold_high")
        return validated

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        gray = ensure_grayscale(image)
        low = int(params["threshold_low"])
        high = int(params["threshold_high"])
        if low > high:
            raise ValueError("threshold_low must be <= threshold_high")
        edges = cv2.Canny(gray, low, high, apertureSize=int(params["aperture_size"]))
        return to_bgr(edges)

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        gray = ensure_grayscale(ndarray_for_legacy_ops(artifact))
        low = int(params["threshold_low"])
        high = int(params["threshold_high"])
        if low > high:
            raise ValueError("threshold_low must be <= threshold_high")
        edges = cv2.Canny(gray, low, high, apertureSize=int(params["aperture_size"]))
        return artifact_from_ndarray(
            edges.astype(np.float64),
            kind=ArtifactKind.EDGE_RESPONSE,
            color_space="edge",
            metadata={"algorithm_id": self.id},
        )
