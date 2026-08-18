"""Thresholding algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.image_utils import ensure_grayscale, to_bgr


@register_algorithm
class OtsuThreshold(BaseAlgorithm):
    id = "otsu"
    name = "Otsu Threshold"
    category = "Thresholding"
    description = "Automatic binary threshold using Otsu's method."
    parameters = []

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        gray = ensure_grayscale(image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return to_bgr(binary)


@register_algorithm
class FixedThreshold(BaseAlgorithm):
    id = "threshold"
    name = "Fixed Threshold"
    category = "Thresholding"
    description = "Binary threshold using a fixed intensity value (0-255)."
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
        gray = ensure_grayscale(image)
        mode = cv2.THRESH_BINARY_INV if validated["invert"] else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, int(validated["threshold"]), 255, mode)
        return to_bgr(binary)
