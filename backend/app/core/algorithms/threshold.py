"""Thresholding algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm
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
