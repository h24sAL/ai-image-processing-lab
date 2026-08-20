"""Color processing algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.image_utils import to_bgr


@register_algorithm
class Grayscale(BaseAlgorithm):
    id = "grayscale"
    name = "Grayscale"
    category = "Color Processing"
    description = "Convert BGR image to grayscale (returned as 3-channel BGR for pipeline compatibility)."
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = []

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        if image.ndim == 2:
            return to_bgr(image)
        if image.ndim == 3 and image.shape[2] == 1:
            return to_bgr(image[:, :, 0])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return to_bgr(gray)


@register_algorithm
class GreenChannel(BaseAlgorithm):
    id = "green_channel"
    name = "Green Channel"
    category = "Color Processing"
    description = "Extract the green channel and return it as a 3-channel grayscale image."
    phase = 4
    tags = ["color", "channel", "green"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = []

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        if image.ndim == 2:
            return to_bgr(image)
        if image.ndim == 3 and image.shape[2] == 1:
            return to_bgr(image[:, :, 0])
        green = image[:, :, 1]
        return to_bgr(green)
