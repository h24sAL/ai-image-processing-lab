"""Contrast / intensity algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.image_utils import ensure_grayscale, to_bgr


@register_algorithm
class HistogramEqualization(BaseAlgorithm):
    id = "histogram_equalization"
    name = "Histogram Equalization"
    category = "Contrast / Intensity"
    description = (
        "Global histogram equalization (諧調平坦化). "
        "Spreads intensity across the full range; may amplify noise."
    )
    phase = 4
    tags = ["histogram", "equalization", "contrast"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="mode",
            label="Mode",
            type=ParameterType.SELECT,
            default="luminance",
            options=["luminance", "grayscale"],
            description="luminance=equalize L in LAB; grayscale=convert then equalize.",
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        mode = str(params["mode"])
        if mode == "grayscale" or image.ndim == 2 or (
            image.ndim == 3 and image.shape[2] == 1
        ):
            gray = ensure_grayscale(image)
            return to_bgr(cv2.equalizeHist(gray))

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = cv2.equalizeHist(l)
        return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


@register_algorithm
class CLAHE(BaseAlgorithm):
    id = "clahe"
    name = "CLAHE"
    category = "Contrast / Intensity"
    description = (
        "Contrast Limited Adaptive Histogram Equalization "
        "(局所諧調補正。グローバル平坦化よりノイズ増幅を抑えやすい)."
    )
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="clip_limit",
            label="Clip Limit",
            type=ParameterType.FLOAT,
            default=2.0,
            min=0.1,
            max=40.0,
            step=0.1,
        ),
        ParameterDefinition(
            name="tile_grid_size",
            label="Tile Grid Size",
            type=ParameterType.INT,
            default=8,
            min=2,
            max=32,
            step=1,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        clip = float(params["clip_limit"])
        tile = int(params["tile_grid_size"])
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))

        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            gray = ensure_grayscale(image)
            return to_bgr(clahe.apply(gray))

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = clahe.apply(l)
        merged = cv2.merge([l2, a, b])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
