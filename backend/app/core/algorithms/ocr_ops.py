"""Phase 4 OCR-oriented processing algorithms."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.image_utils import ensure_grayscale, to_bgr


@register_algorithm
class OCRBinarize(BaseAlgorithm):
    id = "ocr_binarize"
    name = "OCR Binarize"
    category = "OCR"
    description = "Document-oriented adaptive/Otsu binarization for OCR pipelines."
    phase = 4
    tags = ["ocr", "binarize"]
    # Legacy apply returns BGR via to_bgr(binary), so output stays IMAGE_COLOR.
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="method",
            label="Method",
            type=ParameterType.SELECT,
            default="adaptive",
            options=["adaptive", "otsu"],
        ),
        ParameterDefinition(
            name="block_size",
            label="Adaptive Block Size",
            type=ParameterType.SELECT,
            default=15,
            options=[11, 15, 21, 31],
        ),
        ParameterDefinition(
            name="c",
            label="Adaptive C",
            type=ParameterType.INT,
            default=8,
            min=0,
            max=40,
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
        gray = ensure_grayscale(image)
        method = str(params["method"])
        if method == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            block = int(params["block_size"])
            if block % 2 == 0:
                block += 1
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block,
                int(params["c"]),
            )
        if bool(params["invert"]):
            binary = cv2.bitwise_not(binary)
        return to_bgr(binary)


@register_algorithm
class TextRegionHighlight(BaseAlgorithm):
    id = "text_region_highlight"
    name = "Text Region Highlight"
    category = "OCR"
    description = "Highlight likely text-like regions using MSER/contour heuristics."
    phase = 4
    tags = ["ocr", "text-region"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="min_area",
            label="Min Area",
            type=ParameterType.INT,
            default=60,
            min=10,
            max=20000,
            step=10,
        ),
        ParameterDefinition(
            name="max_area",
            label="Max Area",
            type=ParameterType.INT,
            default=8000,
            min=100,
            max=200000,
            step=50,
        ),
    ]

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        validated = super().validate_params(params)
        if validated["min_area"] >= validated["max_area"]:
            raise ValueError("min_area must be < max_area")
        return validated

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        bgr = image if image.ndim == 3 else to_bgr(image)
        gray = ensure_grayscale(bgr)
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)
        out = bgr.copy()
        min_area = int(params["min_area"])
        max_area = int(params["max_area"])
        for pts in regions:
            x, y, w, h = cv2.boundingRect(pts)
            area = w * h
            if area < min_area or area > max_area:
                continue
            aspect = w / max(h, 1)
            if aspect < 0.1 or aspect > 15:
                continue
            cv2.rectangle(out, (x, y), (x + w, y + h), (80, 180, 255), 1)
        return out
