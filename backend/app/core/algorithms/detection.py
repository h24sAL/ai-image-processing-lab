"""Phase 4 object detection (classical contour detector; ONNX via plugin/optional)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.image_utils import ensure_grayscale, to_bgr


@register_algorithm
class ContourObjectDetection(BaseAlgorithm):
    id = "contour_detection"
    name = "Contour Object Detection"
    category = "Object Detection"
    description = (
        "Detect object-like regions via contours and draw bounding boxes. "
        "Use ONNX/YOLO plugins for deep detectors."
    )
    phase = 4
    tags = ["detection", "bbox"]
    parameters = [
        ParameterDefinition(
            name="min_area",
            label="Min Area",
            type=ParameterType.INT,
            default=100,
            min=10,
            max=50000,
            step=10,
        ),
        ParameterDefinition(
            name="blur_ksize",
            label="Blur Kernel",
            type=ParameterType.SELECT,
            default=5,
            options=[3, 5, 7],
        ),
        ParameterDefinition(
            name="canny_low",
            label="Canny Low",
            type=ParameterType.INT,
            default=50,
            min=0,
            max=255,
            step=1,
        ),
        ParameterDefinition(
            name="canny_high",
            label="Canny High",
            type=ParameterType.INT,
            default=150,
            min=0,
            max=255,
            step=1,
        ),
    ]

    def validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        validated = super().validate_params(params)
        if validated["canny_low"] > validated["canny_high"]:
            raise ValueError("canny_low must be <= canny_high")
        return validated

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        bgr = image if image.ndim == 3 else to_bgr(image)
        gray = ensure_grayscale(bgr)
        k = int(params["blur_ksize"])
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
        edges = cv2.Canny(blurred, int(params["canny_low"]), int(params["canny_high"]))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = bgr.copy()
        min_area = int(params["min_area"])
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 120), 2)
            cv2.putText(
                out,
                f"{int(area)}",
                (x, max(0, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 120),
                1,
                cv2.LINE_AA,
            )
        return out
