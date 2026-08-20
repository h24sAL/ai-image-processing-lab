"""Phase 4 object detection (classical contour detector; ONNX via plugin/optional)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import ndarray_for_legacy_ops
from app.core.artifacts.types import Detection, TypedArtifact, artifact_from_detections
from app.core.image_utils import ensure_grayscale, to_bgr


@register_algorithm
class ContourObjectDetection(BaseAlgorithm):
    id = "contour_detection"
    name = "Contour Object Detection"
    category = "Object Detection"
    description = (
        "Detect object-like regions via contours. Raw output is DETECTIONS "
        "(boxes/scores/class_ids); overlays are preview-only."
    )
    phase = 4
    tags = ["detection", "bbox"]
    input_types = (
        ArtifactKind.IMAGE_COLOR,
        ArtifactKind.IMAGE_GRAY,
        ArtifactKind.MASK_BINARY,
    )
    output_type = ArtifactKind.DETECTIONS
    types_declared = True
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

    def _detect(self, image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, list[Detection]]:
        bgr = image if image.ndim == 3 else to_bgr(image)
        if bgr.dtype != np.uint8:
            from app.core.image_utils import ensure_uint8

            bgr = ensure_uint8(bgr)
        gray = ensure_grayscale(bgr)
        k = int(params["blur_ksize"])
        blurred = cv2.GaussianBlur(gray, (k, k), 0)
        edges = cv2.Canny(blurred, int(params["canny_low"]), int(params["canny_high"]))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []
        min_area = int(params["min_area"])
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            score = min(1.0, area / max(float(min_area) * 10.0, 1.0))
            detections.append(
                Detection.from_xywh(
                    x=float(x),
                    y=float(y),
                    w=float(w),
                    h=float(h),
                    score=score,
                    class_id="object",
                )
            )

        out = bgr.copy()
        for det in detections:
            x, y, w, h = int(det.box.x), int(det.box.y), int(det.box.w), int(det.box.h)
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 120), 2)
            cv2.putText(
                out,
                f"{det.score:.2f}",
                (x, max(0, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 120),
                1,
                cv2.LINE_AA,
            )
        return out, detections

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        overlay, _ = self._detect(image, params)
        return overlay

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        overlay, detections = self._detect(ndarray_for_legacy_ops(artifact), params)
        h, w = overlay.shape[:2]
        return artifact_from_detections(
            detections,
            reference_shape=(h, w),
            metadata={"algorithm_id": self.id},
        )
