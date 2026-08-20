"""Built-in detectors. Prefer OpenCV bundled models; fall back if unavailable."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import ndarray_for_legacy_ops
from app.core.artifacts.types import Detection, TypedArtifact, artifact_from_detections
from app.core.image_utils import ensure_grayscale, ensure_uint8, to_bgr


def _haar_available() -> bool:
    return hasattr(cv2, "CascadeClassifier") and bool(
        getattr(getattr(cv2, "data", None), "haarcascades", None)
    )


def _hog_available() -> bool:
    return hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector")


def _draw_detections(bgr: np.ndarray, detections: list[Detection], color: tuple[int, int, int]) -> np.ndarray:
    out = bgr.copy()
    for det in detections:
        x, y, w, h = int(det.x), int(det.y), int(det.w), int(det.h)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            out,
            f"{det.class_id}:{det.score:.2f}",
            (x, max(0, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def _fallback_detections(bgr: np.ndarray, *, label: str) -> tuple[np.ndarray, list[Detection]]:
    gray = ensure_grayscale(bgr)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[Detection] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 120:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        detections.append(
            Detection.from_xywh(
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                score=0.5,
                class_id=label,
            )
        )
    out = _draw_detections(bgr, detections, (0, 200, 120))
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 1, cv2.LINE_AA)
    return out, detections


@register_algorithm
class HaarCascadeDetection(BaseAlgorithm):
    id = "haar_cascade"
    name = "Haar Cascade Detection"
    category = "Object Detection"
    description = "OpenCV bundled Haar cascade detector (faces by default). Requires OpenCV 4.x data."
    phase = 4
    tags = ["detection", "haar", "model-pack"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.DETECTIONS
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="cascade",
            label="Cascade",
            type=ParameterType.SELECT,
            default="frontalface",
            options=["frontalface", "eye", "smile"],
        ),
        ParameterDefinition(
            name="scale_factor",
            label="Scale Factor",
            type=ParameterType.FLOAT,
            default=1.1,
            min=1.05,
            max=1.5,
            step=0.01,
        ),
        ParameterDefinition(
            name="min_neighbors",
            label="Min Neighbors",
            type=ParameterType.INT,
            default=5,
            min=1,
            max=20,
            step=1,
        ),
    ]

    def _detect(self, image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, list[Detection]]:
        bgr = ensure_uint8(image if image.ndim == 3 else to_bgr(image))
        if not _haar_available():
            return _fallback_detections(bgr, label="haar-unavailable")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        cascade_name = {
            "frontalface": "haarcascade_frontalface_default.xml",
            "eye": "haarcascade_eye.xml",
            "smile": "haarcascade_smile.xml",
        }[str(params["cascade"])]
        path = cv2.data.haarcascades + cascade_name
        detector = cv2.CascadeClassifier(path)
        if detector.empty():
            return _fallback_detections(bgr, label="haar-missing-xml")
        boxes = detector.detectMultiScale(
            gray,
            scaleFactor=float(params["scale_factor"]),
            minNeighbors=int(params["min_neighbors"]),
        )
        class_id = str(params["cascade"])
        detections = [
            Detection.from_xywh(
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                score=1.0,
                class_id=class_id,
            )
            for x, y, w, h in boxes
        ]
        return _draw_detections(bgr, detections, (255, 180, 40)), detections

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        overlay, _ = self._detect(image, params)
        return overlay

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        overlay, detections = self._detect(ndarray_for_legacy_ops(artifact), params)
        return artifact_from_detections(
            detections,
            reference_shape=overlay.shape[:2],
            metadata={"algorithm_id": self.id},
        )


@register_algorithm
class HogPeopleDetection(BaseAlgorithm):
    id = "hog_people"
    name = "HOG People Detection"
    category = "Object Detection"
    description = "OpenCV HOG + SVM default people detector when available."
    phase = 4
    tags = ["detection", "hog", "model-pack"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.DETECTIONS
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="hit_threshold",
            label="Hit Threshold",
            type=ParameterType.FLOAT,
            default=0.0,
            min=-2.0,
            max=2.0,
            step=0.1,
        ),
        ParameterDefinition(
            name="scale",
            label="Pyramid Scale",
            type=ParameterType.FLOAT,
            default=1.05,
            min=1.01,
            max=1.2,
            step=0.01,
        ),
    ]

    def _detect(self, image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, list[Detection]]:
        bgr = ensure_uint8(image if image.ndim == 3 else to_bgr(image))
        if not _hog_available():
            return _fallback_detections(bgr, label="hog-unavailable")
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        boxes, weights = hog.detectMultiScale(
            bgr,
            hitThreshold=float(params["hit_threshold"]),
            winStride=(8, 8),
            padding=(8, 8),
            scale=float(params["scale"]),
        )
        detections = [
            Detection.from_xywh(
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                score=float(score),
                class_id="person",
            )
            for (x, y, w, h), score in zip(list(boxes), list(weights), strict=False)
        ]
        return _draw_detections(bgr, detections, (40, 200, 255)), detections

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        overlay, _ = self._detect(image, params)
        return overlay

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        overlay, detections = self._detect(ndarray_for_legacy_ops(artifact), params)
        return artifact_from_detections(
            detections,
            reference_shape=overlay.shape[:2],
            metadata={"algorithm_id": self.id},
        )
