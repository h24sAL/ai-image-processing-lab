"""Built-in detectors. Prefer OpenCV bundled models; fall back if unavailable."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.image_utils import ensure_grayscale, to_bgr


def _haar_available() -> bool:
    return hasattr(cv2, "CascadeClassifier") and bool(
        getattr(getattr(cv2, "data", None), "haarcascades", None)
    )


def _hog_available() -> bool:
    return hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector")


@register_algorithm
class HaarCascadeDetection(BaseAlgorithm):
    id = "haar_cascade"
    name = "Haar Cascade Detection"
    category = "Object Detection"
    description = "OpenCV bundled Haar cascade detector (faces by default). Requires OpenCV 4.x data."
    phase = 4
    tags = ["detection", "haar", "model-pack"]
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

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        if not _haar_available():
            return _fallback_boxes(image, label="haar-unavailable")
        bgr = image if image.ndim == 3 else to_bgr(image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        cascade_name = {
            "frontalface": "haarcascade_frontalface_default.xml",
            "eye": "haarcascade_eye.xml",
            "smile": "haarcascade_smile.xml",
        }[str(params["cascade"])]
        path = cv2.data.haarcascades + cascade_name
        detector = cv2.CascadeClassifier(path)
        if detector.empty():
            return _fallback_boxes(image, label="haar-missing-xml")
        boxes = detector.detectMultiScale(
            gray,
            scaleFactor=float(params["scale_factor"]),
            minNeighbors=int(params["min_neighbors"]),
        )
        out = bgr.copy()
        for x, y, w, h in boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 180, 40), 2)
        return out


@register_algorithm
class HogPeopleDetection(BaseAlgorithm):
    id = "hog_people"
    name = "HOG People Detection"
    category = "Object Detection"
    description = "OpenCV HOG + SVM default people detector when available."
    phase = 4
    tags = ["detection", "hog", "model-pack"]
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

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        if not _hog_available():
            return _fallback_boxes(image, label="hog-unavailable")
        bgr = image if image.ndim == 3 else to_bgr(image)
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        boxes, weights = hog.detectMultiScale(
            bgr,
            hitThreshold=float(params["hit_threshold"]),
            winStride=(8, 8),
            padding=(8, 8),
            scale=float(params["scale"]),
        )
        out = bgr.copy()
        for (x, y, w, h), score in zip(list(boxes), list(weights), strict=False):
            cv2.rectangle(out, (x, y), (x + w, y + h), (40, 200, 255), 2)
            cv2.putText(
                out,
                f"{float(score):.2f}",
                (x, max(0, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (40, 200, 255),
                1,
                cv2.LINE_AA,
            )
        return out


def _fallback_boxes(image: np.ndarray, *, label: str) -> np.ndarray:
    """Contour fallback so pipelines never hard-fail without bundled models."""
    bgr = image if image.ndim == 3 else to_bgr(image)
    gray = ensure_grayscale(bgr)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = bgr.copy()
    cv2.putText(
        out,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 140, 255),
        1,
        cv2.LINE_AA,
    )
    for cnt in contours:
        if cv2.contourArea(cnt) < 120:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 120), 2)
    return out
