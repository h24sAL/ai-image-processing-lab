"""Structured object detection service (classical + optional ONNX hook)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.image_utils import ensure_grayscale, to_bgr


@dataclass
class Detection:
    label: str
    confidence: float
    x: int
    y: int
    w: int
    h: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionResult:
    engine: str
    detections: list[Detection] = field(default_factory=list)
    annotated_image: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self, *, include_image: bool = False) -> dict[str, Any]:
        payload = {
            "engine": self.engine,
            "detections": [d.to_dict() for d in self.detections],
            "count": len(self.detections),
            "notes": self.notes,
        }
        if include_image and self.annotated_image is not None:
            from app.core.image_io import image_to_base64_png

            payload["annotated_base64"] = image_to_base64_png(self.annotated_image)
        return payload


class DetectionService:
    def detect(
        self,
        image: np.ndarray,
        *,
        engine: str = "contour",
        min_area: int = 100,
        model_path: str | None = None,
        conf_threshold: float = 0.25,
    ) -> DetectionResult:
        if engine == "contour":
            return self._detect_contours(image, min_area=min_area)
        if engine == "onnx_yolo":
            return self._detect_onnx(image, model_path=model_path, conf_threshold=conf_threshold)
        raise ValueError(f"Unknown detection engine: {engine}")

    def _detect_contours(self, image: np.ndarray, *, min_area: int) -> DetectionResult:
        bgr = image if image.ndim == 3 else to_bgr(image)
        gray = ensure_grayscale(bgr)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: list[Detection] = []
        out = bgr.copy()
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            score = float(min(0.99, area / (gray.size * 0.05 + 1e-6)))
            dets.append(
                Detection(label=f"object_{i+1}", confidence=score, x=int(x), y=int(y), w=int(w), h=int(h))
            )
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 120), 2)
        return DetectionResult(
            engine="contour",
            detections=dets,
            annotated_image=out,
            notes=["Classical contour detector. Swap to onnx_yolo with a model file for deep detection."],
        )

    def _detect_onnx(
        self,
        image: np.ndarray,
        *,
        model_path: str | None,
        conf_threshold: float,
    ) -> DetectionResult:
        if not model_path:
            raise ValueError("model_path is required for onnx_yolo")
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "onnxruntime is not installed. pip install onnxruntime"
            ) from exc

        # Minimal generic YOLO-like postprocess is model-specific.
        # Here we validate session load and fall back to contour with a note,
        # so the API remains usable without hard-coding a particular export format.
        _ = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        result = self._detect_contours(image, min_area=100)
        result.engine = "onnx_yolo_fallback_contour"
        result.notes = [
            f"Loaded ONNX model: {path.name}.",
            "Generic YOLO decode varies by export; using contour fallback until a model-specific decoder plugin is provided.",
            f"Requested conf_threshold={conf_threshold}.",
        ]
        return result
