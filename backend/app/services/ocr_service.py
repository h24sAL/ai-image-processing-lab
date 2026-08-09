"""OCR engine service (optional pytesseract; heuristic fallback always available)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from app.core.image_utils import ensure_grayscale


@dataclass
class OCRResult:
    engine: str
    text: str
    confidence: float | None
    char_count: int
    word_count: int
    regions: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OCRService:
    def available_engines(self) -> list[str]:
        engines = ["heuristic"]
        if self._has_tesseract():
            engines.append("tesseract")
        return engines

    def extract(self, image: np.ndarray, *, engine: str = "auto") -> OCRResult:
        chosen = engine
        if engine == "auto":
            chosen = "tesseract" if self._has_tesseract() else "heuristic"

        if chosen == "tesseract":
            return self._extract_tesseract(image)
        if chosen == "heuristic":
            return self._extract_heuristic(image)
        raise ValueError(f"Unknown OCR engine: {engine}")

    def character_accuracy(self, predicted: str, ground_truth: str) -> float:
        pred = predicted.strip()
        truth = ground_truth.strip()
        if not truth:
            return 0.0
        # Levenshtein-based accuracy
        dist = self._levenshtein(pred, truth)
        return float(max(0.0, 1.0 - dist / max(len(truth), 1)))

    def character_error_rate(self, predicted: str, ground_truth: str) -> float:
        return float(1.0 - self.character_accuracy(predicted, ground_truth))

    def _extract_tesseract(self, image: np.ndarray) -> OCRResult:
        import pytesseract  # type: ignore

        gray = ensure_grayscale(image)
        text = pytesseract.image_to_string(gray) or ""
        conf = None
        try:
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
            confs = [float(c) for c in data.get("conf", []) if str(c).lstrip("-").isdigit() and float(c) >= 0]
            conf = float(np.mean(confs)) if confs else None
        except Exception:  # noqa: BLE001
            conf = None
        words = [w for w in text.split() if w]
        return OCRResult(
            engine="tesseract",
            text=text.strip(),
            confidence=conf,
            char_count=len(text.strip()),
            word_count=len(words),
            notes=["Extracted with pytesseract. Install Tesseract OCR binary on the host."],
        )

    def _extract_heuristic(self, image: np.ndarray) -> OCRResult:
        gray = ensure_grayscale(image)
        # Estimate text-likeness via MSER density; no actual characters without OCR engine.
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)
        boxes: list[dict[str, Any]] = []
        for pts in regions[:200]:
            x, y, w, h = cv2.boundingRect(pts)
            area = w * h
            if area < 40 or area > 12000:
                continue
            boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})
        return OCRResult(
            engine="heuristic",
            text="",
            confidence=None,
            char_count=0,
            word_count=0,
            regions=boxes,
            notes=[
                "Tesseract not available. Returned text-region proposals only.",
                "Install pytesseract + Tesseract OCR for real character recognition.",
            ],
        )

    @staticmethod
    def _has_tesseract() -> bool:
        try:
            import pytesseract  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _levenshtein(a: str, b: str) -> int:
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            cur = [i]
            for j, cb in enumerate(b, start=1):
                ins = cur[j - 1] + 1
                delete = prev[j] + 1
                sub = prev[j - 1] + (0 if ca == cb else 1)
                cur.append(min(ins, delete, sub))
            prev = cur
        return prev[-1]
