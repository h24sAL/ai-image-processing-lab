"""Quantitative evaluation metrics (Phase 1).

AI recommendations must consume these metrics rather than inventing optimality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.core.image_utils import ensure_grayscale


@dataclass
class EvaluationResult:
    metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"metrics": self.metrics, "notes": self.notes}


class EvaluationEngine:
    """Compute quantitative metrics between reference and processed images."""

    PHASE1_METRICS = ("mse", "psnr", "ssim", "edge_density")

    def evaluate(
        self,
        reference: np.ndarray,
        processed: np.ndarray,
        *,
        processing_time_ms: float | None = None,
        metrics: list[str] | None = None,
    ) -> EvaluationResult:
        selected = metrics or list(self.PHASE1_METRICS)
        ref_gray = ensure_grayscale(reference)
        proc_gray = ensure_grayscale(processed)

        if ref_gray.shape != proc_gray.shape:
            proc_gray = cv2.resize(
                proc_gray,
                (ref_gray.shape[1], ref_gray.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

        result = EvaluationResult()
        notes: list[str] = []

        for name in selected:
            if name == "mse":
                result.metrics["mse"] = float(self._mse(ref_gray, proc_gray))
            elif name == "psnr":
                result.metrics["psnr"] = float(self._psnr(ref_gray, proc_gray))
            elif name == "ssim":
                result.metrics["ssim"] = float(self._ssim(ref_gray, proc_gray))
            elif name == "edge_density":
                result.metrics["edge_density"] = float(self._edge_density(proc_gray))
            else:
                notes.append(f"Unsupported metric skipped: {name}")

        if processing_time_ms is not None:
            result.metrics["processing_time_ms"] = float(processing_time_ms)

        result.notes = notes
        return result

    def compare_candidates(
        self,
        reference: np.ndarray,
        candidates: dict[str, np.ndarray],
        *,
        times_ms: dict[str, float] | None = None,
    ) -> dict[str, EvaluationResult]:
        times_ms = times_ms or {}
        return {
            name: self.evaluate(
                reference,
                image,
                processing_time_ms=times_ms.get(name),
            )
            for name, image in candidates.items()
        }

    @staticmethod
    def _mse(ref: np.ndarray, proc: np.ndarray) -> float:
        diff = ref.astype(np.float64) - proc.astype(np.float64)
        return float(np.mean(diff**2))

    @staticmethod
    def _psnr(ref: np.ndarray, proc: np.ndarray) -> float:
        mse = EvaluationEngine._mse(ref, proc)
        if mse == 0:
            return float("inf")
        return float(peak_signal_noise_ratio(ref, proc, data_range=255))

    @staticmethod
    def _ssim(ref: np.ndarray, proc: np.ndarray) -> float:
        score = structural_similarity(ref, proc, data_range=255)
        return float(score)

    @staticmethod
    def _edge_density(image: np.ndarray) -> float:
        edges = cv2.Canny(image, 50, 150)
        return float(np.count_nonzero(edges) / edges.size)
