"""Quantitative evaluation metrics.

AI recommendations must consume these metrics rather than inventing optimality.
Phase 1: mse, psnr, ssim, edge_density, processing_time_ms
Phase 2: sharpness, contrast, edge_continuity, edge_preservation, noise_estimate
Phase 4: region_count, detection_density, text_region_density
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
    PHASE2_METRICS = (
        "sharpness",
        "contrast",
        "edge_continuity",
        "edge_preservation",
        "noise_estimate",
    )
    PHASE4_METRICS = (
        "region_count",
        "detection_density",
        "text_region_density",
    )
    ALL_METRICS = PHASE1_METRICS + PHASE2_METRICS + PHASE4_METRICS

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
            try:
                if name == "mse":
                    result.metrics["mse"] = float(self._mse(ref_gray, proc_gray))
                elif name == "psnr":
                    result.metrics["psnr"] = float(self._psnr(ref_gray, proc_gray))
                elif name == "ssim":
                    result.metrics["ssim"] = float(self._ssim(ref_gray, proc_gray))
                elif name == "edge_density":
                    result.metrics["edge_density"] = float(self._edge_density(proc_gray))
                elif name == "sharpness":
                    result.metrics["sharpness"] = float(self._sharpness(proc_gray))
                elif name == "contrast":
                    result.metrics["contrast"] = float(self._contrast(proc_gray))
                elif name == "edge_continuity":
                    result.metrics["edge_continuity"] = float(self._edge_continuity(proc_gray))
                elif name == "edge_preservation":
                    result.metrics["edge_preservation"] = float(
                        self._edge_preservation(ref_gray, proc_gray)
                    )
                elif name == "noise_estimate":
                    result.metrics["noise_estimate"] = float(self._noise_estimate(proc_gray))
                elif name == "region_count":
                    result.metrics["region_count"] = float(self._region_count(proc_gray))
                elif name == "detection_density":
                    result.metrics["detection_density"] = float(
                        self._detection_density(proc_gray)
                    )
                elif name == "text_region_density":
                    result.metrics["text_region_density"] = float(
                        self._text_region_density(proc_gray)
                    )
                else:
                    notes.append(f"Unsupported metric skipped: {name}")
            except Exception as exc:  # noqa: BLE001 - keep evaluation resilient
                notes.append(f"Metric '{name}' failed: {exc}")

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
        metrics: list[str] | None = None,
    ) -> dict[str, EvaluationResult]:
        times_ms = times_ms or {}
        return {
            name: self.evaluate(
                reference,
                image,
                processing_time_ms=times_ms.get(name),
                metrics=metrics,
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

    @staticmethod
    def _sharpness(image: np.ndarray) -> float:
        lap = cv2.Laplacian(image, cv2.CV_64F)
        return float(lap.var())

    @staticmethod
    def _contrast(image: np.ndarray) -> float:
        return float(np.std(image.astype(np.float64)))

    @staticmethod
    def _edge_continuity(image: np.ndarray) -> float:
        edges = cv2.Canny(image, 50, 150)
        edge_count = int(np.count_nonzero(edges))
        if edge_count == 0:
            return 0.0
        num_labels, _ = cv2.connectedComponents(edges)
        components = max(num_labels - 1, 1)
        # Higher ratio of edge pixels per component => more continuous edges.
        return float(edge_count / components / edges.size * 10.0)

    @staticmethod
    def _edge_preservation(ref: np.ndarray, proc: np.ndarray) -> float:
        ref_edges = cv2.Canny(ref, 50, 150).astype(np.float64)
        proc_edges = cv2.Canny(proc, 50, 150).astype(np.float64)
        ref_flat = ref_edges.ravel()
        proc_flat = proc_edges.ravel()
        if ref_flat.std() < 1e-9 or proc_flat.std() < 1e-9:
            return 0.0
        corr = np.corrcoef(ref_flat, proc_flat)[0, 1]
        if np.isnan(corr):
            return 0.0
        return float(max(0.0, min(1.0, corr)))

    @staticmethod
    def _noise_estimate(image: np.ndarray) -> float:
        """High-frequency residual energy (lower usually means less noise)."""
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        residual = image.astype(np.float64) - blurred.astype(np.float64)
        return float(np.std(residual))

    @staticmethod
    def _region_count(image: np.ndarray) -> float:
        q = (image // 32).astype(np.uint8)
        return float(len(np.unique(q)))

    @staticmethod
    def _detection_density(image: np.ndarray) -> float:
        edges = cv2.Canny(image, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) >= 50]
        return float(min(1.0, sum(areas) / max(image.size, 1)))

    @staticmethod
    def _text_region_density(image: np.ndarray) -> float:
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(image)
        if not regions:
            return 0.0
        covered = np.zeros(image.shape[:2], dtype=np.uint8)
        for pts in regions[:300]:
            x, y, w, h = cv2.boundingRect(pts)
            area = w * h
            if area < 40 or area > 12000:
                continue
            covered[y : y + h, x : x + w] = 1
        return float(np.count_nonzero(covered) / covered.size)
