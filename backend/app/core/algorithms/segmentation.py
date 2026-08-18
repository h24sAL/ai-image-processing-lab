"""Phase 4 segmentation algorithms (classical, always available)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.image_utils import ensure_grayscale, to_bgr


def _binary_mask(image: np.ndarray, threshold: int, invert: bool) -> np.ndarray:
    gray = ensure_grayscale(image)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if threshold <= 0:
        mode |= cv2.THRESH_OTSU
        _, binary = cv2.threshold(gray, 0, 255, mode)
    else:
        _, binary = cv2.threshold(gray, int(threshold), 255, mode)
    return binary


@register_algorithm
class KMeansSegmentation(BaseAlgorithm):
    id = "kmeans_segmentation"
    name = "K-Means Segmentation"
    category = "Segmentation"
    description = "Color clustering segmentation with K-Means."
    phase = 4
    tags = ["segmentation"]
    parameters = [
        ParameterDefinition(
            name="k",
            label="Clusters (K)",
            type=ParameterType.INT,
            default=3,
            min=2,
            max=8,
            step=1,
        ),
        ParameterDefinition(
            name="attempts",
            label="Attempts",
            type=ParameterType.INT,
            default=3,
            min=1,
            max=10,
            step=1,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        k = int(params["k"])
        attempts = int(params["attempts"])
        bgr = image if image.ndim == 3 else to_bgr(image)
        data = bgr.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
        _, labels, centers = cv2.kmeans(
            data, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
        )
        centers = centers.astype(np.uint8)
        segmented = centers[labels.flatten()].reshape(bgr.shape)
        return segmented


@register_algorithm
class WatershedSegmentation(BaseAlgorithm):
    id = "watershed_segmentation"
    name = "Watershed Segmentation"
    category = "Segmentation"
    description = "Marker-based watershed segmentation for separating touching objects."
    phase = 4
    tags = ["segmentation", "watershed"]
    parameters = [
        ParameterDefinition(
            name="binary_threshold",
            label="Binary Threshold",
            type=ParameterType.INT,
            default=0,
            min=0,
            max=255,
            step=1,
            description="0 = Otsu",
        ),
        ParameterDefinition(
            name="dist_ratio",
            label="Distance Ratio",
            type=ParameterType.FLOAT,
            default=0.4,
            min=0.1,
            max=0.9,
            step=0.05,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        bgr = image if image.ndim == 3 else to_bgr(image)
        gray = ensure_grayscale(bgr)
        thr = int(params["binary_threshold"])
        if thr <= 0:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)

        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, float(params["dist_ratio"]) * dist.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(bgr.copy(), markers)

        overlay = bgr.copy()
        overlay[markers == -1] = (0, 255, 255)
        # Colorize regions lightly
        colored = np.zeros_like(bgr)
        for label in np.unique(markers):
            if label <= 1:
                continue
            mask = markers == label
            color = np.array(
                [
                    (37 * label) % 255,
                    (17 * label) % 255,
                    (97 * label) % 255,
                ],
                dtype=np.uint8,
            )
            colored[mask] = color
        blended = cv2.addWeighted(overlay, 0.55, colored, 0.45, 0)
        return blended


@register_algorithm
class SmallRegionRemoval(BaseAlgorithm):
    id = "small_region_removal"
    name = "Small Region Removal"
    category = "Segmentation"
    description = "Remove connected components smaller than a minimum area from a binary-like mask."
    phase = 4
    tags = ["segmentation", "cleanup", "connected-components"]
    parameters = [
        ParameterDefinition(
            name="min_area",
            label="Min Area",
            type=ParameterType.INT,
            default=64,
            min=1,
            max=50000,
            step=1,
        ),
        ParameterDefinition(
            name="threshold",
            label="Threshold",
            type=ParameterType.INT,
            default=0,
            min=0,
            max=255,
            step=1,
            description="0 = Otsu",
        ),
        ParameterDefinition(
            name="invert",
            label="Invert",
            type=ParameterType.BOOL,
            default=False,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        binary = _binary_mask(image, int(params["threshold"]), bool(params["invert"]))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        cleaned = np.zeros_like(binary)
        min_area = int(params["min_area"])
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= min_area:
                cleaned[labels == label] = 255
        return to_bgr(cleaned)


@register_algorithm
class ShapeFilter(BaseAlgorithm):
    id = "shape_filter"
    name = "Shape Filter"
    category = "Segmentation"
    description = "Keep connected regions whose area/shape descriptors fall in configured ranges."
    phase = 4
    tags = ["segmentation", "shape", "filter"]
    parameters = [
        ParameterDefinition(
            name="threshold",
            label="Threshold",
            type=ParameterType.INT,
            default=0,
            min=0,
            max=255,
            step=1,
            description="0 = Otsu",
        ),
        ParameterDefinition(
            name="invert",
            label="Invert",
            type=ParameterType.BOOL,
            default=False,
        ),
        ParameterDefinition(
            name="min_area",
            label="Min Area",
            type=ParameterType.INT,
            default=64,
            min=1,
            max=50000,
            step=1,
        ),
        ParameterDefinition(
            name="max_area",
            label="Max Area",
            type=ParameterType.INT,
            default=1000000,
            min=1,
            max=5000000,
            step=1,
        ),
        ParameterDefinition(
            name="min_aspect_ratio",
            label="Min Aspect Ratio",
            type=ParameterType.FLOAT,
            default=0.2,
            min=0.01,
            max=10.0,
            step=0.05,
        ),
        ParameterDefinition(
            name="max_aspect_ratio",
            label="Max Aspect Ratio",
            type=ParameterType.FLOAT,
            default=5.0,
            min=0.05,
            max=20.0,
            step=0.05,
        ),
        ParameterDefinition(
            name="min_circularity",
            label="Min Circularity",
            type=ParameterType.FLOAT,
            default=0.0,
            min=0.0,
            max=1.0,
            step=0.05,
        ),
        ParameterDefinition(
            name="min_solidity",
            label="Min Solidity",
            type=ParameterType.FLOAT,
            default=0.0,
            min=0.0,
            max=1.0,
            step=0.05,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        binary = _binary_mask(image, int(params["threshold"]), bool(params["invert"]))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(binary)

        min_area = float(params["min_area"])
        max_area = float(params["max_area"])
        min_ar = float(params["min_aspect_ratio"])
        max_ar = float(params["max_aspect_ratio"])
        min_circularity = float(params["min_circularity"])
        min_solidity = float(params["min_solidity"])

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / max(h, 1)
            if aspect_ratio < min_ar or aspect_ratio > max_ar:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            circularity = 0.0 if perimeter <= 1e-6 else float(4.0 * np.pi * area / (perimeter**2))
            if circularity < min_circularity:
                continue
            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            solidity = 0.0 if hull_area <= 1e-6 else area / hull_area
            if solidity < min_solidity:
                continue
            cv2.drawContours(out, [contour], -1, 255, thickness=-1)

        return to_bgr(out)
