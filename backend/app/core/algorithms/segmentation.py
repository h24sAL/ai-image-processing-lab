"""Phase 4 segmentation algorithms (classical, always available)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.image_utils import ensure_grayscale, to_bgr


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
