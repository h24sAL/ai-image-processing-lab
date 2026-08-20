"""Phase 4 segmentation algorithms (classical, always available)."""

from __future__ import annotations

import logging
import os
from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.preview import ndarray_for_legacy_ops
from app.core.artifacts.types import TypedArtifact, artifact_from_ndarray
from app.core.image_utils import ensure_grayscale, to_bgr

logger = logging.getLogger(__name__)

# Last Shape Filter debug snapshot (unit tests / local inspection).
LAST_SHAPE_FILTER_DEBUG: dict[str, Any] = {}


def _as_uint8_gray(image: np.ndarray) -> np.ndarray:
    gray = ensure_grayscale(image)
    if gray.dtype != np.uint8:
        max_val = float(np.max(gray)) if gray.size else 0.0
        if np.issubdtype(gray.dtype, np.floating) and max_val <= 1.0:
            gray = (np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
    unique = np.unique(gray)
    if unique.size <= 2 and unique.size > 0 and int(unique[-1]) <= 1:
        return np.where(gray > 0, np.uint8(255), np.uint8(0))
    return gray


def _is_binary_mask(gray: np.ndarray) -> bool:
    unique = np.unique(gray)
    return unique.size <= 2 and set(int(v) for v in unique.tolist()) <= {0, 255}


def _binary_mask(image: np.ndarray, threshold: int, invert: bool) -> np.ndarray:
    """Build a 0/255 mask.

    0/1 images are promoted to 0/255 before thresholding so a later
    Fixed Threshold step (values 1 or 128) cannot wipe an already-binary mask.
    threshold <= 0 means Otsu for grayscale, or pass-through for 0/255 masks.
    """
    gray = _as_uint8_gray(image)
    if _is_binary_mask(gray) and threshold <= 0:
        binary = gray.copy()
        if invert:
            binary = cv2.bitwise_not(binary)
        return binary

    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if threshold <= 0:
        if gray.size == 0 or int(np.max(gray)) == int(np.min(gray)):
            binary = np.zeros_like(gray) if not invert else np.full_like(gray, 255)
            return binary
        mode |= cv2.THRESH_OTSU
        _, binary = cv2.threshold(gray, 0, 255, mode)
    else:
        _, binary = cv2.threshold(gray, int(threshold), 255, mode)
    return binary


def _bbox_aspect_ratio(width: int, height: int) -> float:
    """Orientation-independent aspect ratio, always >= 1.

    aspect_ratio = max(w, h) / max(1, min(w, h))
    """
    short = max(1, min(int(width), int(height)))
    long = max(int(width), int(height))
    return float(long) / float(short)


def _shape_filter_decision(
    *,
    pixel_area: float,
    aspect_ratio: float,
    circularity: float,
    solidity: float,
    min_area: float,
    max_area: float,
    min_ar: float,
    max_ar: float,
    min_circularity: float,
    min_solidity: float,
) -> tuple[bool, str]:
    """Return (kept, reason). reason is 'kept' or the first failing bound name."""
    if pixel_area < min_area:
        return False, "min_area"
    if pixel_area > max_area:
        return False, "max_area"
    if aspect_ratio < min_ar:
        return False, "min_aspect_ratio"
    if aspect_ratio > max_ar:
        return False, "max_aspect_ratio"
    if circularity < min_circularity:
        return False, "min_circularity"
    if solidity < min_solidity:
        return False, "min_solidity"
    return True, "kept"


@register_algorithm
class KMeansSegmentation(BaseAlgorithm):
    id = "kmeans_segmentation"
    name = "K-Means Segmentation"
    category = "Segmentation"
    description = "Color clustering segmentation with K-Means."
    phase = 4
    tags = ["segmentation"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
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
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.LABEL_MAP
    types_declared = True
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

    def _label_map(self, image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        bgr = image if image.ndim == 3 else to_bgr(image)
        if bgr.dtype != np.uint8:
            from app.core.image_utils import ensure_uint8

            bgr = ensure_uint8(bgr)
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
        # Preserve watershed labels; boundary (-1) becomes 0 for evaluation.
        labels = markers.astype(np.int32)
        labels[labels < 0] = 0
        return labels, bgr

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        labels, bgr = self._label_map(image, params)
        overlay = bgr.copy()
        colored = np.zeros_like(bgr)
        for label in np.unique(labels):
            if int(label) <= 1:
                continue
            mask = labels == label
            color = np.array(
                [
                    (37 * int(label)) % 255,
                    (17 * int(label)) % 255,
                    (97 * int(label)) % 255,
                ],
                dtype=np.uint8,
            )
            colored[mask] = color
        return cv2.addWeighted(overlay, 0.55, colored, 0.45, 0)

    def apply_artifact(self, artifact: TypedArtifact, params: dict[str, Any]) -> TypedArtifact:
        labels, _ = self._label_map(ndarray_for_legacy_ops(artifact), params)
        return artifact_from_ndarray(
            labels,
            kind=ArtifactKind.LABEL_MAP,
            color_space="label",
            metadata={
                "algorithm_id": self.id,
                "label_ids": [int(v) for v in np.unique(labels) if int(v) > 0],
            },
        )


@register_algorithm
class SmallRegionRemoval(BaseAlgorithm):
    id = "small_region_removal"
    name = "Small Region Removal"
    category = "Segmentation"
    description = "Remove connected components smaller than a minimum area from a binary-like mask."
    phase = 4
    tags = ["segmentation", "cleanup", "connected-components"]
    input_types = (ArtifactKind.MASK_BINARY,)
    output_type = ArtifactKind.MASK_BINARY
    types_declared = True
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
    description = (
        "Keep 8-connected regions whose pixel area and bounding-box shape "
        "fall in configured ranges. Disabled bounds leave the binary mask unchanged."
    )
    phase = 4
    tags = ["segmentation", "shape", "filter"]
    input_types = (ArtifactKind.MASK_BINARY,)
    output_type = ArtifactKind.MASK_BINARY
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="threshold",
            label="Threshold",
            type=ParameterType.INT,
            default=0,
            min=0,
            max=255,
            step=1,
            description="0 = Otsu for grayscale; already-binary 0/255 masks are used as-is.",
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
            min=0,
            max=50000,
            step=1,
            description="Pixel count of an 8-connected component. 0 disables the lower bound.",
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
            min=0.0,
            max=10.0,
            step=0.05,
            description="max(w,h)/max(1,min(w,h)); always >= 1, so values < 1 never reject.",
        ),
        ParameterDefinition(
            name="max_aspect_ratio",
            label="Max Aspect Ratio",
            type=ParameterType.FLOAT,
            default=5.0,
            min=0.05,
            max=100.0,
            step=0.05,
            description="Bounding-box elongation. Use a large value for vessel networks.",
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
        ParameterDefinition(
            name="debug",
            label="Debug Log",
            type=ParameterType.BOOL,
            default=False,
            description="Print per-component keep/remove reasons to the server log.",
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        validated = self.validate_params(params)
        gray = _as_uint8_gray(image)
        binary = _binary_mask(image, int(validated["threshold"]), bool(validated["invert"]))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        out = np.zeros_like(binary)

        min_area = float(validated["min_area"])
        max_area = float(validated["max_area"])
        min_ar = float(validated["min_aspect_ratio"])
        max_ar = float(validated["max_aspect_ratio"])
        min_circularity = float(validated["min_circularity"])
        min_solidity = float(validated["min_solidity"])
        debug = bool(validated["debug"]) or os.environ.get("SHAPE_FILTER_DEBUG", "").strip() in {
            "1",
            "true",
            "TRUE",
            "yes",
        }

        removed = {
            "min_area": 0,
            "max_area": 0,
            "min_aspect_ratio": 0,
            "max_aspect_ratio": 0,
            "min_circularity": 0,
            "min_solidity": 0,
        }
        kept = 0
        component_count = max(0, int(num_labels) - 1)
        component_decisions: list[dict[str, Any]] = []

        for label in range(1, num_labels):
            pixel_area = float(stats[label, cv2.CC_STAT_AREA])
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            aspect_ratio = _bbox_aspect_ratio(width, height)
            circularity, solidity = _component_shape_descriptors(labels, label, pixel_area)
            keep, reason = _shape_filter_decision(
                pixel_area=pixel_area,
                aspect_ratio=aspect_ratio,
                circularity=circularity,
                solidity=solidity,
                min_area=min_area,
                max_area=max_area,
                min_ar=min_ar,
                max_ar=max_ar,
                min_circularity=min_circularity,
                min_solidity=min_solidity,
            )
            component_decisions.append(
                {
                    "label": int(label),
                    "kept": keep,
                    "reason": reason,
                    "area": int(pixel_area),
                    "bbox": {"x": x, "y": y, "width": width, "height": height},
                    "aspect_ratio": round(aspect_ratio, 4),
                    "circularity": round(circularity, 4),
                    "solidity": round(solidity, 4),
                }
            )
            if not keep:
                removed[reason] += 1
                continue

            out[labels == label] = 255
            kept += 1

        debug_info = {
            "input_dtype": str(image.dtype),
            "input_min": int(np.min(gray, initial=0)),
            "input_max": int(np.max(gray, initial=0)),
            "foreground_pixels_before": int(np.count_nonzero(binary)),
            "foreground_pixels_after": int(np.count_nonzero(out)),
            "components_detected": component_count,
            "components_kept": kept,
            "components_removed": int(sum(removed.values())),
            "removed_by_min_area": removed["min_area"],
            "removed_by_max_area": removed["max_area"],
            "removed_by_min_aspect_ratio": removed["min_aspect_ratio"],
            "removed_by_max_aspect_ratio": removed["max_aspect_ratio"],
            "removed_by_min_circularity": removed["min_circularity"],
            "removed_by_min_solidity": removed["min_solidity"],
            "components": component_decisions,
        }
        LAST_SHAPE_FILTER_DEBUG.clear()
        LAST_SHAPE_FILTER_DEBUG.update(debug_info)
        _log_shape_filter_debug(debug_info, enabled=debug)
        return to_bgr(out)


def _component_shape_descriptors(
    labels: np.ndarray,
    label: int,
    pixel_area: float,
) -> tuple[float, float]:
    """Circularity and solidity from the component mask (not filled contours)."""
    mask = np.equal(labels, label).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return 0.0, 1.0 if pixel_area > 0 else 0.0
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 0.0 if perimeter <= 1e-6 else float(4.0 * np.pi * pixel_area / (perimeter**2))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = 0.0 if hull_area <= 1e-6 else float(pixel_area / hull_area)
    return circularity, solidity


def _log_shape_filter_debug(info: dict[str, Any], *, enabled: bool) -> None:
    lines = [
        "[ShapeFilter Debug]",
        f"input dtype: {info['input_dtype']}",
        f"input min: {info['input_min']}",
        f"input max: {info['input_max']}",
        f"foreground pixels before: {info['foreground_pixels_before']}",
        f"foreground pixels after: {info['foreground_pixels_after']}",
        f"components detected: {info['components_detected']}",
        f"components kept: {info['components_kept']}",
        f"components removed: {info['components_removed']}",
        f"removed by min_area: {info['removed_by_min_area']}",
        f"removed by max_area: {info['removed_by_max_area']}",
        f"removed by min_aspect_ratio: {info['removed_by_min_aspect_ratio']}",
        f"removed by max_aspect_ratio: {info['removed_by_max_aspect_ratio']}",
        f"removed by min_circularity: {info['removed_by_min_circularity']}",
        f"removed by min_solidity: {info['removed_by_min_solidity']}",
    ]

    components = info.get("components") or []
    if components:
        max_lines = int(os.environ.get("SHAPE_FILTER_DEBUG_MAX_COMPONENTS", "200"))
        lines.append("component decisions:")
        for entry in components[:max_lines]:
            bbox = entry["bbox"]
            status = "kept" if entry["kept"] else f"removed_by={entry['reason']}"
            lines.append(
                "  "
                f"label={entry['label']} {status} "
                f"area={entry['area']} "
                f"bbox=({bbox['x']},{bbox['y']},{bbox['width']},{bbox['height']}) "
                f"aspect_ratio={entry['aspect_ratio']} "
                f"circularity={entry['circularity']} "
                f"solidity={entry['solidity']}"
            )
        if len(components) > max_lines:
            lines.append(f"  ... truncated {len(components) - max_lines} more component(s)")

    message = "\n".join(lines)
    if enabled:
        logger.info(message)
    else:
        logger.debug(message)
