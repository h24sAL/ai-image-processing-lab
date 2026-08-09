"""Structured segmentation metrics helper."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.image_utils import ensure_grayscale


def region_stats(image: np.ndarray) -> dict[str, Any]:
    gray = ensure_grayscale(image)
    # Quantize to estimate region count
    q = (gray // 32).astype(np.uint8)
    unique = int(len(np.unique(q)))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges) / edges.size)
    return {
        "approx_region_count": unique,
        "edge_density": edge_density,
        "mean_intensity": float(np.mean(gray)),
    }


def dice_coefficient(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = ensure_grayscale(pred_mask) > 127
    gt = ensure_grayscale(gt_mask) > 127
    if pred.shape != gt.shape:
        gt = cv2.resize(gt.astype(np.uint8), (pred.shape[1], pred.shape[0])) > 0
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = ensure_grayscale(pred_mask) > 127
    gt = ensure_grayscale(gt_mask) > 127
    if pred.shape != gt.shape:
        gt = cv2.resize(gt.astype(np.uint8), (pred.shape[1], pred.shape[0])) > 0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(inter / union)
