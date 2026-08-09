"""Supervised metrics against ground-truth masks / bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.core.image_utils import ensure_grayscale


@dataclass
class BBox:
    x: float
    y: float
    w: float
    h: float
    label: str = "object"
    confidence: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BBox":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            w=float(data["w"]),
            h=float(data["h"]),
            label=str(data.get("label", "object")),
            confidence=float(data.get("confidence", 1.0)),
        )

    def to_xyxy(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.x + self.w, self.y + self.h


def _to_binary_mask(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    gray = ensure_grayscale(image)
    return (gray > threshold).astype(np.uint8)


def resize_mask_to(mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    if mask.shape[:2] == shape_hw:
        return mask
    return cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)


def mask_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Precision / Recall / F1 / IoU / Dice for binary masks."""
    p = _to_binary_mask(pred)
    g = _to_binary_mask(gt)
    g = resize_mask_to(g, p.shape[:2])

    tp = float(np.logical_and(p == 1, g == 1).sum())
    fp = float(np.logical_and(p == 1, g == 0).sum())
    fn = float(np.logical_and(p == 0, g == 1).sum())
    tn = float(np.logical_and(p == 0, g == 0).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0 if tp + fn == 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0 if tp + fp == 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(dice),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a.to_xyxy()
    bx1, by1, bx2, by2 = b.to_xyxy()
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def detection_metrics(
    pred_boxes: list[BBox],
    gt_boxes: list[BBox],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Greedy IoU matching → Precision / Recall / F1 / mAP@threshold (single-class)."""
    if not gt_boxes and not pred_boxes:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "map": 1.0,
            "mean_iou": 1.0,
            "matched": 0.0,
        }
    if not gt_boxes:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "map": 0.0,
            "mean_iou": 0.0,
            "matched": 0.0,
        }
    if not pred_boxes:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "map": 0.0,
            "mean_iou": 0.0,
            "matched": 0.0,
        }

    preds = sorted(pred_boxes, key=lambda b: b.confidence, reverse=True)
    matched_gt: set[int] = set()
    tps: list[int] = []
    ious: list[float] = []

    for pred in preds:
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = bbox_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_j)
            tps.append(1)
            ious.append(best_iou)
        else:
            tps.append(0)

    tp = float(sum(tps))
    fp = float(len(tps) - tp)
    fn = float(len(gt_boxes) - tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # AP via precision-recall envelope
    cum_tp = 0.0
    precisions: list[float] = []
    recalls: list[float] = []
    for i, is_tp in enumerate(tps, start=1):
        cum_tp += is_tp
        precisions.append(cum_tp / i)
        recalls.append(cum_tp / len(gt_boxes))
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls, strict=True):
        ap += p * max(0.0, r - prev_r)
        prev_r = r

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "map": float(ap),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "matched": tp,
    }


def extract_boxes_from_mask(mask: np.ndarray, *, min_area: int = 20) -> list[BBox]:
    binary = _to_binary_mask(mask)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BBox] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append(BBox(x=float(x), y=float(y), w=float(w), h=float(h), confidence=1.0))
    return boxes
