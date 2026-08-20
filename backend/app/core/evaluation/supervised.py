"""Supervised metrics against ground-truth masks / bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.core.artifacts.spatial import SpatialTransform
from app.core.image_utils import ensure_grayscale


@dataclass
class BBox:
    x: float
    y: float
    w: float
    h: float
    label: str = "object"
    confidence: float = 1.0
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BBox":
        extras = dict(data.get("extras") or {})
        if "iscrowd" in data and "iscrowd" not in extras:
            extras["iscrowd"] = data["iscrowd"]
        if "ignore" in data and "ignore" not in extras:
            extras["ignore"] = data["ignore"]
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            w=float(data["w"]),
            h=float(data["h"]),
            label=str(data.get("class_id", data.get("label", "object"))),
            confidence=float(data.get("score", data.get("confidence", 1.0))),
            extras=extras,
        )

    def to_xyxy(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.x + self.w, self.y + self.h


def _to_binary_mask(
    image: np.ndarray,
    threshold: int = 127,
    *,
    foreground_polarity: str = "bright",
) -> np.ndarray:
    gray = ensure_grayscale(image)
    if gray.dtype != np.uint8:
        vmax = float(np.max(gray)) if gray.size else 0.0
        if np.issubdtype(gray.dtype, np.floating) and vmax <= 1.0 + 1e-9:
            gray = (np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
    binary = (gray > threshold).astype(np.uint8)
    if foreground_polarity == "dark":
        binary = 1 - binary
    return binary


def _aspect_ratio(shape_hw: tuple[int, int]) -> float:
    h, w = shape_hw
    return float(w) / float(max(h, 1))


def align_mask_to_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    spatial_transform: SpatialTransform | None = None,
) -> np.ndarray:
    """Align GT to prediction shape without silent aspect-changing resize."""
    pred_hw = pred.shape[:2]
    gt_hw = gt.shape[:2]
    if gt_hw == pred_hw:
        return gt

    pred_ar = _aspect_ratio(pred_hw)
    gt_ar = _aspect_ratio(gt_hw)
    if abs(pred_ar - gt_ar) > 1e-3:
        raise ValueError(
            f"GT/pred aspect ratio mismatch ({gt_ar:.4f} vs {pred_ar:.4f}); "
            "refusing silent resize. Provide a recorded spatial_transform."
        )

    if spatial_transform is None or spatial_transform.kind == "identity":
        raise ValueError(
            f"GT size {gt_hw} != pred size {pred_hw} and no recorded spatial_transform; "
            "refusing unconditional resize."
        )

    if spatial_transform.kind in {"scale", "resize_same_aspect"}:
        return cv2.resize(gt, (pred_hw[1], pred_hw[0]), interpolation=cv2.INTER_NEAREST)

    raise ValueError(f"Unsupported spatial_transform.kind={spatial_transform.kind}")


def mask_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    threshold: int = 127,
    foreground_polarity: str = "bright",
    ignore_label: int | None = None,
    roi_mask: np.ndarray | None = None,
    spatial_transform: SpatialTransform | None = None,
    empty_gt_policy: str = "exclude",
) -> dict[str, Any]:
    """Precision / Recall / F1 / IoU / Dice for binary masks (FOV-aware)."""
    p = _to_binary_mask(pred, threshold, foreground_polarity=foreground_polarity)
    g_raw = ensure_grayscale(gt)
    g_aligned = align_mask_to_prediction(p, g_raw, spatial_transform=spatial_transform)
    if ignore_label is not None:
        ignore = g_aligned == int(ignore_label)
    else:
        ignore = np.zeros(g_aligned.shape[:2], dtype=bool)
    g = _to_binary_mask(g_aligned, threshold, foreground_polarity=foreground_polarity)

    valid = ~ignore
    if roi_mask is not None:
        roi = align_mask_to_prediction(p, ensure_grayscale(roi_mask), spatial_transform=spatial_transform)
        valid &= roi > 0

    p = p[valid]
    g = g[valid]
    if p.size == 0:
        tp = fp = fn = tn = 0.0
    else:
        tp = float(np.logical_and(p == 1, g == 1).sum())
        fp = float(np.logical_and(p == 1, g == 0).sum())
        fn = float(np.logical_and(p == 0, g == 1).sum())
        tn = float(np.logical_and(p == 0, g == 0).sum())

    counts = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

    # No foreground in GT on valid pixels — apply empty-GT policy.
    gt_fg_empty = g.size == 0 or int(np.sum(g)) == 0
    if gt_fg_empty:
        policy = str(empty_gt_policy or "exclude").lower()
        if policy == "error":
            raise ValueError("empty_gt_foreground")
        if policy == "exclude":
            return {
                **counts,
                "precision": None,
                "recall": None,
                "f1": None,
                "iou": None,
                "dice": None,
                "status": "unavailable",
                "reason": "empty_gt_foreground",
                "skipped": True,
                "skip_reason": "empty_gt_foreground",
            }
        if policy == "zero":
            return {
                **counts,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "iou": 0.0,
                "dice": 0.0,
                "status": "ok",
                "skipped": False,
            }
        # perfect: both-empty FG → 1.0; empty GT with FP → computed zeros below
        if fp == 0.0:
            return {
                **counts,
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "iou": 1.0,
                "dice": 1.0,
                "status": "ok",
                "skipped": False,
            }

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
        "status": "ok",
        "skipped": False,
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


def _monotonize_precision(precisions: list[float]) -> list[float]:
    """Make precision non-increasing from the right (COCO-style envelope)."""
    if not precisions:
        return []
    out = list(precisions)
    for i in range(len(out) - 2, -1, -1):
        out[i] = max(out[i], out[i + 1])
    return out


def _average_precision(tps: list[int], n_gt: int) -> tuple[float, list[float], list[float]]:
    # Empty GT is handled by detection_metrics empty_gt_policy before calling.
    # Do not invent AP=1.0 here.
    if n_gt <= 0:
        return 0.0, [], []
    cum_tp = 0.0
    precisions: list[float] = []
    recalls: list[float] = []
    for i, is_tp in enumerate(tps, start=1):
        cum_tp += is_tp
        precisions.append(cum_tp / i)
        recalls.append(cum_tp / n_gt)
    # Monotone PR envelope before integrating AP
    precisions = _monotonize_precision(precisions)
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls, strict=True):
        ap += p * max(0.0, r - prev_r)
        prev_r = r
    return float(ap), precisions, recalls


def _match_at_iou(
    pred_boxes: list[BBox],
    gt_boxes: list[BBox],
    *,
    iou_threshold: float,
    class_aware: bool,
) -> tuple[list[int], list[float], float, float, float]:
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
            if class_aware and str(pred.label) != str(gt.label):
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
    return tps, ious, precision, recall, f1


def detection_metrics(
    pred_boxes: list[BBox],
    gt_boxes: list[BBox],
    *,
    iou_threshold: float = 0.5,
    class_aware_matching: bool = True,
    iou_thresholds: tuple[float, ...] | None = None,
    coco_iou_thresholds: tuple[float, ...] | None = None,
    empty_gt_policy: str = "exclude",
) -> dict[str, Any]:
    """Class-aware detection metrics including AP@0.5 / AP@0.75 / COCO AP / PR."""
    thresholds = iou_thresholds or (0.5, 0.75)
    coco_ths = coco_iou_thresholds or tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
    n_pred = len(pred_boxes)
    fp_count = float(n_pred)
    # background_false_positive_rate = FP count / max(1, pred count)
    bg_fp_rate = float(fp_count / max(1, n_pred)) if n_pred else 0.0

    if len(gt_boxes) == 0:
        policy = str(empty_gt_policy or "exclude").lower()
        if policy == "error":
            raise ValueError("empty_ground_truth")
        if policy == "exclude":
            return {
                "precision": None,
                "recall": None,
                "f1": None,
                "map": None,
                "ap50": None,
                "ap75": None,
                "coco_map": None,
                "mean_iou": None,
                "matched": 0.0,
                "false_positives": fp_count,
                "background_false_positive_rate": bg_fp_rate,
                "per_class_ap": {},
                "pr_curve": {"precision": [], "recall": []},
                "iou_thresholds": list(thresholds),
                "status": "unavailable",
                "reason": "empty_ground_truth",
                "skipped": True,
                "skip_reason": "empty_ground_truth",
            }
        if policy == "zero":
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "map": 0.0,
                "ap50": 0.0,
                "ap75": 0.0,
                "coco_map": 0.0,
                "mean_iou": 0.0,
                "matched": 0.0,
                "false_positives": fp_count,
                "background_false_positive_rate": bg_fp_rate,
                "per_class_ap": {},
                "pr_curve": {"precision": [], "recall": []},
                "iou_thresholds": list(thresholds),
                "status": "ok",
                "skipped": False,
            }
        # perfect: both empty → AP=1; preds with empty GT → AP=0
        if n_pred == 0:
            return {
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "map": 1.0,
                "ap50": 1.0,
                "ap75": 1.0,
                "coco_map": 1.0,
                "mean_iou": 1.0,
                "matched": 0.0,
                "false_positives": 0.0,
                "background_false_positive_rate": 0.0,
                "per_class_ap": {},
                "pr_curve": {"precision": [], "recall": []},
                "iou_thresholds": list(thresholds),
                "status": "ok",
                "skipped": False,
            }
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "map": 0.0,
            "ap50": 0.0,
            "ap75": 0.0,
            "coco_map": 0.0,
            "mean_iou": 0.0,
            "matched": 0.0,
            "false_positives": fp_count,
            "background_false_positive_rate": bg_fp_rate,
            "per_class_ap": {},
            "pr_curve": {"precision": [], "recall": []},
            "iou_thresholds": list(thresholds),
            "status": "ok",
            "skipped": False,
        }

    tps, ious, precision, recall, f1 = _match_at_iou(
        pred_boxes,
        gt_boxes,
        iou_threshold=iou_threshold,
        class_aware=class_aware_matching,
    )
    ap50, pr_p, pr_r = _average_precision(tps, len(gt_boxes)) if iou_threshold == 0.5 else (0.0, [], [])
    if iou_threshold != 0.5:
        tps50, _, _, _, _ = _match_at_iou(
            pred_boxes, gt_boxes, iou_threshold=0.5, class_aware=class_aware_matching
        )
        ap50, pr_p, pr_r = _average_precision(tps50, len(gt_boxes))

    tps75, _, _, _, _ = _match_at_iou(
        pred_boxes, gt_boxes, iou_threshold=0.75, class_aware=class_aware_matching
    )
    ap75, _, _ = _average_precision(tps75, len(gt_boxes))

    coco_aps: list[float] = []
    for thr in coco_ths:
        tps_t, _, _, _, _ = _match_at_iou(
            pred_boxes, gt_boxes, iou_threshold=thr, class_aware=class_aware_matching
        )
        ap_t, _, _ = _average_precision(tps_t, len(gt_boxes))
        coco_aps.append(ap_t)
    coco_map = float(np.mean(coco_aps)) if coco_aps else 0.0

    classes = sorted({b.label for b in gt_boxes} | {b.label for b in pred_boxes})
    per_class: dict[str, float] = {}
    for cls in classes:
        pred_c = [b for b in pred_boxes if b.label == cls]
        gt_c = [b for b in gt_boxes if b.label == cls]
        tps_c, _, _, _, _ = _match_at_iou(
            pred_c, gt_c, iou_threshold=0.5, class_aware=True
        )
        ap_c, _, _ = _average_precision(tps_c, len(gt_c))
        per_class[str(cls)] = float(ap_c)

    # Primary AP at requested threshold for legacy "map"
    tps_main, ious_main, precision, recall, f1 = _match_at_iou(
        pred_boxes,
        gt_boxes,
        iou_threshold=iou_threshold,
        class_aware=class_aware_matching,
    )
    ap_main, _, _ = _average_precision(tps_main, len(gt_boxes))
    matched = float(sum(tps_main))
    false_positives = float(len(tps_main) - matched)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "map": float(ap_main),
        "ap50": float(ap50),
        "ap75": float(ap75),
        "coco_map": float(coco_map),
        "mean_iou": float(np.mean(ious_main)) if ious_main else 0.0,
        "matched": matched,
        "false_positives": false_positives,
        "background_false_positive_rate": float(false_positives / max(1, n_pred)) if n_pred else 0.0,
        "per_class_ap": per_class,
        "pr_curve": {"precision": pr_p, "recall": pr_r},
        "iou_thresholds": list(thresholds),
        "status": "ok",
        "skipped": False,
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
