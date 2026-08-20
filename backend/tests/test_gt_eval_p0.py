from __future__ import annotations

import numpy as np
import pytest

from app.core.evaluation.supervised import BBox, detection_metrics, mask_metrics


def test_class_mismatch_is_not_true_positive() -> None:
    gt = [BBox(10, 10, 20, 20, label="A", confidence=1.0)]
    pred = [BBox(10, 10, 20, 20, label="B", confidence=0.99)]
    m = detection_metrics(pred, gt, iou_threshold=0.5, class_aware_matching=True)
    assert m["matched"] == 0.0
    assert m["ap50"] == 0.0


def test_same_class_is_true_positive() -> None:
    gt = [BBox(10, 10, 20, 20, label="A", confidence=1.0)]
    pred = [BBox(11, 11, 20, 20, label="A", confidence=0.99)]
    m = detection_metrics(pred, gt, iou_threshold=0.3, class_aware_matching=True)
    assert m["matched"] == 1.0
    assert m["ap50"] > 0.0
    assert "ap75" in m
    assert "coco_map" in m
    assert "per_class_ap" in m
    assert "pr_curve" in m


def test_fov_excludes_outside_pixels() -> None:
    pred = np.zeros((32, 32), dtype=np.uint8)
    gt = np.zeros((32, 32), dtype=np.uint8)
    pred[0:16, :] = 255
    gt[0:16, :] = 255
    # Outside FOV: make pred wrong but ROI only covers correct half
    pred[16:, :] = 255
    roi = np.zeros((32, 32), dtype=np.uint8)
    roi[0:16, :] = 255
    m = mask_metrics(pred, gt, roi_mask=roi)
    assert m["f1"] == 1.0
    assert m["iou"] == 1.0


def test_aspect_mismatch_refuses_silent_resize() -> None:
    pred = np.zeros((40, 20), dtype=np.uint8)
    gt = np.zeros((20, 40), dtype=np.uint8)
    with pytest.raises(ValueError, match="aspect ratio"):
        mask_metrics(pred, gt)
