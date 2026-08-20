"""Metric correctness fixtures for mask / detection AP."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.evaluation.supervised import BBox, detection_metrics, mask_metrics


def test_mask_confusion_and_scores() -> None:
    pred = np.zeros((4, 4), dtype=np.uint8)
    gt = np.zeros((4, 4), dtype=np.uint8)
    # TP at (0,0)(0,1); FP at (1,0); FN at (0,2); rest TN
    pred[0, 0] = 255
    pred[0, 1] = 255
    pred[1, 0] = 255
    gt[0, 0] = 255
    gt[0, 1] = 255
    gt[0, 2] = 255
    m = mask_metrics(pred, gt)
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["tn"] == 12
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["dice"] == pytest.approx(2 / 3)
    assert m["iou"] == pytest.approx(0.5)


def test_mask_foreground_polarity_dark() -> None:
    pred = np.full((2, 2), 255, dtype=np.uint8)
    pred[0, 0] = 0  # dark = foreground under dark polarity
    gt = np.full((2, 2), 255, dtype=np.uint8)
    gt[0, 0] = 0
    m = mask_metrics(pred, gt, foreground_polarity="dark", threshold=127)
    assert m["tp"] == 1
    assert m["f1"] == 1.0


def test_mask_ignore_label() -> None:
    pred = np.zeros((3, 3), dtype=np.uint8)
    gt = np.zeros((3, 3), dtype=np.uint8)
    pred[0, 0] = 255
    gt[0, 0] = 255
    gt[1, 1] = 128  # ignore
    pred[1, 1] = 255  # would be FP if not ignored
    m = mask_metrics(pred, gt, ignore_label=128)
    assert m["tp"] == 1
    assert m["fp"] == 0


def test_mask_fov() -> None:
    pred = np.zeros((4, 4), dtype=np.uint8)
    gt = np.zeros((4, 4), dtype=np.uint8)
    pred[:, :] = 255
    gt[0:2, 0:2] = 255
    roi = np.zeros((4, 4), dtype=np.uint8)
    roi[0:2, 0:2] = 255
    m = mask_metrics(pred, gt, roi_mask=roi)
    assert m["f1"] == 1.0
    assert m["iou"] == 1.0


def test_detection_class_mismatch_and_confidence_order() -> None:
    gt = [BBox(0, 0, 10, 10, label="A", confidence=1.0)]
    pred = [
        BBox(0, 0, 10, 10, label="B", confidence=0.99),
        BBox(1, 1, 10, 10, label="A", confidence=0.5),
    ]
    m = detection_metrics(pred, gt, iou_threshold=0.5, class_aware_matching=True)
    assert m["matched"] == 1.0
    assert m["ap50"] > 0.0


def test_detection_empty_cases() -> None:
    # Default policy is exclude; use perfect for legacy AP=1 both-empty behavior.
    empty = detection_metrics([], [], empty_gt_policy="perfect")
    assert empty["ap50"] == 1.0
    only_pred = detection_metrics(
        [BBox(0, 0, 5, 5, label="A", confidence=0.9)],
        [],
        empty_gt_policy="perfect",
    )
    assert only_pred["ap50"] == 0.0
    only_gt = detection_metrics([], [BBox(0, 0, 5, 5, label="A", confidence=1.0)])
    assert only_gt["ap50"] == 0.0
    assert only_gt["recall"] == 0.0


def test_detection_duplicate_prediction_one_gt() -> None:
    gt = [BBox(0, 0, 10, 10, label="A", confidence=1.0)]
    pred = [
        BBox(0, 0, 10, 10, label="A", confidence=0.9),
        BBox(0, 0, 10, 10, label="A", confidence=0.8),
    ]
    m = detection_metrics(pred, gt, iou_threshold=0.5)
    assert m["matched"] == 1.0
    assert m["precision"] == pytest.approx(0.5)


def test_detection_ap_thresholds_and_pr_monotone() -> None:
    gt = [
        BBox(0, 0, 10, 10, label="A", confidence=1.0),
        BBox(20, 20, 10, 10, label="A", confidence=1.0),
    ]
    pred = [
        BBox(0, 0, 10, 10, label="A", confidence=0.9),
        BBox(21, 21, 10, 10, label="A", confidence=0.8),
        BBox(40, 40, 10, 10, label="A", confidence=0.7),
    ]
    m = detection_metrics(pred, gt, iou_threshold=0.5)
    assert 0.0 <= m["ap50"] <= 1.0
    assert 0.0 <= m["ap75"] <= 1.0
    assert 0.0 <= m["coco_map"] <= 1.0
    assert "A" in m["per_class_ap"]
    pr = m["pr_curve"]["precision"]
    # Monotone non-increasing after envelope
    assert all(pr[i] >= pr[i + 1] - 1e-12 for i in range(len(pr) - 1))


def test_optional_pycocotools_agreement() -> None:
    pycocotools = pytest.importorskip("pycocotools")
    from pycocotools import mask as mask_utils  # noqa: F401
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Tiny synthetic COCO fixture
    gt_boxes = [BBox(10, 10, 20, 20, label="1", confidence=1.0)]
    pred_boxes = [BBox(12, 12, 20, 20, label="1", confidence=0.95)]
    ours = detection_metrics(pred_boxes, gt_boxes)
    # Build minimal COCO structures
    coco_gt = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "1"}],
    }
    coco = COCO()
    coco.dataset = coco_gt
    coco.createIndex()
    dets = [
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [12, 12, 20, 20],
            "score": 0.95,
        }
    ]
    coco_dt = coco.loadRes(dets)
    ev = COCOeval(coco, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    coco_ap50 = float(ev.stats[1])  # AP50
    assert abs(ours["ap50"] - coco_ap50) < 0.15
