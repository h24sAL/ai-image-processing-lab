"""Empty ground-truth policy and aggregation coverage tests."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.evaluation.supervised import BBox, detection_metrics, mask_metrics
from app.services.stats_service import StatsService


def test_detection_empty_gt_exclude_unavailable_not_ap1() -> None:
    pred = [BBox(0, 0, 5, 5, label="A", confidence=0.9)]
    m = detection_metrics(pred, [], empty_gt_policy="exclude")
    assert m["status"] == "unavailable"
    assert m["skip_reason"] == "empty_ground_truth"
    assert m["ap50"] is None
    assert m["ap75"] is None
    assert m["coco_map"] is None
    assert m["map"] is None
    assert m["false_positives"] == 1.0
    assert m["background_false_positive_rate"] == 1.0
    assert m["matched"] == 0.0
    assert m["skipped"] is True

    both_empty = detection_metrics([], [], empty_gt_policy="exclude")
    assert both_empty["status"] == "unavailable"
    assert both_empty["ap50"] is None
    assert both_empty["false_positives"] == 0.0
    assert both_empty["background_false_positive_rate"] == 0.0


def test_detection_empty_gt_perfect_ap1_when_no_preds() -> None:
    m = detection_metrics([], [], empty_gt_policy="perfect")
    assert m["status"] == "ok"
    assert m["ap50"] == 1.0
    assert m["skipped"] is False

    only_pred = detection_metrics(
        [BBox(0, 0, 5, 5, label="A", confidence=0.9)],
        [],
        empty_gt_policy="perfect",
    )
    assert only_pred["status"] == "ok"
    assert only_pred["ap50"] == 0.0
    assert only_pred["false_positives"] == 1.0


def test_detection_empty_gt_zero() -> None:
    m = detection_metrics([], [], empty_gt_policy="zero")
    assert m["status"] == "ok"
    assert m["ap50"] == 0.0
    assert m["ap75"] == 0.0
    assert m["coco_map"] == 0.0
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0


def test_detection_empty_gt_error_raises() -> None:
    with pytest.raises(ValueError, match="empty_ground_truth"):
        detection_metrics([], [], empty_gt_policy="error")


def test_mask_empty_fg_exclude_dice_unavailable() -> None:
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, 0] = 255  # FP only
    gt = np.zeros((4, 4), dtype=np.uint8)
    m = mask_metrics(pred, gt, empty_gt_policy="exclude")
    assert m["status"] == "unavailable"
    assert m["skip_reason"] == "empty_gt_foreground"
    assert m["dice"] is None
    assert m["iou"] is None
    assert m["f1"] is None
    assert m["fp"] == 1.0
    assert m["tp"] == 0.0
    assert m["skipped"] is True


def test_aggregate_excludes_unavailable_from_mean() -> None:
    run = {
        "raw_records": [
            {
                "split": "test",
                "image_id": "a",
                "evaluation": {
                    "metrics": {"ap50": 0.8},
                    "metric_details": {
                        "ap50": {"status": "ok", "value": 0.8, "note": ""},
                    },
                },
            },
            {
                "split": "test",
                "image_id": "b",
                "evaluation": {
                    "metrics": {},
                    "metric_details": {
                        "ap50": {
                            "status": "unavailable",
                            "value": None,
                            "note": "empty_ground_truth",
                            "skip_reason": "empty_ground_truth",
                        },
                    },
                },
            },
            {
                "split": "test",
                "image_id": "c",
                "evaluation": {
                    "metrics": {"ap50": 0.4},
                    "metric_details": {
                        "ap50": {"status": "ok", "value": 0.4, "note": ""},
                    },
                },
            },
        ]
    }
    aggregates = StatsService().aggregate_run(run)
    by_split = {row["split"]: row for row in aggregates}
    test_row = by_split["test"]
    ap = test_row["metrics"]["ap50"]
    assert ap["mean"] == pytest.approx(0.6)
    assert ap["valid_count"] == 2
    assert ap["total_count"] == 3
    assert ap["unavailable_count"] == 1
    assert ap["empty_gt_count"] == 1
    assert ap["skipped_count"] == 1
    assert "coverage" in test_row
    assert test_row["coverage"]["metrics"]["ap50"]["valid_count"] == 2

    overall = by_split["overall"]
    assert overall["metrics"]["ap50"]["mean"] == pytest.approx(0.6)
    assert overall["coverage"]["metrics"]["ap50"]["empty_gt_count"] == 1
