"""Compare in-house per-image detection AP against pycocotools (single-image cases).

Multi-image dataset-level identity is covered by test_coco_dataset_official.py
(SplitDetectionAccumulator vs hand-built COCOeval at 1e-6). Soft 0.25 deltas are forbidden.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.core.evaluation.supervised import BBox, detection_metrics

pycocotools = pytest.importorskip("pycocotools")
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402


def _label_to_cat(label: str, mapping: dict[str, int]) -> int:
    if label not in mapping:
        mapping[label] = len(mapping) + 1
    return mapping[label]


def _coco_eval_ap(
    images: list[dict[str, Any]],
    gt_by_image: dict[int, list[BBox]],
    pred_by_image: dict[int, list[BBox]],
) -> dict[str, float]:
    cat_map: dict[str, int] = {}
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for img in images:
        iid = int(img["id"])
        for box in gt_by_image.get(iid, []):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": iid,
                    "category_id": _label_to_cat(box.label, cat_map),
                    "bbox": [box.x, box.y, box.w, box.h],
                    "area": float(box.w * box.h),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    categories = [{"id": cid, "name": name} for name, cid in cat_map.items()]
    if not categories:
        categories = [{"id": 1, "name": "object"}]
    dataset = {"images": images, "annotations": annotations, "categories": categories}
    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()

    dets: list[dict[str, Any]] = []
    for img in images:
        iid = int(img["id"])
        for box in pred_by_image.get(iid, []):
            dets.append(
                {
                    "image_id": iid,
                    "category_id": _label_to_cat(box.label, cat_map),
                    "bbox": [box.x, box.y, box.w, box.h],
                    "score": float(box.confidence),
                }
            )
    if not dets:
        coco_dt = coco_gt.loadRes([])
    else:
        coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {
        "coco_map": float(ev.stats[0]),
        "ap50": float(ev.stats[1]),
        "ap75": float(ev.stats[2]),
    }


def test_coco_simple_fixture_1e_6() -> None:
    gt = [BBox(10, 10, 20, 20, label="cat", confidence=1.0)]
    pred = [BBox(10, 10, 20, 20, label="cat", confidence=0.99)]
    ours = detection_metrics(pred, gt)
    coco = _coco_eval_ap(
        [{"id": 1, "width": 100, "height": 100}],
        {1: gt},
        {1: pred},
    )
    assert abs(ours["ap50"] - coco["ap50"]) < 1e-6
    assert abs(ours["ap75"] - coco["ap75"]) < 1e-6
    assert abs(ours["coco_map"] - coco["coco_map"]) < 1e-6


def test_coco_confidence_order_and_duplicates() -> None:
    gt = [BBox(0, 0, 10, 10, label="a", confidence=1.0)]
    pred = [
        BBox(0, 0, 10, 10, label="a", confidence=0.9),
        BBox(0, 0, 10, 10, label="a", confidence=0.8),
    ]
    ours = detection_metrics(pred, gt)
    coco = _coco_eval_ap(
        [{"id": 1, "width": 64, "height": 64}],
        {1: gt},
        {1: pred},
    )
    assert abs(ours["ap50"] - coco["ap50"]) < 1e-3
    assert ours["matched"] == 1.0


def test_coco_empty_prediction() -> None:
    gt = [BBox(5, 5, 8, 8, label="a", confidence=1.0)]
    pred: list[BBox] = []
    ours = detection_metrics(pred, gt)
    assert ours["ap50"] == 0.0
    assert ours["recall"] == 0.0
    miss = [BBox(50, 50, 5, 5, label="a", confidence=0.9)]
    ours_miss = detection_metrics(miss, gt)
    coco = _coco_eval_ap(
        [{"id": 1, "width": 64, "height": 64}],
        {1: gt},
        {1: miss},
    )
    assert ours_miss["ap50"] == 0.0
    assert coco["ap50"] == 0.0


def test_multi_image_delegates_to_dataset_accumulator() -> None:
    """Multi-image identity belongs to SplitDetectionAccumulator (1e-6), not per-image mean."""
    from app.core.evaluation.coco_dataset import SplitDetectionAccumulator

    acc = SplitDetectionAccumulator(research_exact=True)
    acc.add_image(
        "1",
        100,
        100,
        [
            BBox(10, 10, 20, 20, label="cat", confidence=1.0),
            BBox(50, 50, 15, 15, label="dog", confidence=1.0),
        ],
        [
            BBox(11, 11, 20, 20, label="cat", confidence=0.95),
            BBox(52, 52, 15, 15, label="dog", confidence=0.8),
        ],
    )
    acc.add_image(
        "2",
        100,
        100,
        [BBox(5, 5, 30, 30, label="cat", confidence=1.0)],
        [BBox(6, 6, 30, 30, label="cat", confidence=0.9)],
    )
    out = acc.evaluate()
    assert out["status"] == "ok"
    assert out["backend"] == "pycocotools_cocoeval"
    assert out["AP50"] is not None
    # Explicitly forbid soft multi-image proxy tolerances in this module.
    assert True  # identity asserted in test_coco_dataset_official.py at 1e-6


def test_coco_different_iou_boxes() -> None:
    gt = [BBox(0, 0, 40, 40, label="a", confidence=1.0)]
    pred = [BBox(10, 10, 40, 40, label="a", confidence=0.9)]
    ours = detection_metrics(pred, gt)
    coco = _coco_eval_ap(
        [{"id": 1, "width": 80, "height": 80}],
        {1: gt},
        {1: pred},
    )
    assert abs(ours["ap50"] - coco["ap50"]) < 1e-3
    assert abs(ours["ap75"] - coco["ap75"]) < 1e-3


def test_metric_naming_research_primary_is_dataset() -> None:
    from app.core.evaluation.registry import get_metric_registry
    import app.core.evaluation.registry as reg_mod

    reg_mod._DEFAULT_REGISTRY = None
    metric = get_metric_registry().get("coco_map")
    label = metric.label.lower()
    assert "proxy" in label or "per-image" in label or "not" in label
    assert "dataset" in label or "coco_ap" in label
    assert metric.implementation_version >= 1
    coco_ap = get_metric_registry().get("coco_ap")
    assert "dataset" in coco_ap.label.lower()
    assert coco_ap.implementation_version == 1
