"""Fixtures: iscrowd vs ignore separation vs hand-built COCOeval."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.evaluation.coco_dataset import (
    SplitDetectionAccumulator,
    bind_cocoeval_ignore_prepare,
)
from app.core.evaluation.supervised import BBox

pycocotools = pytest.importorskip("pycocotools")
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402


def _ann(
    ann_id: int,
    image_id: int,
    category_id: int,
    box: BBox,
    *,
    iscrowd: int = 0,
    ignore: int = 0,
) -> dict[str, Any]:
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [float(box.x), float(box.y), float(box.w), float(box.h)],
        "area": float(box.w * box.h),
        "iscrowd": int(iscrowd),
        "ignore": int(ignore),
    }


def _hand_built(
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    dets: list[dict[str, Any]],
    categories: list[dict[str, Any]],
) -> dict[str, float | None]:
    dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()
    if dets:
        coco_dt = coco_gt.loadRes(dets)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": images,
            "annotations": [],
            "categories": categories,
        }
        coco_dt.createIndex()
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    bind_cocoeval_ignore_prepare(ev, coco_gt)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    def _stat(i: int) -> float | None:
        v = float(ev.stats[i])
        return None if v < 0 else v

    return {"AP": _stat(0), "AP50": _stat(1), "AP75": _stat(2)}


def test_ignore_not_mapped_to_iscrowd_on_annotations() -> None:
    ignored = BBox(10, 10, 20, 20, label="a", confidence=1.0, extras={"ignore": 1})
    crowd = BBox(40, 40, 20, 20, label="a", confidence=1.0, extras={"iscrowd": 1})
    normal = BBox(70, 70, 15, 15, label="a", confidence=1.0)

    acc = SplitDetectionAccumulator(research_exact=True)
    acc.add_image(
        "img",
        100,
        100,
        [ignored, crowd, normal],
        [BBox(70, 70, 15, 15, label="a", confidence=0.9)],
    )
    # Peek at built annotation fields via evaluate path internals
    entry = acc._entries[0]
    assert entry["iscrowd"] == [0, 1, 0]
    assert entry["ignore"] == [1, 0, 0]


def test_coco_ignore_iscrowd_fixtures_match_hand_built() -> None:
    """normal / ignored / crowd GT, pred-only class, empty-GT, duplicate pred."""
    cat = BBox(10, 10, 20, 20, label="cat", confidence=1.0)
    ignored = BBox(
        50, 50, 20, 20, label="cat", confidence=1.0, extras={"ignore": 1, "iscrowd": 0}
    )
    crowd = BBox(
        5, 60, 30, 30, label="cat", confidence=1.0, extras={"iscrowd": 1, "ignore": 0}
    )

    entries: list[tuple[str, int, int, list[BBox], list[BBox]]] = [
        (
            "img_normal_ignore_crowd",
            120,
            120,
            [cat, ignored, crowd],
            [
                BBox(11, 11, 20, 20, label="cat", confidence=0.95),
                BBox(11, 11, 20, 20, label="cat", confidence=0.40),  # duplicate
                BBox(80, 80, 10, 10, label="ghost", confidence=0.7),  # pred-only class
            ],
        ),
        (
            "img_empty_gt",
            120,
            120,
            [],
            [BBox(1, 1, 8, 8, label="cat", confidence=0.6)],
        ),
    ]

    acc = SplitDetectionAccumulator(research_exact=True)
    for image_id, w, h, gt_boxes, pred_boxes in entries:
        acc.add_image(image_id, w, h, gt_boxes, pred_boxes)
    ours = acc.evaluate()
    assert ours["status"] == "ok"

    # Stable maps: image ids sorted → img_empty_gt=1, img_normal_ignore_crowd=2
    # categories sorted → cat=1, ghost=2
    images = [
        {"id": 1, "width": 120, "height": 120, "file_name": "img_empty_gt"},
        {"id": 2, "width": 120, "height": 120, "file_name": "img_normal_ignore_crowd"},
    ]
    categories = [{"id": 1, "name": "cat"}, {"id": 2, "name": "ghost"}]
    annotations = [
        _ann(1, 2, 1, cat, iscrowd=0, ignore=0),
        _ann(2, 2, 1, ignored, iscrowd=0, ignore=1),
        _ann(3, 2, 1, crowd, iscrowd=1, ignore=0),
    ]
    dets = [
        {
            "image_id": 2,
            "category_id": 1,
            "bbox": [11, 11, 20, 20],
            "score": 0.95,
            "area": 400.0,
        },
        {
            "image_id": 2,
            "category_id": 1,
            "bbox": [11, 11, 20, 20],
            "score": 0.40,
            "area": 400.0,
        },
        {
            "image_id": 2,
            "category_id": 2,
            "bbox": [80, 80, 10, 10],
            "score": 0.7,
            "area": 100.0,
        },
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [1, 1, 8, 8],
            "score": 0.6,
            "area": 64.0,
        },
    ]
    # Assert before COCOeval: stock pycocotools mutates ignore in-place from iscrowd.
    assert annotations[1]["ignore"] == 1
    assert annotations[1]["iscrowd"] == 0
    assert annotations[2]["iscrowd"] == 1
    assert annotations[2]["ignore"] == 0
    # Accumulator must export the same separated flags (not ignore→iscrowd).
    built = []
    for e in acc._entries:
        for box, crowd, ign in zip(e["gt_boxes"], e["iscrowd"], e["ignore"], strict=True):
            built.append((int(crowd), int(ign)))
    assert (0, 1) in built  # ignored, not crowd
    assert (1, 0) in built  # crowd, not ignore-synonym-only
    assert (0, 0) in built  # normal

    ref = _hand_built(images, annotations, dets, categories)

    assert ours["AP"] is not None and ref["AP"] is not None
    assert ours["AP50"] is not None and ref["AP50"] is not None
    assert abs(ours["AP"] - ref["AP"]) < 1e-6
    assert abs(ours["AP50"] - ref["AP50"]) < 1e-6
    if ours["AP75"] is not None and ref["AP75"] is not None:
        assert abs(ours["AP75"] - ref["AP75"]) < 1e-6
