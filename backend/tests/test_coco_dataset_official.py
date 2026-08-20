"""Official dataset-level SplitDetectionAccumulator vs hand-built COCOeval.

Research acceptance: pycocotools is required. Missing import fails the suite
(do not soft-skip with importorskip). Casual CI may set AI_LAB_RESEARCH_ACCEPTANCE=0
to skip — default is fail.
"""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from app.core.evaluation.coco_dataset import SplitDetectionAccumulator
from app.core.evaluation.errors import ResearchDependencyError
from app.core.evaluation.supervised import BBox


def _require_pycocotools() -> None:
    try:
        import pycocotools  # noqa: F401
    except ImportError:
        # Default "1": research acceptance fails without pycocotools.
        if os.environ.get("AI_LAB_RESEARCH_ACCEPTANCE", "1") == "1":
            pytest.fail(
                "pycocotools required for research acceptance "
                "(test_coco_dataset_official). Install with: "
                r"backend\.venv\Scripts\python.exe -m pip install -r requirements.txt "
                "(or pip install pycocotools>=2.0.7). "
                "Set AI_LAB_RESEARCH_ACCEPTANCE=0 only for casual/non-acceptance CI."
            )
        pytest.skip("pycocotools not installed (AI_LAB_RESEARCH_ACCEPTANCE=0)")


_require_pycocotools()
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402


def _hand_built_cocoeval(
    images: list[dict[str, Any]],
    gt_by_image: dict[int, list[BBox]],
    pred_by_image: dict[int, list[BBox]],
    *,
    cat_names_sorted: list[str] | None = None,
) -> dict[str, Any]:
    """Reference COCOeval with the same stable category ordering as the accumulator."""
    if cat_names_sorted is None:
        names: set[str] = set()
        for boxes in list(gt_by_image.values()) + list(pred_by_image.values()):
            for b in boxes:
                names.add(str(b.label))
        cat_names_sorted = sorted(names)
    cat_map = {name: i + 1 for i, name in enumerate(cat_names_sorted)}
    if not cat_map:
        cat_map = {"object": 1}
        cat_names_sorted = ["object"]

    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for img in images:
        iid = int(img["id"])
        for box in gt_by_image.get(iid, []):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": iid,
                    "category_id": cat_map[str(box.label)],
                    "bbox": [box.x, box.y, box.w, box.h],
                    "area": float(box.w * box.h),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    categories = [{"id": cat_map[n], "name": n} for n in cat_names_sorted]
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
                    "category_id": cat_map[str(box.label)],
                    "bbox": [box.x, box.y, box.w, box.h],
                    "score": float(box.confidence),
                }
            )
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
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    def _stat(i: int) -> float | None:
        v = float(ev.stats[i])
        return None if v < 0 else v

    return {
        "AP": _stat(0),
        "AP50": _stat(1),
        "AP75": _stat(2),
    }


def _fixture_multi() -> tuple[
    list[tuple[str, int, int, list[BBox], list[BBox]]],
    list[dict[str, Any]],
    dict[int, list[BBox]],
    dict[int, list[BBox]],
]:
    """Multi-image, multi-class, confidence order, duplicate preds."""
    entries = [
        (
            "img_a",
            100,
            100,
            [
                BBox(10, 10, 20, 20, label="cat", confidence=1.0),
                BBox(50, 50, 15, 15, label="dog", confidence=1.0),
            ],
            [
                BBox(11, 11, 20, 20, label="cat", confidence=0.95),
                BBox(52, 52, 15, 15, label="dog", confidence=0.8),
                BBox(80, 80, 10, 10, label="cat", confidence=0.4),
                # duplicate high-overlap pred (lower score)
                BBox(10, 10, 20, 20, label="cat", confidence=0.3),
            ],
        ),
        (
            "img_b",
            100,
            100,
            [BBox(5, 5, 30, 30, label="cat", confidence=1.0)],
            [
                BBox(6, 6, 30, 30, label="cat", confidence=0.9),
                BBox(6, 6, 30, 30, label="cat", confidence=0.85),  # duplicate
            ],
        ),
    ]
    # Stable int ids match accumulator sorted image_id order: img_a=1, img_b=2
    images = [
        {"id": 1, "width": 100, "height": 100},
        {"id": 2, "width": 100, "height": 100},
    ]
    gt = {1: entries[0][3], 2: entries[1][3]}
    pred = {1: entries[0][4], 2: entries[1][4]}
    return entries, images, gt, pred


def test_accumulator_matches_hand_built_cocoeval_1e_6() -> None:
    entries, images, gt, pred = _fixture_multi()
    acc = SplitDetectionAccumulator(research_exact=True)
    for image_id, w, h, gt_boxes, pred_boxes in entries:
        acc.add_image(image_id, w, h, gt_boxes, pred_boxes)

    ours = acc.evaluate()
    assert ours["status"] == "ok"
    assert ours["backend"] == "pycocotools_cocoeval"
    assert ours["metric_implementation_version"] == 1
    assert ours["pycocotools_version"] is not None

    ref = _hand_built_cocoeval(images, gt, pred, cat_names_sorted=["cat", "dog"])
    assert ours["AP50"] is not None and ref["AP50"] is not None
    assert ours["AP75"] is not None and ref["AP75"] is not None
    assert ours["AP"] is not None and ref["AP"] is not None
    assert abs(ours["AP50"] - ref["AP50"]) < 1e-6
    assert abs(ours["AP75"] - ref["AP75"]) < 1e-6
    assert abs(ours["AP"] - ref["AP"]) < 1e-6
    # FORBIDDEN soft tolerance (do not reintroduce):
    # assert abs(ours["AP50"] - ref["AP50"]) <= 0.25


def test_empty_split_gt_unavailable_not_zero_or_one() -> None:
    acc = SplitDetectionAccumulator(research_exact=True)
    acc.add_image(
        "only_fp",
        64,
        64,
        [],
        [BBox(1, 1, 5, 5, label="ghost", confidence=0.9)],
    )
    acc.add_image("empty", 64, 64, [], [])
    out = acc.evaluate()
    assert out["status"] == "unavailable"
    assert out["reason"] == "no_gt_annotations"
    assert out["AP"] is None
    assert out["AP50"] is None
    assert out["AP75"] is None
    assert out.get("AP") not in (0.0, 1.0)


def test_empty_gt_image_with_fp_affects_dataset_ap() -> None:
    """Empty-GT image with predictions still contributes FPs at dataset level."""
    acc_clean = SplitDetectionAccumulator(research_exact=True)
    acc_clean.add_image(
        "good",
        100,
        100,
        [BBox(10, 10, 20, 20, label="a", confidence=1.0)],
        [BBox(10, 10, 20, 20, label="a", confidence=0.99)],
    )
    clean = acc_clean.evaluate()

    acc_fp = SplitDetectionAccumulator(research_exact=True)
    acc_fp.add_image(
        "good",
        100,
        100,
        [BBox(10, 10, 20, 20, label="a", confidence=1.0)],
        [BBox(10, 10, 20, 20, label="a", confidence=0.99)],
    )
    acc_fp.add_image(
        "empty_with_fp",
        100,
        100,
        [],
        [BBox(50, 50, 10, 10, label="a", confidence=0.95)],
    )
    with_fp = acc_fp.evaluate()

    assert clean["status"] == "ok" and with_fp["status"] == "ok"
    assert clean["AP50"] is not None and with_fp["AP50"] is not None
    # Extra FP on empty-GT image must not improve AP50 and typically lowers it.
    assert with_fp["AP50"] <= clean["AP50"] + 1e-12
    assert with_fp["pred_count"] > clean["pred_count"]
    assert with_fp["image_count"] == 2


def test_class_with_no_gt_per_class_unavailable() -> None:
    acc = SplitDetectionAccumulator(research_exact=True)
    acc.add_image(
        "img",
        80,
        80,
        [BBox(0, 0, 10, 10, label="present", confidence=1.0)],
        [
            BBox(0, 0, 10, 10, label="present", confidence=0.9),
            BBox(40, 40, 8, 8, label="absent_only_pred", confidence=0.8),
        ],
    )
    out = acc.evaluate()
    assert out["status"] == "ok"
    per = out["per_class_ap"]
    assert "present" in per
    assert per["present"] is not None
    # Category appears only in preds → zero GT positives → unavailable (not 0.0 invent).
    assert "absent_only_pred" in per
    assert per["absent_only_pred"] is None


def test_research_exact_missing_pycocotools_raises() -> None:
    acc = SplitDetectionAccumulator(research_exact=True)
    acc.add_image(
        "img",
        32,
        32,
        [BBox(0, 0, 5, 5, label="a", confidence=1.0)],
        [BBox(0, 0, 5, 5, label="a", confidence=0.9)],
    )
    with patch.dict("sys.modules", {"pycocotools": None, "pycocotools.coco": None, "pycocotools.cocoeval": None}):
        # Force ImportError path inside evaluate
        real_import = __import__

        def _blocked(name: str, *args: Any, **kwargs: Any):
            if name.startswith("pycocotools"):
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_blocked):
            with pytest.raises(ResearchDependencyError):
                acc.evaluate()


def test_compatibility_missing_pycocotools_unavailable() -> None:
    acc = SplitDetectionAccumulator(research_exact=False)
    acc.add_image(
        "img",
        32,
        32,
        [BBox(0, 0, 5, 5, label="a", confidence=1.0)],
        [BBox(0, 0, 5, 5, label="a", confidence=0.9)],
    )

    real_import = __import__

    def _blocked(name: str, *args: Any, **kwargs: Any):
        if name.startswith("pycocotools"):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_blocked):
        out = acc.evaluate()
    assert out["status"] == "unavailable"
    assert out["reason"] == "pycocotools_missing"
    assert out["AP"] is None


def test_image_proxy_method_labeled_not_primary() -> None:
    acc = SplitDetectionAccumulator()
    acc.add_image(
        "img",
        64,
        64,
        [BBox(0, 0, 10, 10, label="a", confidence=1.0)],
        [BBox(0, 0, 10, 10, label="a", confidence=0.9)],
    )
    proxy = acc.compute_image_proxy_ap()
    assert proxy["backend"] == "in_house_per_image_mean_proxy"
    assert "proxy" in str(proxy.get("note", "")).lower() or proxy["backend"].endswith("proxy")


def test_registry_coco_map_points_to_dataset_primary() -> None:
    from app.core.evaluation.registry import get_metric_registry

    # Clear singleton so updated labels are visible if module was cached earlier.
    import app.core.evaluation.registry as reg_mod

    reg_mod._DEFAULT_REGISTRY = None
    registry = get_metric_registry()
    coco_map = registry.get("coco_map")
    label = coco_map.label.lower()
    assert "dataset" in label or "proxy" in label
    assert "coco_ap" in label or "research primary" in label or "dataset-level" in label.lower()
    assert registry.get("coco_ap").id == "coco_ap"
    assert registry.get("coco_ap50").id == "coco_ap50"
    assert registry.get("ap50_image_proxy").id == "ap50"
