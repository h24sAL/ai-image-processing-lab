"""Official dataset-level COCO detection evaluation via pycocotools COCOeval.

Per-image AP mean is a proxy only; research conclusions must use SplitDetectionAccumulator.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.evaluation.errors import ResearchDependencyError
from app.core.evaluation.supervised import BBox, detection_metrics

METRIC_IMPLEMENTATION_VERSION = 1
BACKEND_OFFICIAL = "pycocotools_cocoeval"
BACKEND_IMAGE_PROXY = "in_house_per_image_mean_proxy"

# Goal / registry ids that imply dataset-level detection selection or reporting.
DETECTION_DATASET_METRIC_IDS = frozenset(
    {
        "ap50",
        "ap75",
        "coco_map",
        "map",
        "coco_ap",
        "coco_ap50",
        "coco_ap75",
        "ap50_image_proxy",
        "ap75_image_proxy",
        "coco_map_image_proxy",
    }
)


def uses_dataset_detection_metrics(
    metrics: list[str] | tuple[str, ...] | None,
    *,
    evaluation_domain: str | None = None,
) -> bool:
    """True when metrics include dataset COCO AP ids and domain is detection (when given)."""
    if evaluation_domain is not None and str(evaluation_domain).strip().lower() != "detection":
        return False
    if not metrics:
        return False
    return bool(set(metrics) & DETECTION_DATASET_METRIC_IDS)


def _box_iscrowd(box: BBox, explicit: int | None = None) -> int:
    """Crowd flag only — ignore is a separate annotation field (not a synonym)."""
    if explicit is not None:
        return int(explicit)
    extras = getattr(box, "extras", None) or {}
    if "iscrowd" in extras:
        return int(bool(extras["iscrowd"]))
    return 0


def _box_ignored(box: BBox) -> bool:
    extras = getattr(box, "extras", None) or {}
    return extras.get("ignore") in (True, 1, "1", "true", "True")


def _box_ignore_flag(box: BBox, explicit: int | None = None) -> int:
    if explicit is not None:
        return int(explicit)
    return 1 if _box_ignored(box) else 0


def _box_area(box: BBox) -> float:
    extras = getattr(box, "extras", None) or {}
    if "area" in extras and isinstance(extras["area"], (int, float)):
        return float(extras["area"])
    return float(box.w * box.h)


def _cocoeval_prepare_respect_ignore(ev: Any, coco_gt: Any, *, base_prepare: Any) -> None:
    """Stock pycocotools overwrites ann['ignore'] from iscrowd only; restore explicit ignore."""
    base_prepare()
    for gts in ev._gts.values():
        for gt in gts:
            ann = coco_gt.anns.get(gt.get("id"))
            if ann is None:
                gt["ignore"] = bool(gt.get("ignore", 0)) or bool(gt.get("iscrowd", 0))
            else:
                gt["ignore"] = bool(ann.get("ignore", 0)) or bool(ann.get("iscrowd", 0))


def bind_cocoeval_ignore_prepare(ev: Any, coco_gt: Any) -> None:
    """Patch COCOeval._prepare so explicit ignore flags survive evaluation."""
    base_prepare = ev._prepare
    ev._prepare = lambda: _cocoeval_prepare_respect_ignore(  # type: ignore[method-assign]
        ev, coco_gt, base_prepare=base_prepare
    )


class SplitDetectionAccumulator:
    """Accumulate GT/preds across images for one split, then run pycocotools once."""

    def __init__(self, *, research_exact: bool = False) -> None:
        self.research_exact = bool(research_exact)
        self._entries: list[dict[str, Any]] = []

    def add_image(
        self,
        image_id: str,
        width: int,
        height: int,
        gt_boxes: list[BBox],
        pred_boxes: list[BBox],
        *,
        iscrowd: list[int] | None = None,
        ignore: list[int] | None = None,
    ) -> None:
        """Register one image. Empty-GT with preds still contributes FPs; both empty is included."""
        gt_list = list(gt_boxes or [])
        pred_list = list(pred_boxes or [])
        if iscrowd is not None and len(iscrowd) != len(gt_list):
            raise ValueError(
                f"iscrowd length {len(iscrowd)} != gt_boxes length {len(gt_list)} "
                f"for image_id={image_id!r}"
            )
        if ignore is not None and len(ignore) != len(gt_list):
            raise ValueError(
                f"ignore length {len(ignore)} != gt_boxes length {len(gt_list)} "
                f"for image_id={image_id!r}"
            )
        crowd_flags = (
            [int(v) for v in iscrowd]
            if iscrowd is not None
            else [_box_iscrowd(b) for b in gt_list]
        )
        ignore_flags = (
            [int(v) for v in ignore]
            if ignore is not None
            else [_box_ignore_flag(b) for b in gt_list]
        )
        self._entries.append(
            {
                "image_id": str(image_id),
                "width": int(width),
                "height": int(height),
                "gt_boxes": gt_list,
                "pred_boxes": pred_list,
                "iscrowd": crowd_flags,
                "ignore": ignore_flags,
            }
        )

    def _stable_maps(self) -> tuple[dict[str, int], dict[str, int], list[str]]:
        image_ids = sorted({e["image_id"] for e in self._entries})
        image_map = {iid: i + 1 for i, iid in enumerate(image_ids)}
        cat_names: set[str] = set()
        for e in self._entries:
            for box in e["gt_boxes"]:
                cat_names.add(str(box.label))
            for box in e["pred_boxes"]:
                cat_names.add(str(box.label))
        sorted_cats = sorted(cat_names)
        cat_map = {name: i + 1 for i, name in enumerate(sorted_cats)}
        return image_map, cat_map, sorted_cats

    def _unavailable(
        self,
        *,
        reason: str,
        pycocotools_version: str | None = None,
    ) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "backend": BACKEND_OFFICIAL,
            "metric_implementation_version": METRIC_IMPLEMENTATION_VERSION,
            "pycocotools_version": pycocotools_version,
            "reason": reason,
            "AP": None,
            "AP50": None,
            "AP75": None,
            "AP_small": None,
            "AP_medium": None,
            "AP_large": None,
            "AR_maxDets_1": None,
            "AR_maxDets_10": None,
            "AR_maxDets_100": None,
            "per_class_ap": {},
            "iou_thresholds": [],
            "area_ranges": [],
            "max_dets": [],
            "image_count": len(self._entries),
            "gt_annotation_count": 0,
            "pred_count": 0,
        }

    def evaluate(self) -> dict[str, Any]:
        """Run official COCOeval once over accumulated images."""
        try:
            import pycocotools
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            if self.research_exact:
                from app.services.research_preflight import default_install_cmd

                install_cmd = default_install_cmd(package="pycocotools>=2.0.7")
                raise ResearchDependencyError(
                    "research_exact requires pycocotools for dataset-level COCOeval; "
                    f"install with: {install_cmd} "
                    f"(or {default_install_cmd()}). Refusing silent proxy fallback.",
                    missing=[
                        {
                            "name": "pycocotools",
                            "import_name": "pycocotools",
                            "install_cmd": install_cmd,
                        }
                    ],
                    install_cmd=install_cmd,
                ) from exc
            return self._unavailable(reason="pycocotools_missing")

        pycocotools_version = str(getattr(pycocotools, "__version__", "unknown"))

        if not self._entries:
            return self._unavailable(
                reason="empty_split",
                pycocotools_version=pycocotools_version,
            )

        image_map, cat_map, sorted_cats = self._stable_maps()
        images = [
            {
                "id": image_map[e["image_id"]],
                "width": e["width"],
                "height": e["height"],
                "file_name": e["image_id"],
            }
            for e in sorted(self._entries, key=lambda row: row["image_id"])
        ]

        annotations: list[dict[str, Any]] = []
        ann_id = 1
        pred_count = 0
        for e in self._entries:
            iid = image_map[e["image_id"]]
            ignore_flags = e.get("ignore") or [_box_ignore_flag(b) for b in e["gt_boxes"]]
            for box, crowd, ign in zip(e["gt_boxes"], e["iscrowd"], ignore_flags, strict=True):
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": iid,
                        "category_id": cat_map[str(box.label)],
                        "bbox": [float(box.x), float(box.y), float(box.w), float(box.h)],
                        "area": _box_area(box),
                        "iscrowd": int(crowd),
                        "ignore": int(ign),
                    }
                )
                ann_id += 1
            pred_count += len(e["pred_boxes"])

        if not annotations:
            # No GT in entire split → do not invent AP=0 or AP=1.
            out = self._unavailable(
                reason="no_gt_annotations",
                pycocotools_version=pycocotools_version,
            )
            out["pred_count"] = pred_count
            out["image_count"] = len(self._entries)
            return out

        if not cat_map:
            categories = [{"id": 1, "name": "object"}]
        else:
            categories = [{"id": cat_map[name], "name": name} for name in sorted_cats]

        dataset = {
            "info": {"description": "SplitDetectionAccumulator"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        coco_gt = COCO()
        coco_gt.dataset = dataset
        coco_gt.createIndex()

        dets: list[dict[str, Any]] = []
        for e in self._entries:
            iid = image_map[e["image_id"]]
            for box in e["pred_boxes"]:
                label = str(box.label)
                if label not in cat_map:
                    continue
                dets.append(
                    {
                        "image_id": iid,
                        "category_id": cat_map[label],
                        "bbox": [float(box.x), float(box.y), float(box.w), float(box.h)],
                        "score": float(box.confidence),
                        "area": float(box.w * box.h),
                    }
                )

        coco_dt = self._load_detections(coco_gt, dets, categories)

        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        # pycocotools derives ignore from iscrowd only; keep explicit ignore for non-crowd ignores.
        bind_cocoeval_ignore_prepare(ev, coco_gt)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

        def _stat(idx: int) -> float | None:
            raw = float(ev.stats[idx])
            if raw < 0:
                return None
            return raw

        per_class_ap = self._per_class_ap(ev, cat_map)
        area_ranges = [
            {"name": name, "range": list(rng)}
            for name, rng in zip(ev.params.areaRngLbl, ev.params.areaRng, strict=True)
        ]

        return {
            "status": "ok",
            "backend": BACKEND_OFFICIAL,
            "metric_implementation_version": METRIC_IMPLEMENTATION_VERSION,
            "pycocotools_version": pycocotools_version,
            "AP": _stat(0),
            "AP50": _stat(1),
            "AP75": _stat(2),
            "AP_small": _stat(3),
            "AP_medium": _stat(4),
            "AP_large": _stat(5),
            "AR_maxDets_1": _stat(6),
            "AR_maxDets_10": _stat(7),
            "AR_maxDets_100": _stat(8),
            "per_class_ap": per_class_ap,
            "iou_thresholds": [float(x) for x in ev.params.iouThrs],
            "area_ranges": area_ranges,
            "max_dets": [int(x) for x in ev.params.maxDets],
            "image_count": len(self._entries),
            "gt_annotation_count": len(annotations),
            "pred_count": pred_count,
            "category_ids": {name: cat_map[name] for name in sorted_cats},
            "image_id_map": dict(image_map),
        }

    @staticmethod
    def _load_detections(coco_gt: Any, dets: list[dict[str, Any]], categories: list[dict[str, Any]]) -> Any:
        from pycocotools.coco import COCO

        if dets:
            return coco_gt.loadRes(dets)
        # Empty detections: avoid flaky loadRes([]) across pycocotools versions.
        coco_dt = COCO()
        coco_dt.dataset = {
            "info": coco_gt.dataset.get("info", {}),
            "licenses": [],
            "images": list(coco_gt.dataset.get("images") or []),
            "annotations": [],
            "categories": list(categories),
        }
        coco_dt.createIndex()
        return coco_dt

    @staticmethod
    def _per_class_ap(ev: Any, cat_map: dict[str, int]) -> dict[str, float | None]:
        """Per-category AP@[.50:.95] (area=all, maxDets=100). Zero-GT classes → unavailable."""
        id_to_name = {cid: name for name, cid in cat_map.items()}
        out: dict[str, float | None] = {name: None for name in sorted(cat_map)}
        precision = (ev.eval or {}).get("precision")
        if precision is None:
            return out
        # precision: [T, R, K, A, M]
        cat_ids = list(ev.params.catIds)
        area_idx = 0  # all
        max_det_idx = len(ev.params.maxDets) - 1  # typically 100
        for k, cid in enumerate(cat_ids):
            name = id_to_name.get(int(cid))
            if name is None:
                continue
            s = precision[:, :, k, area_idx, max_det_idx]
            valid = s[s > -1]
            if valid.size == 0:
                out[name] = None
            else:
                out[name] = float(np.mean(valid))
        return out

    def compute_image_proxy_ap(self) -> dict[str, Any]:
        """Compatibility-only per-image mean AP. Not primary under research_exact."""
        ap50s: list[float] = []
        ap75s: list[float] = []
        maps: list[float] = []
        for e in self._entries:
            m = detection_metrics(
                e["pred_boxes"],
                e["gt_boxes"],
                empty_gt_policy="exclude",
            )
            if m.get("status") == "unavailable":
                continue
            if m.get("ap50") is not None:
                ap50s.append(float(m["ap50"]))
            if m.get("ap75") is not None:
                ap75s.append(float(m["ap75"]))
            if m.get("coco_map") is not None:
                maps.append(float(m["coco_map"]))
        if not ap50s and not maps:
            return {
                "status": "unavailable",
                "backend": BACKEND_IMAGE_PROXY,
                "metric_implementation_version": METRIC_IMPLEMENTATION_VERSION,
                "reason": "no_valid_per_image_ap",
                "AP": None,
                "AP50": None,
                "AP75": None,
                "note": "in_house_per_image_mean_proxy; not official COCOeval",
            }
        return {
            "status": "ok",
            "backend": BACKEND_IMAGE_PROXY,
            "metric_implementation_version": METRIC_IMPLEMENTATION_VERSION,
            "AP": float(np.mean(maps)) if maps else None,
            "AP50": float(np.mean(ap50s)) if ap50s else None,
            "AP75": float(np.mean(ap75s)) if ap75s else None,
            "image_count": len(self._entries),
            "valid_image_count": max(len(ap50s), len(maps)),
            "note": "in_house_per_image_mean_proxy; not official COCOeval",
        }


def bbox_to_eval_dict(box: BBox) -> dict[str, Any]:
    return {
        "x": float(box.x),
        "y": float(box.y),
        "w": float(box.w),
        "h": float(box.h),
        "label": str(box.label),
        "confidence": float(box.confidence),
        "extras": dict(getattr(box, "extras", None) or {}),
    }


def bbox_from_eval_dict(data: dict[str, Any]) -> BBox:
    return BBox.from_dict(data)


def selection_ap_from_dataset_metrics(
    dataset_metrics: dict[str, Any],
    metrics: list[str] | tuple[str, ...] | None,
) -> float | None:
    """Pick a scalar AP for candidate ranking from official dataset metrics."""
    if dataset_metrics.get("status") != "ok":
        return None
    ids = set(metrics or [])
    if ids & {"coco_ap", "coco_map"}:
        return dataset_metrics.get("AP")
    if ids & {"coco_ap75", "ap75", "ap75_image_proxy"}:
        return dataset_metrics.get("AP75")
    if ids & {"coco_ap50", "ap50", "map", "ap50_image_proxy"}:
        return dataset_metrics.get("AP50")
    return dataset_metrics.get("AP50")


def evaluate_records_by_split(
    records: list[dict[str, Any]],
    *,
    research_exact: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build SplitDetectionAccumulator per split from record['detection_eval'] payloads."""
    by_split: dict[str, SplitDetectionAccumulator] = {}
    for record in records:
        payload = record.get("detection_eval")
        if not payload:
            continue
        split = str(record.get("split") or "unknown")
        acc = by_split.setdefault(split, SplitDetectionAccumulator(research_exact=research_exact))
        gt_boxes = [bbox_from_eval_dict(b) for b in (payload.get("gt_boxes") or [])]
        pred_boxes = [bbox_from_eval_dict(b) for b in (payload.get("pred_boxes") or [])]
        acc.add_image(
            str(payload.get("image_id") or record.get("image_id")),
            int(payload.get("width") or 0),
            int(payload.get("height") or 0),
            gt_boxes,
            pred_boxes,
            iscrowd=payload.get("iscrowd"),
            ignore=payload.get("ignore"),
        )
    return {split: acc.evaluate() for split, acc in by_split.items()}


def attach_dataset_metrics_to_aggregates(
    aggregates: list[dict[str, Any]],
    dataset_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in aggregates:
        row = dict(entry)
        split = str(row.get("split") or "")
        if split in dataset_metrics:
            row["dataset_level_detection"] = dataset_metrics[split]
        out.append(row)
    return out
