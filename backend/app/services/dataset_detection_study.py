"""Shared helpers to attach and aggregate dataset-level detection metrics for Study runs."""

from __future__ import annotations

from typing import Any

from app.core.artifacts.kinds import ArtifactKind
from app.core.evaluation.coco_dataset import (
    SplitDetectionAccumulator,
    attach_dataset_metrics_to_aggregates,
    bbox_to_eval_dict,
    evaluate_records_by_split,
    selection_ap_from_dataset_metrics,
    uses_dataset_detection_metrics,
)
from app.core.evaluation.domains import is_detection_domain
from app.core.evaluation.supervised import BBox, extract_boxes_from_mask


def _as_bbox_list(raw: list[Any] | None) -> list[BBox]:
    out: list[BBox] = []
    for item in raw or []:
        if isinstance(item, BBox):
            out.append(item)
        elif isinstance(item, dict):
            out.append(BBox.from_dict(item))
    return out


def pred_boxes_from_artifact(
    artifact: Any,
    processed_image: Any,
    *,
    allow_mask_to_detection: bool = False,
) -> tuple[list[BBox], str | None]:
    """Extract prediction boxes.

    Only DETECTIONS artifacts are used by default. Mask→bbox conversion requires
    an explicit ``allow_mask_to_detection=True`` opt-in.
    """
    if (
        artifact is not None
        and getattr(artifact, "kind", None) == ArtifactKind.DETECTIONS
        and getattr(artifact, "detections", None)
    ):
        boxes = [
            BBox(
                x=float(d.x),
                y=float(d.y),
                w=float(d.w),
                h=float(d.h),
                label=str(d.class_id),
                confidence=float(d.score),
            )
            for d in artifact.detections
        ]
        return boxes, "detections_artifact"
    if allow_mask_to_detection and processed_image is not None:
        return extract_boxes_from_mask(processed_image), "mask_to_detection_explicit"
    return [], None


def build_detection_eval_payload(
    *,
    image_id: str,
    image: Any,
    gt_boxes_raw: list[Any] | None,
    artifact: Any,
    processed_image: Any,
    evaluation_domain: str,
    allow_mask_to_detection: bool = False,
) -> dict[str, Any] | None:
    if not is_detection_domain(evaluation_domain):
        return None
    h, w = (int(image.shape[0]), int(image.shape[1])) if image is not None else (0, 0)
    gt_boxes = _as_bbox_list(gt_boxes_raw)
    pred_boxes, prediction_source = pred_boxes_from_artifact(
        artifact,
        processed_image,
        allow_mask_to_detection=allow_mask_to_detection,
    )
    empty_gt = len(gt_boxes) == 0
    prediction_count = len(pred_boxes)
    false_positive_count = prediction_count if empty_gt else None
    megapixels = float(w * h) / 1_000_000.0 if w > 0 and h > 0 else 0.0
    iscrowd = [
        int(bool((getattr(b, "extras", None) or {}).get("iscrowd", 0))) for b in gt_boxes
    ]
    ignore = [
        1 if (getattr(b, "extras", None) or {}).get("ignore") in (True, 1, "1", "true", "True") else 0
        for b in gt_boxes
    ]
    return {
        "image_id": str(image_id),
        "width": w,
        "height": h,
        "image_width": w,
        "image_height": h,
        "megapixels": megapixels,
        "gt_boxes": [bbox_to_eval_dict(b) for b in gt_boxes],
        "pred_boxes": [bbox_to_eval_dict(b) for b in pred_boxes],
        "empty_gt": empty_gt,
        "prediction_count": prediction_count,
        "false_positive_count": false_positive_count,
        "iscrowd": iscrowd,
        "ignore": ignore,
        "prediction_source": prediction_source,
        "role": "dataset_cocoeval_input",
    }


def annotate_per_image_detection_diagnostic(record: dict[str, Any]) -> None:
    """Mark per-image AP fields as diagnostic (not official COCO AP)."""
    evaluation = record.get("evaluation") or {}
    details = evaluation.get("metric_details") or {}
    for mid in ("ap50", "ap75", "coco_map", "map", "mean_iou"):
        detail = details.get(mid)
        if not isinstance(detail, dict):
            continue
        note = str(detail.get("note") or "")
        tag = "diagnostic_per_image_fp_fn_iou_not_coco_dataset_ap"
        if tag not in note:
            detail["note"] = f"{note}; {tag}".strip("; ").strip()
            detail["metric_role"] = "diagnostic_per_image"
    record["detection_metrics_role"] = "diagnostic_per_image_fp_fn_iou_not_coco_ap"


def finalize_run_detection_metrics(
    *,
    raw_records: list[dict[str, Any]],
    aggregates: list[dict[str, Any]],
    research_exact: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if not any(r.get("detection_eval") for r in raw_records):
        return aggregates, {}
    dataset_metrics = evaluate_records_by_split(raw_records, research_exact=research_exact)
    enriched = attach_dataset_metrics_to_aggregates(aggregates, dataset_metrics)
    return enriched, dataset_metrics


def score_candidate_dataset_ap(
    *,
    val_records: list[dict[str, Any]],
    metrics: list[str],
    research_exact: bool,
) -> tuple[float | None, dict[str, Any]]:
    """One COCOeval over validation images for a candidate; returns (score, metrics_dict)."""
    acc = SplitDetectionAccumulator(research_exact=research_exact)
    for record in val_records:
        payload = record.get("detection_eval")
        if not payload:
            continue
        from app.core.evaluation.coco_dataset import bbox_from_eval_dict

        gt_boxes = [bbox_from_eval_dict(b) for b in (payload.get("gt_boxes") or [])]
        pred_boxes = [bbox_from_eval_dict(b) for b in (payload.get("pred_boxes") or [])]
        acc.add_image(
            str(payload.get("image_id") or record.get("image_id")),
            int(payload.get("width") or payload.get("image_width") or 0),
            int(payload.get("height") or payload.get("image_height") or 0),
            gt_boxes,
            pred_boxes,
            iscrowd=payload.get("iscrowd"),
            ignore=payload.get("ignore"),
        )
    dataset_metrics = acc.evaluate()
    score = selection_ap_from_dataset_metrics(dataset_metrics, metrics)
    return score, dataset_metrics


__all__ = [
    "annotate_per_image_detection_diagnostic",
    "build_detection_eval_payload",
    "finalize_run_detection_metrics",
    "pred_boxes_from_artifact",
    "score_candidate_dataset_ap",
    "uses_dataset_detection_metrics",
]
