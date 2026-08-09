"""Ground-truth evaluation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.evaluation.supervised import (
    BBox,
    detection_metrics,
    extract_boxes_from_mask,
    mask_metrics,
)
from app.core.image_io import base64_to_image
from app.schemas.models import GroundTruthEvaluateRequest

router = APIRouter(prefix="/ground-truth", tags=["ground-truth"])


@router.post("/evaluate")
def evaluate_ground_truth(request: GroundTruthEvaluateRequest) -> dict:
    try:
        prediction = base64_to_image(request.prediction_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if request.ground_truth_mask_base64:
        try:
            gt = base64_to_image(request.ground_truth_mask_base64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics = mask_metrics(prediction, gt)
        return {
            "mode": "mask",
            "metrics": metrics,
            "notes": [
                "Binary mask metrics: precision / recall / f1 / iou / dice.",
                "Threshold = 127 on grayscale.",
            ],
        }

    if request.ground_truth_boxes:
        gt_boxes = [BBox.from_dict(b.model_dump()) for b in request.ground_truth_boxes]
        pred_boxes = extract_boxes_from_mask(prediction)
        metrics = detection_metrics(
            pred_boxes, gt_boxes, iou_threshold=request.iou_threshold
        )
        return {
            "mode": "boxes",
            "metrics": metrics,
            "predicted_box_count": len(pred_boxes),
            "ground_truth_box_count": len(gt_boxes),
            "notes": [
                "Predicted boxes extracted from prediction mask/contours.",
                f"IoU threshold={request.iou_threshold}",
            ],
        }

    raise HTTPException(
        status_code=400,
        detail="Provide ground_truth_mask_base64 and/or ground_truth_boxes",
    )
