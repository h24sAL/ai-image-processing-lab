"""Phase 4 vision endpoints: OCR / detection / segmentation evaluation helpers."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.image_io import base64_to_image, image_to_base64_png
from app.core.pipeline import PipelineEngine, PipelineStep
from app.schemas.models import PipelineStepSchema
from app.services.detection_service import DetectionService
from app.services.ocr_service import OCRService
from app.services.segmentation_service import dice_coefficient, iou_score, region_stats
from pydantic import BaseModel, Field

router = APIRouter(prefix="/vision", tags=["vision"])


class OCRRequest(BaseModel):
    image_base64: str
    engine: str = "auto"
    preprocess_steps: list[PipelineStepSchema] = Field(default_factory=list)
    ground_truth: str | None = None


class DetectionRequest(BaseModel):
    image_base64: str
    engine: str = "contour"
    min_area: int = 100
    model_path: str | None = None
    conf_threshold: float = 0.25
    preprocess_steps: list[PipelineStepSchema] = Field(default_factory=list)


class SegmentationEvalRequest(BaseModel):
    image_base64: str
    mask_base64: str | None = None
    ground_truth_mask_base64: str | None = None
    preprocess_steps: list[PipelineStepSchema] = Field(default_factory=list)


def _run_preprocess(image, steps: list[PipelineStepSchema]):
    if not steps:
        return image
    engine = PipelineEngine()
    result = engine.execute(
        image,
        [
            PipelineStep(
                algorithm_id=s.algorithm_id,
                parameters=s.parameters,
                enabled=s.enabled,
                step_id=s.step_id,
            )
            for s in steps
        ],
        keep_intermediates=False,
    )
    return result.output_image


@router.get("/capabilities")
def capabilities() -> dict:
    ocr = OCRService()
    return {
        "ocr_engines": ocr.available_engines(),
        "detection_engines": ["contour", "onnx_yolo"],
        "segmentation_algorithms": ["kmeans_segmentation", "watershed_segmentation"],
        "restoration_algorithms": ["nlm_denoise", "super_resolution"],
        "note": "Deep models (YOLO/U-Net/ONNX) can be added via plugins or model_path.",
    }


@router.post("/ocr")
def run_ocr(request: OCRRequest) -> dict:
    try:
        image = base64_to_image(request.image_base64)
        processed = _run_preprocess(image, request.preprocess_steps)
        result = OCRService().extract(processed, engine=request.engine)
        payload = result.to_dict()
        payload["processed_base64"] = image_to_base64_png(processed)
        if request.ground_truth:
            payload["character_accuracy"] = OCRService().character_accuracy(
                result.text, request.ground_truth
            )
            payload["character_error_rate"] = OCRService().character_error_rate(
                result.text, request.ground_truth
            )
            words_pred = result.text.split()
            words_gt = request.ground_truth.split()
            payload["word_accuracy"] = (
                float(sum(1 for a, b in zip(words_pred, words_gt, strict=False) if a == b))
                / max(len(words_gt), 1)
            )
        return payload
    except (ValueError, RuntimeError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/detect")
def run_detection(request: DetectionRequest) -> dict:
    try:
        image = base64_to_image(request.image_base64)
        processed = _run_preprocess(image, request.preprocess_steps)
        result = DetectionService().detect(
            processed,
            engine=request.engine,
            min_area=request.min_area,
            model_path=request.model_path,
            conf_threshold=request.conf_threshold,
        )
        return result.to_dict(include_image=True)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/segmentation/evaluate")
def evaluate_segmentation(request: SegmentationEvalRequest) -> dict:
    try:
        image = base64_to_image(request.image_base64)
        processed = _run_preprocess(image, request.preprocess_steps)
        stats = region_stats(processed)
        payload = {
            "stats": stats,
            "processed_base64": image_to_base64_png(processed),
        }
        if request.ground_truth_mask_base64 and request.mask_base64:
            pred = base64_to_image(request.mask_base64)
            gt = base64_to_image(request.ground_truth_mask_base64)
            payload["dice"] = dice_coefficient(pred, gt)
            payload["iou"] = iou_score(pred, gt)
        return payload
    except (ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
