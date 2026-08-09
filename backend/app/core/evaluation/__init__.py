"""Independent evaluation engine."""

from app.core.evaluation.metrics import EvaluationEngine, EvaluationResult
from app.core.evaluation.supervised import (
    BBox,
    detection_metrics,
    extract_boxes_from_mask,
    mask_metrics,
)

__all__ = [
    "BBox",
    "EvaluationEngine",
    "EvaluationResult",
    "detection_metrics",
    "extract_boxes_from_mask",
    "mask_metrics",
]
