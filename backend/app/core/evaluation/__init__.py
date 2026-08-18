"""Independent evaluation engine."""

from app.core.evaluation.context import EvaluationContext, EvaluationMetadata
from app.core.evaluation.metrics import EvaluationEngine, EvaluationResult
from app.core.evaluation.registry import MetricDefinition, MetricRegistry, get_metric_registry
from app.core.evaluation.supervised import (
    BBox,
    detection_metrics,
    extract_boxes_from_mask,
    mask_metrics,
)

__all__ = [
    "BBox",
    "EvaluationEngine",
    "EvaluationContext",
    "EvaluationMetadata",
    "EvaluationResult",
    "MetricDefinition",
    "MetricRegistry",
    "detection_metrics",
    "extract_boxes_from_mask",
    "get_metric_registry",
    "mask_metrics",
]
