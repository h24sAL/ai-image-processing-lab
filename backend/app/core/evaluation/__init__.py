"""Independent evaluation engine."""

from app.core.evaluation.coco_dataset import SplitDetectionAccumulator
from app.core.evaluation.context import EvaluationContext, EvaluationConfig, EvaluationMetadata
from app.core.evaluation.domains import (
    EVALUATION_DOMAINS,
    GOAL_DEFAULT_DOMAIN,
    ensure_pycocotools_for_research,
    is_detection_domain,
    normalize_domain,
    requires_pycocotools,
    resolve_evaluation_domain,
)
from app.core.evaluation.errors import ResearchDependencyError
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
    "EVALUATION_DOMAINS",
    "EvaluationEngine",
    "EvaluationConfig",
    "EvaluationContext",
    "EvaluationMetadata",
    "EvaluationResult",
    "GOAL_DEFAULT_DOMAIN",
    "MetricDefinition",
    "MetricRegistry",
    "ResearchDependencyError",
    "SplitDetectionAccumulator",
    "detection_metrics",
    "ensure_pycocotools_for_research",
    "extract_boxes_from_mask",
    "get_metric_registry",
    "is_detection_domain",
    "mask_metrics",
    "normalize_domain",
    "requires_pycocotools",
    "resolve_evaluation_domain",
]
