"""Explicit evaluation inputs for Stage 1 validity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.artifacts.spatial import SpatialTransform
from app.core.artifacts.types import TypedArtifact
from app.core.evaluation.supervised import BBox


@dataclass
class EvaluationConfig:
    mask_threshold: int = 127
    foreground_polarity: str = "bright"  # bright | dark
    ignore_label: int | None = None
    roi_mask: np.ndarray | None = None
    bbox_iou_thresholds: tuple[float, ...] = (0.5, 0.75)
    class_aware_matching: bool = True
    spatial_transform: SpatialTransform | None = None
    coco_iou_thresholds: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
    empty_ground_truth_policy: str = "exclude"  # exclude | perfect | zero | error
    detection_out_of_bounds_policy: str = "error"  # clip | error

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_threshold": self.mask_threshold,
            "foreground_polarity": self.foreground_polarity,
            "ignore_label": self.ignore_label,
            "has_roi_mask": self.roi_mask is not None,
            "bbox_iou_thresholds": list(self.bbox_iou_thresholds),
            "class_aware_matching": self.class_aware_matching,
            "spatial_transform": self.spatial_transform.to_dict() if self.spatial_transform else None,
            "coco_iou_thresholds": list(self.coco_iou_thresholds),
            "empty_ground_truth_policy": self.empty_ground_truth_policy,
            "detection_out_of_bounds_policy": self.detection_out_of_bounds_policy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "EvaluationConfig":
        if not data:
            return cls()
        return cls(
            mask_threshold=int(data.get("mask_threshold", 127)),
            foreground_polarity=str(data.get("foreground_polarity", "bright")),
            ignore_label=data.get("ignore_label"),
            bbox_iou_thresholds=tuple(float(x) for x in data.get("bbox_iou_thresholds", (0.5, 0.75))),
            class_aware_matching=bool(data.get("class_aware_matching", True)),
            spatial_transform=SpatialTransform.from_dict(data.get("spatial_transform")),
            coco_iou_thresholds=tuple(
                float(x) for x in data.get("coco_iou_thresholds", tuple(round(0.5 + 0.05 * i, 2) for i in range(10)))
            ),
            empty_ground_truth_policy=str(data.get("empty_ground_truth_policy", "exclude")),
            detection_out_of_bounds_policy=str(data.get("detection_out_of_bounds_policy", "error")),
        )


@dataclass
class EvaluationMetadata:
    resize_policy: str = "require_matching_aspect_or_recorded_transform"
    color_conversion: str = "grayscale_for_metrics"
    threshold_polarity: str = "foreground_gt_127"
    boundary_tolerance_px: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "resize_policy": self.resize_policy,
            "color_conversion": self.color_conversion,
            "threshold_polarity": self.threshold_polarity,
            "boundary_tolerance_px": self.boundary_tolerance_px,
            **self.extras,
        }


@dataclass
class EvaluationContext:
    source_image: np.ndarray
    processed_image: np.ndarray
    clean_reference: np.ndarray | None = None
    mask_ground_truth: np.ndarray | None = None
    bbox_ground_truth: list[BBox] | None = None
    metadata: EvaluationMetadata = field(default_factory=EvaluationMetadata)
    goal_id: str | None = None
    processing_time_ms: float | None = None
    evaluation_config: EvaluationConfig = field(default_factory=EvaluationConfig)
    processed_artifact: TypedArtifact | None = None
    # Official SplitDetectionAccumulator.evaluate() result for dataset-level coco_ap*
    dataset_detection_metrics: dict[str, Any] | None = None
