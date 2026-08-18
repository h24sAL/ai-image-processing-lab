"""Explicit evaluation inputs for Stage 1 validity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.evaluation.supervised import BBox


@dataclass
class EvaluationMetadata:
    resize_policy: str = "match_processed_to_source"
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
