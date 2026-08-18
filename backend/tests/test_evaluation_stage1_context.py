from __future__ import annotations

import numpy as np

from app.core.evaluation import BBox, EvaluationContext, EvaluationEngine


def test_full_reference_metrics_become_unavailable_without_clean_reference(
    sample_bgr: np.ndarray,
) -> None:
    result = EvaluationEngine().evaluate_context(
        EvaluationContext(
            source_image=sample_bgr,
            processed_image=sample_bgr,
            processing_time_ms=3.2,
        )
    )

    assert "mse" not in result.metrics
    assert result.metric_details["mse"].status == "unavailable"
    assert result.metric_details["psnr"].status == "unavailable"
    assert result.metric_details["ssim"].status == "unavailable"
    assert result.metrics["processing_time_ms"] == 3.2
    assert result.metric_details["edge_density"].status == "ok"


def test_detection_ap50_is_available_with_bbox_ground_truth() -> None:
    image = np.zeros((32, 32), dtype=np.uint8)
    image[8:24, 8:24] = 255
    result = EvaluationEngine().evaluate_context(
        EvaluationContext(
            source_image=image,
            processed_image=image,
            bbox_ground_truth=[BBox(x=8, y=8, w=16, h=16)],
        ),
        metrics=["ap50", "mean_iou"],
    )
    assert result.metrics["ap50"] == 1.0
    assert result.metrics["map"] == 1.0
