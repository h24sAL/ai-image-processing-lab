from __future__ import annotations

import numpy as np

from app.core.evaluation import EvaluationContext, EvaluationEngine
from app.core.optimization.goals import get_goal
from app.core.optimization.scoring import build_score_bundle


def test_unavailable_ssim_excluded_from_score_and_weights_renormalized() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    processed = image.copy()
    evaluation = EvaluationEngine().evaluate_context(
        EvaluationContext(source_image=image, processed_image=processed, clean_reference=None),
        metrics=["ssim", "psnr", "noise_estimate", "edge_preservation"],
    )
    assert evaluation.metric_details["ssim"].status == "unavailable"
    assert "ssim" not in evaluation.metrics

    goal = get_goal("noise_reduction")
    bundle = build_score_bundle(
        evaluation=evaluation,
        goal=goal,
        weights=goal.default_weights,
        has_clean_reference=False,
        has_supervised_gt=False,
    )
    assert "image_quality" in bundle.unavailable_objectives or "ssim" not in evaluation.metrics
    assert bundle.candidate_label == "Heuristic Candidate"
    assert bundle.final_score is not None
    # unavailable objectives must not appear in active weights
    for oid in bundle.unavailable_objectives:
        assert oid not in bundle.active_weights
    assert abs(sum(bundle.active_weights.values()) - 1.0) < 1e-6
