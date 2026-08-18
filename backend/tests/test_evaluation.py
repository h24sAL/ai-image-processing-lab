from __future__ import annotations

import numpy as np

from app.core.evaluation import EvaluationContext, EvaluationEngine


def test_identical_images_have_perfect_similarity(sample_bgr: np.ndarray) -> None:
    engine = EvaluationEngine()
    result = engine.evaluate_context(
        EvaluationContext(
            source_image=sample_bgr,
            processed_image=sample_bgr,
            clean_reference=sample_bgr,
            processing_time_ms=1.5,
        )
    )
    assert result.metrics["mse"] == 0.0
    assert result.metrics["psnr"] == float("inf")
    assert result.metrics["ssim"] == 1.0
    assert "edge_density" in result.metrics
    assert result.metrics["processing_time_ms"] == 1.5


def test_different_images_have_nonzero_mse(sample_bgr: np.ndarray) -> None:
    engine = EvaluationEngine()
    noisy = np.clip(sample_bgr.astype(np.int16) + 20, 0, 255).astype(np.uint8)
    result = engine.evaluate_context(
        EvaluationContext(
            source_image=sample_bgr,
            processed_image=noisy,
            clean_reference=sample_bgr,
        )
    )
    assert result.metrics["mse"] > 0
    assert result.metrics["ssim"] < 1.0


def test_compare_candidates(sample_bgr: np.ndarray) -> None:
    engine = EvaluationEngine()
    candidates = {
        "A": sample_bgr,
        "B": np.zeros_like(sample_bgr),
    }
    results = engine.compare_candidates(sample_bgr, candidates, times_ms={"A": 1.0, "B": 2.0})
    assert set(results) == {"A", "B"}
    assert results["A"].metric_details["ssim"].status == "unavailable"
    assert results["B"].metric_details["ssim"].status == "unavailable"
