from __future__ import annotations

import numpy as np

from app.core.pipeline import PipelineEngine, PipelineStep


def test_pipeline_executes_ordered_steps(sample_bgr: np.ndarray) -> None:
    engine = PipelineEngine()
    result = engine.execute(
        sample_bgr,
        [
            PipelineStep("grayscale"),
            PipelineStep("gaussian", {"kernel_size": 3, "sigma_x": 1.0, "sigma_y": 1.0}),
            PipelineStep("canny", {"threshold_low": 40, "threshold_high": 120, "aperture_size": 3}),
        ],
    )
    assert result.output_image.shape[:2] == sample_bgr.shape[:2]
    assert len(result.steps) == 3
    assert result.total_elapsed_ms >= 0
    assert len(result.intermediate_images) == 4  # original + 3 steps


def test_disabled_step_is_skipped(sample_bgr: np.ndarray) -> None:
    engine = PipelineEngine()
    result = engine.execute(
        sample_bgr,
        [
            PipelineStep("grayscale", enabled=True),
            PipelineStep("median", {"kernel_size": 5}, enabled=False),
            PipelineStep("otsu", enabled=True),
        ],
    )
    assert result.steps[1].enabled is False
    assert result.steps[1].elapsed_ms == 0.0


def test_pipeline_reproducible_with_same_params(sample_bgr: np.ndarray) -> None:
    engine = PipelineEngine()
    steps = [
        PipelineStep("clahe", {"clip_limit": 2.0, "tile_grid_size": 8}),
        PipelineStep("median", {"kernel_size": 3}),
    ]
    a = engine.execute(sample_bgr, steps, keep_intermediates=False).output_image
    b = engine.execute(sample_bgr, steps, keep_intermediates=False).output_image
    assert np.array_equal(a, b)
