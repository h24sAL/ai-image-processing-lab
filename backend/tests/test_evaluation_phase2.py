from __future__ import annotations

import numpy as np

from app.core.evaluation import EvaluationEngine


def test_phase2_metrics_present(sample_bgr: np.ndarray) -> None:
    engine = EvaluationEngine()
    processed = sample_bgr.copy()
    processed = processed // 2
    result = engine.evaluate(
        sample_bgr,
        processed,
        processing_time_ms=12.0,
        metrics=list(EvaluationEngine.PHASE2_METRICS),
    )
    for key in EvaluationEngine.PHASE2_METRICS:
        assert key in result.metrics
    assert result.metrics["processing_time_ms"] == 12.0
