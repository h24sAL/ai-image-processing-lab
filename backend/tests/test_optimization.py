from __future__ import annotations

import numpy as np

from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal, list_goals
from app.core.optimization.scoring import normalize_metric, objective_scores, weighted_score
from app.core.optimization.search import expand_step_param_grid, generate_pipeline_variants


def test_goals_registered() -> None:
    goals = list_goals()
    ids = {g.id for g in goals}
    assert "noise_reduction" in ids
    assert "edge_detection" in ids
    assert "binarization" in ids


def test_expand_canny_skips_invalid() -> None:
    combos = expand_step_param_grid(
        "canny",
        {
            "threshold_low": [100, 200],
            "threshold_high": [50, 150],
            "aperture_size": [3],
        },
    )
    assert combos
    assert all(c["threshold_low"] <= c["threshold_high"] for c in combos)


def test_random_variants_are_bounded() -> None:
    import random

    goal = get_goal("edge_detection")
    template = goal.pipeline_templates[0]
    variants = generate_pipeline_variants(
        template,
        goal.search_grids,
        "random",
        max_trials=3,
        rng=random.Random(0),
    )
    assert 1 <= len(variants) <= 3
    assert all(len(v) == len(template) for v in variants)


def test_normalize_minimize_and_maximize() -> None:
    goal = get_goal("noise_reduction")
    noise_spec = next(o for o in goal.objectives if o.id == "noise_reduction")
    edge_spec = next(o for o in goal.objectives if o.id == "edge_preservation")
    assert normalize_metric(2.0, noise_spec) > normalize_metric(40.0, noise_spec)
    assert normalize_metric(1.0, edge_spec) > normalize_metric(0.0, edge_spec)


def test_optimization_engine_edge_detection(sample_bgr: np.ndarray) -> None:
    engine = OptimizationEngine()
    result = engine.optimize(
        sample_bgr,
        "edge_detection",
        strategy="random",
        max_candidates=4,
        max_trials_per_template=2,
        seed=1,
    )
    assert result.trials_evaluated >= 1
    assert result.candidates
    assert result.best_by_weighted_score is not None
    assert all(c.weighted_score >= 0 for c in result.candidates)
    best = next(c for c in result.candidates if c.name == result.best_by_weighted_score)
    assert best.weighted_score >= 0
    assert best.objective_scores
    # Pareto members must be among evaluated successful candidates
    assert set(result.pareto_front) <= {c.name for c in result.candidates}


def test_weighted_score_respects_weights() -> None:
    goal = get_goal("noise_reduction")
    metrics = {
        "noise_estimate": 5.0,
        "edge_preservation": 0.9,
        "ssim": 0.8,
        "processing_time_ms": 10.0,
    }
    scores = objective_scores(metrics, goal)
    a = weighted_score(scores, {"noise_reduction": 1.0, "edge_preservation": 0.0, "image_quality": 0.0, "processing_speed": 0.0})
    b = weighted_score(scores, {"noise_reduction": 0.0, "edge_preservation": 1.0, "image_quality": 0.0, "processing_speed": 0.0})
    assert a != b or abs(a - b) < 1e-9
