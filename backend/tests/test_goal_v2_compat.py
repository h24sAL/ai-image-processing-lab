from __future__ import annotations

from app.core.optimization.goals import get_goal
from app.core.optimization.scoring import normalize_weights, objective_scores, weighted_score


def test_goal_v2_aliases_legacy_objective_weights() -> None:
    goal = get_goal("edge_detection")
    normalized = normalize_weights({"edge_accuracy": 0.6, "continuity": 0.4}, goal)
    assert "edge_density" in normalized
    assert "edge_accuracy" not in normalized


def test_weighted_score_skips_unavailable_objectives() -> None:
    goal = get_goal("noise_reduction")
    scores = objective_scores({"noise_estimate": 10.0, "edge_preservation": 0.7}, goal)
    assert "image_quality" not in scores

    total = weighted_score(scores, goal.default_weights)
    assert total > 0.0
