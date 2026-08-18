"""Multi-objective scoring from quantitative metrics."""

from __future__ import annotations

from typing import Any

from app.core.optimization.goals import GoalDefinition, ObjectiveSpec


def normalize_metric(value: float, spec: ObjectiveSpec) -> float:
    """Map raw metric to 0..100 where higher is always better for weighted score."""
    if value != value:  # NaN
        return 0.0
    if value == float("inf"):
        raw = 100.0 if spec.direction == "maximize" else 0.0
        return raw
    if value == float("-inf"):
        return 0.0

    low, high = spec.ref_low, spec.ref_high
    if high == low:
        return 50.0

    clipped = max(min(value, max(low, high)), min(low, high))
    if high > low:
        ratio = (clipped - low) / (high - low)
    else:
        ratio = (clipped - high) / (low - high)

    if spec.direction == "minimize":
        ratio = 1.0 - ratio

    return float(max(0.0, min(100.0, ratio * 100.0)))


def objective_scores(metrics: dict[str, float], goal: GoalDefinition) -> dict[str, float]:
    scores: dict[str, float] = {}
    for spec in goal.objectives:
        if spec.metric not in metrics:
            continue
        scores[spec.id] = normalize_metric(float(metrics[spec.metric]), spec)
    return scores


def weighted_score(
    scores: dict[str, float],
    weights: dict[str, float],
) -> float:
    active = {key: float(weight) for key, weight in weights.items() if key in scores}
    total_w = sum(active.values()) or 1.0
    acc = 0.0
    for key, weight in active.items():
        acc += (weight / total_w) * float(scores[key])
    return float(acc)


def normalize_weights(weights: dict[str, float], goal: GoalDefinition) -> dict[str, float]:
    """Keep only known objective ids and renormalize."""
    aliases = goal.objective_aliases
    cleaned = {
        obj.id: float(weights[obj.id])
        for obj in goal.objectives
        if obj.id in weights and float(weights[obj.id]) >= 0
    }
    for legacy_id, canonical_id in aliases.items():
        if canonical_id in cleaned:
            continue
        if legacy_id in weights and float(weights[legacy_id]) >= 0:
            cleaned[canonical_id] = float(weights[legacy_id])
    if not cleaned:
        cleaned = dict(goal.default_weights)
    total = sum(cleaned.values()) or 1.0
    return {k: v / total for k, v in cleaned.items()}


def objective_vector(scores: dict[str, float], goal: GoalDefinition) -> list[float]:
    """Vector used for Pareto (already higher-is-better scores)."""
    return [float(scores.get(obj.id, float("-inf"))) for obj in goal.objectives]


def maximize_mask(goal: GoalDefinition) -> list[bool]:
    # objective_scores already converts minimize metrics to higher-is-better
    return [True for _ in goal.objectives]


def summarize_objectives(goal: GoalDefinition) -> list[dict[str, Any]]:
    return [
        {
            "id": o.id,
            "label": o.label,
            "metric": o.metric,
            "direction": o.direction,
        }
        for o in goal.objectives
    ]
