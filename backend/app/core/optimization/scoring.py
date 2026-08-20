"""Multi-objective scoring from quantitative metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.evaluation.types import EvaluationResult
from app.core.optimization.goals import GoalDefinition, ObjectiveSpec

NORMALIZATION_VERSION = 3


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


@dataclass
class ScoreBundle:
    raw_metrics: dict[str, float]
    normalized_scores: dict[str, float]
    requested_weights: dict[str, float]
    active_objectives: list[str]
    active_weights: dict[str, float]
    final_score: float | None
    candidate_label: str
    profile: str
    normalization_version: int = NORMALIZATION_VERSION
    unavailable_objectives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_metrics": self.raw_metrics,
            "normalized_scores": self.normalized_scores,
            "requested_weights": self.requested_weights,
            "active_objectives": self.active_objectives,
            "active_weights": self.active_weights,
            "weights": self.active_weights,
            "final_score": self.final_score,
            "candidate_label": self.candidate_label,
            "profile": self.profile,
            "normalization_version": self.normalization_version,
            "unavailable_objectives": self.unavailable_objectives,
        }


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


def build_score_bundle(
    *,
    evaluation: EvaluationResult,
    goal: GoalDefinition,
    weights: dict[str, float],
    has_clean_reference: bool = False,
    has_supervised_gt: bool = False,
) -> ScoreBundle:
    """Exclude unavailable metrics from scoring and renormalize active weights."""
    requested = normalize_weights(weights, goal)
    details = evaluation.metric_details
    raw = dict(evaluation.metrics)
    normalized: dict[str, float] = {}
    unavailable: list[str] = []
    active_ids: list[str] = []

    for spec in goal.objectives:
        detail = details.get(spec.metric)
        if detail is None:
            # try canonical proxy ids / aliases already flattened into metrics
            if spec.metric not in raw:
                unavailable.append(spec.id)
                continue
        elif detail.status != "ok" or detail.value is None:
            unavailable.append(spec.id)
            continue
        if spec.metric in {"ssim", "psnr", "mse"} and not has_clean_reference:
            unavailable.append(spec.id)
            continue
        if spec.metric not in raw:
            unavailable.append(spec.id)
            continue
        normalized[spec.id] = normalize_metric(float(raw[spec.metric]), spec)
        active_ids.append(spec.id)

    active_weights = {oid: requested[oid] for oid in active_ids if oid in requested}
    if not active_weights and active_ids:
        active_weights = {oid: 1.0 for oid in active_ids}
    total = sum(active_weights.values()) or 1.0
    active_weights = {k: v / total for k, v in active_weights.items()}

    final = weighted_score(normalized, active_weights) if normalized else None

    profile = goal.profile
    if has_supervised_gt:
        profile = "supervised"
        label = "Candidate"
    elif not has_clean_reference or profile == "heuristic":
        profile = "heuristic"
        label = "Heuristic Candidate"
    else:
        label = "Candidate"

    return ScoreBundle(
        raw_metrics=raw,
        normalized_scores=normalized,
        requested_weights=requested,
        active_objectives=active_ids,
        active_weights=active_weights,
        final_score=final,
        candidate_label=label,
        profile=profile,
        unavailable_objectives=unavailable,
    )


def objective_vector(scores: dict[str, float], goal: GoalDefinition) -> list[float]:
    """Vector used for Pareto (already higher-is-better scores)."""
    return [float(scores.get(obj.id, float("-inf"))) for obj in goal.objectives]


def maximize_mask(goal: GoalDefinition) -> list[bool]:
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
