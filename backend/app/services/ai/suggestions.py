"""Suggest optimization conditions from image analysis + goal intent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from app.core.analysis.features import ImageFeatures
from app.core.optimization.goals import get_goal


@dataclass
class OptimizationSuggestion:
    goal_id: str
    strategy: str
    max_trials_per_template: int
    weights: dict[str, float]
    preferred_algorithms: list[str]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OptimizationAdvisor:
    def suggest(
        self,
        *,
        goal_id: str,
        features: ImageFeatures,
        base_weights: dict[str, float] | None = None,
    ) -> OptimizationSuggestion:
        goal = get_goal(goal_id)
        weights = dict(base_weights or goal.default_weights)
        notes: list[str] = []
        preferred: list[str] = []

        # Collect algorithms appearing in templates
        for template in goal.pipeline_templates:
            for algo in template:
                if algo not in preferred:
                    preferred.append(algo)

        strategy = "random"
        trials = 4

        if features.noise_level == "High":
            notes.append("ノイズが高いため Median / Bilateral を優先し、探索回数を増やします。")
            trials = max(trials, 6)
            strategy = "bayesian"
            for key in ("noise_reduction", "noise_control"):
                if key in weights:
                    weights[key] = weights.get(key, 0.2) + 0.1
            preferred = [a for a in ("median", "bilateral") if a in preferred] + [
                a for a in preferred if a not in {"median", "bilateral"}
            ]

        if features.contrast_level == "Low":
            notes.append("コントラストが低いため CLAHE を含む候補を厚めに探索します。")
            if "contrast" in weights:
                weights["contrast"] = weights.get("contrast", 0.2) + 0.1
            if "clahe" in preferred:
                preferred = ["clahe"] + [a for a in preferred if a != "clahe"]

        if features.edge_density_level == "Low" and goal_id == "edge_detection":
            notes.append("エッジが弱いため、平滑化を弱め・CLAHE 併用テンプレートを推奨します。")
            trials = max(trials, 6)

        if features.resolution_mp >= 4.0:
            notes.append("高解像度のため処理時間を重視するなら processing_speed 重みを上げてください。")
            strategy = "random"

        if features.sharpness_level == "Low" and "sharpness" in weights:
            weights["sharpness"] = weights.get("sharpness", 0.2) + 0.1
            notes.append("シャープネスが低いため sharpness 目標を少し強調します。")

        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items()}
        if not notes:
            notes.append("特徴は中程度です。標準の Random / Bayesian 探索で十分です。")

        return OptimizationSuggestion(
            goal_id=goal_id,
            strategy=strategy,
            max_trials_per_template=trials,
            weights=weights,
            preferred_algorithms=preferred[:8],
            notes=notes,
        )
