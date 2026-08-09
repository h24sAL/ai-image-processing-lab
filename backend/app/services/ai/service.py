"""AIService facade used by API routes.

Pipeline / Evaluation / Optimization engines remain independent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.analysis import ImageFeatureAnalyzer, ImageFeatures
from app.services.ai.explainer import ResultExplainer
from app.services.ai.goal_parser import GoalParser, ParsedGoal
from app.services.ai.provider import get_text_provider
from app.services.ai.recommender import Recommendation, Recommender
from app.services.ai.suggestions import OptimizationAdvisor, OptimizationSuggestion


class AIService:
    """Phase 3 AI layer: analyze / parse / recommend / explain / suggest."""

    def __init__(self) -> None:
        self.provider, self.mode = get_text_provider()
        self.feature_analyzer = ImageFeatureAnalyzer()
        self.goal_parser = GoalParser(self.provider, mode=self.mode)
        self.recommender = Recommender(self.provider, mode=self.mode)
        self.explainer = ResultExplainer(self.provider, mode=self.mode)
        self.advisor = OptimizationAdvisor()

    def analyze_image(self, image: np.ndarray) -> dict[str, Any]:
        features = self.feature_analyzer.analyze(image)
        return {
            "mode": self.mode,
            "features": features.to_dict(),
            "levels": features.levels_summary(),
            "narrative": self._analysis_narrative(features),
        }

    def parse_goal(
        self,
        text: str,
        *,
        image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        features = self.feature_analyzer.analyze(image) if image is not None else None
        parsed: ParsedGoal = self.goal_parser.parse(text, features=features)
        suggestion = None
        if features is not None:
            suggestion = self.advisor.suggest(
                goal_id=parsed.goal_id,
                features=features,
                base_weights=parsed.suggested_weights,
            ).to_dict()
        return {
            "mode": self.mode,
            "parsed": parsed.to_dict(),
            "optimization_suggestion": suggestion,
        }

    def recommend(
        self,
        *,
        goal_id: str,
        evaluation_results: dict[str, Any],
        image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        features = self.feature_analyzer.analyze(image) if image is not None else None
        candidates = evaluation_results.get("candidates") or []
        best = evaluation_results.get("best_by_weighted_score")
        rec: Recommendation = self.recommender.recommend(
            goal_id=goal_id,
            candidates=candidates,
            best_by_weighted_score=best,
            features=features,
        )
        return {"mode": self.mode, "recommendation": rec.to_dict()}

    def explain_results(
        self,
        *,
        goal_id: str,
        evaluation_results: dict[str, Any],
        image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        features = self.feature_analyzer.analyze(image) if image is not None else None
        explanation = self.explainer.explain(
            goal_id=goal_id,
            candidates=evaluation_results.get("candidates") or [],
            best_by_weighted_score=evaluation_results.get("best_by_weighted_score"),
            pareto_front=evaluation_results.get("pareto_front") or [],
            weights=evaluation_results.get("weights") or {},
            features=features,
        )
        return {"mode": self.mode, "explanation": explanation}

    def suggest_optimization(
        self,
        *,
        goal_id: str,
        image: np.ndarray,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        features = self.feature_analyzer.analyze(image)
        suggestion: OptimizationSuggestion = self.advisor.suggest(
            goal_id=goal_id,
            features=features,
            base_weights=weights,
        )
        return {
            "mode": self.mode,
            "features": features.to_dict(),
            "levels": features.levels_summary(),
            "suggestion": suggestion.to_dict(),
        }

    def build_post_optimization_bundle(
        self,
        *,
        image: np.ndarray,
        goal_id: str,
        candidates: list[dict[str, Any]],
        best_by_weighted_score: str | None,
        pareto_front: list[str],
        weights: dict[str, float],
    ) -> dict[str, Any]:
        """Run analyze + recommend + explain after quantitative optimization."""
        analysis = self.analyze_image(image)
        eval_payload = {
            "candidates": candidates,
            "best_by_weighted_score": best_by_weighted_score,
            "pareto_front": pareto_front,
            "weights": weights,
        }
        recommendation = self.recommend(
            goal_id=goal_id,
            evaluation_results=eval_payload,
            image=image,
        )["recommendation"]
        explanation = self.explain_results(
            goal_id=goal_id,
            evaluation_results=eval_payload,
            image=image,
        )["explanation"]
        suggestion = self.suggest_optimization(goal_id=goal_id, image=image, weights=weights)[
            "suggestion"
        ]
        return {
            "mode": self.mode,
            "analysis": analysis,
            "recommendation": recommendation,
            "explanation": explanation,
            "optimization_suggestion": suggestion,
        }

    @staticmethod
    def _analysis_narrative(features: ImageFeatures) -> str:
        levels = features.levels_summary()
        return (
            f"Image Analysis — Noise: {levels['noise']}, Contrast: {levels['contrast']}, "
            f"Sharpness: {levels['sharpness']}, Edge Density: {levels['edge_density']}, "
            f"Brightness: {levels['brightness']}。"
            f" 解像度 {features.width}×{features.height} "
            f"({features.resolution_mp:.2f} MP)。"
        )
