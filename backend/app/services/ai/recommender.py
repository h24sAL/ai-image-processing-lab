"""AI recommendation layer — interprets quantitative results only.

CRITICAL: Ranking / optimality comes from EvaluationEngine scores.
AI explains why the already-ranked best candidate fits the image + goal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from app.core.analysis.features import ImageFeatures
from app.core.optimization.goals import get_goal
from app.services.ai.provider import TextProvider, try_parse_json_object


@dataclass
class Recommendation:
    recommended_candidate: str | None
    recommendation_score: float | None
    pipeline_summary: list[str]
    reason: str
    comparison_notes: list[str] = field(default_factory=list)
    caution: str = (
        "この推薦は定量評価スコアの解釈です。AI単独で最適性を決定していません。"
    )
    source: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Recommender:
    def __init__(self, provider: TextProvider, mode: str = "heuristic") -> None:
        self.provider = provider
        self.mode = mode

    def recommend(
        self,
        *,
        goal_id: str,
        candidates: list[dict[str, Any]],
        best_by_weighted_score: str | None,
        features: ImageFeatures | None = None,
    ) -> Recommendation:
        if not candidates:
            return Recommendation(
                recommended_candidate=None,
                recommendation_score=None,
                pipeline_summary=[],
                reason="評価済み候補がありません。",
                source="heuristic",
            )

        # Never let AI pick a different winner than quantitative ranking.
        ranked = sorted(
            [c for c in candidates if c.get("error") is None],
            key=lambda c: float(c.get("weighted_score", -1)),
            reverse=True,
        )
        if not ranked:
            ranked = candidates

        best_name = best_by_weighted_score or ranked[0].get("name")
        best = next((c for c in ranked if c.get("name") == best_name), ranked[0])
        heuristic = self._heuristic(goal_id, ranked, best, features)

        if self.mode != "llm":
            return heuristic

        try:
            return self._llm(goal_id, ranked, best, features, fallback=heuristic)
        except Exception:  # noqa: BLE001
            heuristic.source = "heuristic_fallback"
            return heuristic

    def _heuristic(
        self,
        goal_id: str,
        ranked: list[dict[str, Any]],
        best: dict[str, Any],
        features: ImageFeatures | None,
    ) -> Recommendation:
        goal = get_goal(goal_id)
        template = list(best.get("template") or [])
        score = float(best.get("weighted_score", 0.0))
        obj = best.get("objective_scores") or {}
        metrics = (best.get("evaluation") or {}).get("metrics") or best.get("metrics") or {}

        reasons: list[str] = []
        reasons.append(
            f"定量評価の重み付きスコアが最も高い {best.get('name')} "
            f"（score={score:.1f}）を推奨します。"
        )

        if features:
            levels = features.levels_summary()
            if levels["noise"] == "High" and any(a in template for a in ("median", "bilateral")):
                algo = "Median Filter" if "median" in template else "Bilateral Filter"
                reasons.append(
                    f"この画像はノイズ量が高い（noise={levels['noise']}）ため、"
                    f"Gaussian より {algo} が適している可能性が高いです。"
                )
            if levels["contrast"] == "Low" and "clahe" in template:
                reasons.append(
                    "コントラストが低いため、CLAHE を後段処理の前に入れることで"
                    "特徴の見えやすさが向上しています。"
                )
            if goal_id == "edge_detection" and "canny" in template:
                reasons.append(
                    f"エッジ密度レベルは {levels['edge_density']} です。"
                    "平滑化 → Canny の順がノイズ起因の偽エッジ抑制に寄与しています。"
                )

        # Highlight strongest / weakest objectives on best candidate
        if obj:
            best_obj = max(obj.items(), key=lambda kv: kv[1])
            worst_obj = min(obj.items(), key=lambda kv: kv[1])
            reasons.append(
                f"強み: {best_obj[0]}={best_obj[1]:.1f} / "
                f"改善余地: {worst_obj[0]}={worst_obj[1]:.1f}。"
            )

        comparison: list[str] = []
        for other in ranked[1:4]:
            delta = score - float(other.get("weighted_score", 0.0))
            comparison.append(
                f"{other.get('name')} は score={float(other.get('weighted_score', 0)):.1f} "
                f"（best より {delta:.1f} 低い）。"
                f" template={ ' → '.join(other.get('template') or []) }。"
            )

        if metrics.get("processing_time_ms") is not None:
            reasons.append(
                f"処理時間は {float(metrics['processing_time_ms']):.1f} ms でした。"
            )

        return Recommendation(
            recommended_candidate=str(best.get("name")),
            recommendation_score=score,
            pipeline_summary=template,
            reason=" ".join(reasons),
            comparison_notes=comparison,
            source="heuristic",
        )

    def _llm(
        self,
        goal_id: str,
        ranked: list[dict[str, Any]],
        best: dict[str, Any],
        features: ImageFeatures | None,
        *,
        fallback: Recommendation,
    ) -> Recommendation:
        system = (
            "Explain why the quantitatively best pipeline fits the goal. "
            "You MUST keep recommended_candidate equal to the provided best candidate. "
            "Return JSON: recommended_candidate, recommendation_score, reason, comparison_notes."
        )
        payload = {
            "goal_id": goal_id,
            "best_candidate": best.get("name"),
            "best_score": best.get("weighted_score"),
            "best_template": best.get("template"),
            "objective_scores": best.get("objective_scores"),
            "image_levels": features.levels_summary() if features else None,
            "others": [
                {
                    "name": c.get("name"),
                    "score": c.get("weighted_score"),
                    "template": c.get("template"),
                }
                for c in ranked[:5]
            ],
        }
        raw = self.provider.complete(system, str(payload))
        data = try_parse_json_object(raw)
        if not data:
            return fallback

        # Enforce quantitative winner
        recommended = str(best.get("name"))
        return Recommendation(
            recommended_candidate=recommended,
            recommendation_score=float(
                data.get("recommendation_score", best.get("weighted_score") or 0.0)
            ),
            pipeline_summary=list(best.get("template") or []),
            reason=str(data.get("reason") or fallback.reason),
            comparison_notes=list(data.get("comparison_notes") or fallback.comparison_notes),
            source="llm",
        )
