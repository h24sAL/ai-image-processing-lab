"""Explain optimization outcomes from quantitative metrics."""

from __future__ import annotations

from typing import Any

from app.core.analysis.features import ImageFeatures
from app.core.optimization.goals import get_goal
from app.services.ai.provider import TextProvider


class ResultExplainer:
    def __init__(self, provider: TextProvider, mode: str = "heuristic") -> None:
        self.provider = provider
        self.mode = mode

    def explain(
        self,
        *,
        goal_id: str,
        candidates: list[dict[str, Any]],
        best_by_weighted_score: str | None,
        pareto_front: list[str],
        weights: dict[str, float],
        features: ImageFeatures | None = None,
    ) -> dict[str, Any]:
        goal = get_goal(goal_id)
        ranked = sorted(
            [c for c in candidates if c.get("error") is None],
            key=lambda c: float(c.get("weighted_score", -1)),
            reverse=True,
        )
        best = None
        if ranked:
            best_name = best_by_weighted_score or ranked[0].get("name")
            best = next((c for c in ranked if c.get("name") == best_name), ranked[0])

        summary = self._heuristic_summary(
            goal_name=goal.name,
            best=best,
            ranked=ranked,
            pareto_front=pareto_front,
            weights=weights,
            features=features,
        )

        if self.mode == "llm":
            try:
                system = (
                    "Summarize optimization results in Japanese. "
                    "Do not invent a different winner than best_by_weighted_score. "
                    "Keep under 120 words."
                )
                user = {
                    "goal": goal.name,
                    "best": best,
                    "pareto_front": pareto_front,
                    "weights": weights,
                    "image_levels": features.levels_summary() if features else None,
                }
                text = self.provider.complete(system, str(user)).strip()
                if text:
                    summary = text
                    return {
                        "summary": summary,
                        "source": "llm",
                        "best_pipeline": list((best or {}).get("template") or []),
                        "best_score": (best or {}).get("weighted_score"),
                        "best_time_ms": ((best or {}).get("evaluation") or {}).get("metrics", {}).get(
                            "processing_time_ms"
                        )
                        or (best or {}).get("total_elapsed_ms"),
                    }
            except Exception:  # noqa: BLE001
                pass

        return {
            "summary": summary,
            "source": "heuristic",
            "best_pipeline": list((best or {}).get("template") or []),
            "best_score": (best or {}).get("weighted_score"),
            "best_time_ms": ((best or {}).get("evaluation") or {}).get("metrics", {}).get(
                "processing_time_ms"
            )
            or (best or {}).get("total_elapsed_ms"),
        }

    def _heuristic_summary(
        self,
        *,
        goal_name: str,
        best: dict[str, Any] | None,
        ranked: list[dict[str, Any]],
        pareto_front: list[str],
        weights: dict[str, float],
        features: ImageFeatures | None,
    ) -> str:
        if not best:
            return "最適化候補を評価できませんでした。"

        template = " → ".join(best.get("template") or [])
        score = float(best.get("weighted_score", 0.0))
        time_ms = best.get("total_elapsed_ms")
        parts = [
            f"Optimization Result（目的: {goal_name}）",
            f"Best Pipeline: {template or '(empty)'}",
            f"Score: {score:.1f}",
        ]
        if time_ms is not None:
            parts.append(f"Processing Time: {float(time_ms):.1f} ms")

        if len(ranked) >= 2:
            second = ranked[1]
            parts.append(
                f"{ranked[0].get('name')} は重み付きスコアで首位です。"
                f"{second.get('name')} は "
                f"{float(second.get('weighted_score', 0)):.1f} で、"
                "別のトレードオフ（例: 速度 vs 品質）を見る場合は Pareto Front を確認してください。"
            )

        if pareto_front:
            parts.append(f"Pareto Front: {', '.join(pareto_front)}。")

        top_weights = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:2]
        if top_weights:
            wtxt = ", ".join(f"{k}={v:.0%}" for k, v in top_weights)
            parts.append(f"重視した指標: {wtxt}。")

        if features:
            levels = features.levels_summary()
            parts.append(
                f"入力画像の傾向: noise={levels['noise']}, contrast={levels['contrast']}, "
                f"sharpness={levels['sharpness']}。"
            )

        parts.append("以上は定量評価に基づく解釈であり、AI単独の断定ではありません。")
        return " ".join(parts)
