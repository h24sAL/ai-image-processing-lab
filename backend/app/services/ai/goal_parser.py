"""Natural-language goal parsing into structured optimization intents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from app.core.analysis.features import ImageFeatures
from app.core.optimization.goals import get_goal, list_goals
from app.services.ai.provider import TextProvider, try_parse_json_object


@dataclass
class ParsedGoal:
    goal_id: str
    confidence: float
    interpreted_goal: str
    important_metrics: list[str]
    suggested_algorithms: list[str]
    suggested_weights: dict[str, float]
    suggested_strategy: str
    rationale: str
    matched_keywords: list[str] = field(default_factory=list)
    source: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Keyword rules: (goal_id, keywords, bonus algorithms)
_GOAL_RULES: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    (
        "noise_reduction",
        ("ノイズ", "ざらざら", "ざらつき", "noise", "denoise", "salt", "pepper", "粒状"),
        ("median", "bilateral", "gaussian"),
    ),
    (
        "edge_detection",
        ("エッジ", "輪郭", "轮廓", "contour", "canny", "edge", "境界", "アウトライン"),
        ("gaussian", "median", "clahe", "canny", "sobel"),
    ),
    (
        "binarization",
        ("二値", "バイナリ", "threshold", "otsu", "白黒", "binary"),
        ("gaussian", "median", "clahe", "otsu"),
    ),
    (
        "contrast_enhancement",
        ("コントラスト", "contrast", "くっきり", "鮮明", "はっきり", "諧調", "ヒストグラム", "平坦化", "equaliz"),
        ("clahe", "histogram_equalization", "bilateral"),
    ),
    (
        "image_quality",
        ("画質", "きれい", "綺麗", "quality", "改善", "補正"),
        ("bilateral", "clahe", "median"),
    ),
    (
        "ocr_preprocess",
        ("ocr", "文字", "テキスト", "読み取", "帳票", "document"),
        ("median", "clahe", "otsu"),
    ),
    (
        "object_detection_preprocess",
        ("物体", "検出", "object", "detection", "見つけ", "背景"),
        ("bilateral", "clahe", "canny"),
    ),
    (
        "segmentation_preprocess",
        ("セグメン前処理", "segmentation preprocess"),
        ("clahe", "bilateral", "gaussian", "otsu"),
    ),
    (
        "segmentation",
        ("セグメン", "segmentation", "領域分割", "watershed", "kmeans"),
        ("kmeans_segmentation", "watershed_segmentation", "nlm_denoise"),
    ),
    (
        "ai_denoise",
        ("aiノイズ", "nlm", "denoise ai", "高度なノイズ", "non-local"),
        ("nlm_denoise", "bilateral", "median"),
    ),
    (
        "defect_detection",
        ("傷", "亀裂", "異物", "欠陥", "defect", "scratch", "crack", "検査"),
        ("nlm_denoise", "clahe", "contour_detection", "canny", "morph_tophat"),
    ),
    (
        "vessel_extraction",
        ("血管", "vessel", "網膜", "眼底", "fundus", "angiograph", "管状", "frangi", "モルフォ", "morpholog"),
        ("clahe", "frangi_vessel", "vessel_enhance", "morph_tophat", "otsu"),
    ),
]


class GoalParser:
    def __init__(self, provider: TextProvider, mode: str = "heuristic") -> None:
        self.provider = provider
        self.mode = mode

    def parse(
        self,
        text: str,
        *,
        features: ImageFeatures | None = None,
    ) -> ParsedGoal:
        text = (text or "").strip()
        if not text:
            raise ValueError("Goal text is empty")

        heuristic = self._parse_heuristic(text, features=features)
        if self.mode != "llm":
            return heuristic

        try:
            llm_result = self._parse_llm(text, features=features, fallback=heuristic)
            return llm_result
        except Exception:  # noqa: BLE001 - fall back to deterministic parser
            heuristic.source = "heuristic_fallback"
            heuristic.rationale += "（LLM解析に失敗したためルールベース結果を使用）"
            return heuristic

    def _parse_heuristic(
        self,
        text: str,
        *,
        features: ImageFeatures | None,
    ) -> ParsedGoal:
        lowered = text.lower()
        scores: dict[str, float] = {}
        matched: dict[str, list[str]] = {}
        algos: dict[str, list[str]] = {}

        for goal_id, keywords, algorithms in _GOAL_RULES:
            hits = [kw for kw in keywords if kw.lower() in lowered]
            if hits:
                scores[goal_id] = float(len(hits))
                matched[goal_id] = hits
                algos[goal_id] = list(algorithms)

        # Soft multi-intent: noise + edge keep
        if any(k in lowered for k in ("ノイズ", "noise", "ざら")) and any(
            k in lowered for k in ("エッジ", "輪郭", "edge", "残")
        ):
            scores["noise_reduction"] = scores.get("noise_reduction", 0) + 2.0
            matched.setdefault("noise_reduction", []).extend(["noise+edge"])
            algos["noise_reduction"] = ["median", "bilateral", "gaussian"]

        if not scores:
            # Feature-informed default
            if features and features.noise_level == "High":
                goal_id = "noise_reduction"
            elif features and features.contrast_level == "Low":
                goal_id = "contrast_enhancement"
            else:
                goal_id = "image_quality"
            scores[goal_id] = 0.5
            matched[goal_id] = []
            algos[goal_id] = list(get_goal(goal_id).pipeline_templates[0])

        goal_id = max(scores, key=scores.get)
        goal = get_goal(goal_id)
        weights = dict(goal.default_weights)

        # Adjust weights from language cues / features
        if any(k in lowered for k in ("高速", "速さ", "速い", "realtime", "fps", "速度")):
            if "processing_speed" in weights:
                weights["processing_speed"] = max(weights.values()) + 0.15
            strategy = "random"
        else:
            strategy = "bayesian" if scores[goal_id] >= 2 else "random"

        if any(k in lowered for k in ("残", "保持", "preserve", "keep")):
            if "edge_preservation" in weights:
                weights["edge_preservation"] = weights.get("edge_preservation", 0.2) + 0.15
            if "noise_control" in weights:
                weights["noise_control"] = max(0.05, weights.get("noise_control", 0.2) - 0.05)

        if features:
            if features.noise_level == "High" and "noise_reduction" in weights:
                weights["noise_reduction"] = weights.get("noise_reduction", 0.3) + 0.1
            if features.contrast_level == "Low" and "contrast" in weights:
                weights["contrast"] = weights.get("contrast", 0.3) + 0.1

        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items()}

        max_score = max(scores.values())
        confidence = min(0.95, 0.45 + 0.15 * max_score)

        important = [o.label for o in goal.objectives[:3]]
        suggested = algos.get(goal_id, [])
        rationale = f"自然言語から目的『{goal.name}』と解釈しました。"
        if matched.get(goal_id):
            rationale += f" キーワード: {', '.join(matched[goal_id][:6])}。"
        if features:
            levels = features.levels_summary()
            rationale += (
                f" 画像特徴: noise={levels['noise']}, contrast={levels['contrast']}, "
                f"edges={levels['edge_density']} を条件提案に反映しています。"
            )
        rationale += " 最終的な最適性は定量評価スコアで決定します。"

        return ParsedGoal(
            goal_id=goal_id,
            confidence=confidence,
            interpreted_goal=goal.name,
            important_metrics=important,
            suggested_algorithms=suggested,
            suggested_weights=weights,
            suggested_strategy=strategy,
            rationale=rationale,
            matched_keywords=matched.get(goal_id, []),
            source="heuristic",
        )

    def _parse_llm(
        self,
        text: str,
        *,
        features: ImageFeatures | None,
        fallback: ParsedGoal,
    ) -> ParsedGoal:
        catalog = [
            {"id": g.id, "name": g.name, "description": g.description}
            for g in list_goals()
        ]
        system = (
            "You map a user's Japanese/English image-processing goal to one catalog goal_id. "
            "Return JSON only with keys: goal_id, confidence, interpreted_goal, "
            "important_metrics, suggested_algorithms, suggested_strategy, rationale. "
            "Do not claim a pipeline is optimal; quantitative evaluation decides optimality."
        )
        user = {
            "text": text,
            "goal_catalog": catalog,
            "image_levels": features.levels_summary() if features else None,
            "fallback_goal_id": fallback.goal_id,
        }
        raw = self.provider.complete(system, str(user))
        data = try_parse_json_object(raw)
        if not data or "goal_id" not in data:
            return fallback

        goal_id = str(data["goal_id"])
        try:
            goal = get_goal(goal_id)
        except KeyError:
            return fallback

        weights = dict(goal.default_weights)
        strategy = str(data.get("suggested_strategy") or fallback.suggested_strategy)
        if strategy not in {"grid", "random", "bayesian"}:
            strategy = fallback.suggested_strategy

        return ParsedGoal(
            goal_id=goal_id,
            confidence=float(data.get("confidence", fallback.confidence)),
            interpreted_goal=str(data.get("interpreted_goal") or goal.name),
            important_metrics=list(data.get("important_metrics") or fallback.important_metrics),
            suggested_algorithms=list(
                data.get("suggested_algorithms") or fallback.suggested_algorithms
            ),
            suggested_weights=weights,
            suggested_strategy=strategy,
            rationale=str(data.get("rationale") or fallback.rationale),
            matched_keywords=fallback.matched_keywords,
            source="llm",
        )
