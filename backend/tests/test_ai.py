from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.analysis import ImageFeatureAnalyzer
from app.main import app
from app.services.ai.goal_parser import GoalParser
from app.services.ai.provider import HeuristicProvider
from app.services.ai.recommender import Recommender
from app.services.ai_service import AIService

client = TestClient(app)


def _encode_png(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_feature_analyzer_levels(sample_bgr: np.ndarray) -> None:
    features = ImageFeatureAnalyzer().analyze(sample_bgr)
    assert features.width == 64
    assert features.noise_level in {"Low", "Medium", "High"}
    assert 0.0 <= features.edge_density <= 1.0


def test_goal_parser_noise_and_edge() -> None:
    parser = GoalParser(HeuristicProvider(), mode="heuristic")
    parsed = parser.parse("写真のザラザラしたノイズを減らして、輪郭はなるべく残したい")
    assert parsed.goal_id == "noise_reduction"
    assert "edge_preservation" in parsed.suggested_weights or parsed.confidence > 0.4


def test_goal_parser_edge_detection() -> None:
    parser = GoalParser(HeuristicProvider(), mode="heuristic")
    parsed = parser.parse("画像内の物体の輪郭をできるだけ正確に抽出したい")
    assert parsed.goal_id == "edge_detection"


def test_recommender_keeps_quantitative_winner() -> None:
    rec = Recommender(HeuristicProvider(), mode="heuristic").recommend(
        goal_id="edge_detection",
        best_by_weighted_score="Candidate 2",
        candidates=[
            {
                "name": "Candidate 1",
                "template": ["grayscale", "gaussian", "canny"],
                "weighted_score": 70.0,
                "objective_scores": {"edge_accuracy": 60, "continuity": 50},
                "metrics": {"processing_time_ms": 10},
            },
            {
                "name": "Candidate 2",
                "template": ["grayscale", "median", "clahe", "canny"],
                "weighted_score": 91.0,
                "objective_scores": {"edge_accuracy": 90, "continuity": 85},
                "metrics": {"processing_time_ms": 20},
            },
        ],
    )
    assert rec.recommended_candidate == "Candidate 2"
    assert rec.recommendation_score == 91.0
    assert "定量評価" in rec.reason


def test_ai_analyze_api(sample_bgr: np.ndarray) -> None:
    response = client.post("/api/ai/analyze", json={"image_base64": _encode_png(sample_bgr)})
    assert response.status_code == 200
    body = response.json()
    assert "levels" in body
    assert "narrative" in body


def test_ai_parse_goal_api() -> None:
    response = client.post(
        "/api/ai/parse-goal",
        json={"text": "OCRしやすいように文字を読みやすくして"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["parsed"]["goal_id"] == "ocr_preprocess"


def test_optimize_includes_ai_bundle(sample_bgr: np.ndarray) -> None:
    payload = {
        "image_base64": _encode_png(sample_bgr),
        "goal_id": "edge_detection",
        "strategy": "random",
        "max_candidates": 3,
        "max_trials_per_template": 1,
        "seed": 2,
        "save_experiment": False,
        "include_ai": True,
        "natural_language_goal": "輪郭を正確に抜きたい",
    }
    response = client.post("/api/optimize/run", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["ai_recommendation"]["recommended_candidate"] == body["best_by_weighted_score"]
    assert body["ai_explanation"]["summary"]
    assert body["ai_analysis"]["levels"]
    assert body["parsed_goal"]["goal_id"] == "edge_detection"


def test_ai_service_mode_default() -> None:
    service = AIService()
    assert service.mode in {"heuristic", "llm"}
