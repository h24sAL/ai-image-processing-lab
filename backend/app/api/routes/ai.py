"""Phase 3 AI endpoints (independent from processing engine)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.image_io import base64_to_image
from app.core.optimization.goals import get_goal
from app.schemas.models import (
    AnalyzeImageRequest,
    ExplainRequest,
    ParseGoalRequest,
    RecommendRequest,
    SuggestOptimizationRequest,
)
from app.services.ai_service import AIService

router = APIRouter(prefix="/ai", tags=["ai"])


@router.get("/status")
def ai_status() -> dict:
    service = AIService()
    return {
        "phase": 3,
        "mode": service.mode,
        "note": "AI interprets quantitative metrics; it does not decide optimality alone.",
    }


@router.post("/analyze")
def analyze_image(request: AnalyzeImageRequest) -> dict:
    try:
        image = base64_to_image(request.image_base64)
        return AIService().analyze_image(image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/parse-goal")
def parse_goal(request: ParseGoalRequest) -> dict:
    try:
        image = base64_to_image(request.image_base64) if request.image_base64 else None
        return AIService().parse_goal(request.text, image=image)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/recommend")
def recommend(request: RecommendRequest) -> dict:
    try:
        get_goal(request.goal_id)
        image = base64_to_image(request.image_base64) if request.image_base64 else None
        return AIService().recommend(
            goal_id=request.goal_id,
            evaluation_results={
                "candidates": [c.model_dump() for c in request.candidates],
                "best_by_weighted_score": request.best_by_weighted_score,
                "pareto_front": request.pareto_front,
                "weights": request.weights,
            },
            image=image,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/explain")
def explain(request: ExplainRequest) -> dict:
    try:
        get_goal(request.goal_id)
        image = base64_to_image(request.image_base64) if request.image_base64 else None
        return AIService().explain_results(
            goal_id=request.goal_id,
            evaluation_results={
                "candidates": [c.model_dump() for c in request.candidates],
                "best_by_weighted_score": request.best_by_weighted_score,
                "pareto_front": request.pareto_front,
                "weights": request.weights,
            },
            image=image,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/suggest-optimization")
def suggest_optimization(request: SuggestOptimizationRequest) -> dict:
    try:
        get_goal(request.goal_id)
        image = base64_to_image(request.image_base64)
        return AIService().suggest_optimization(
            goal_id=request.goal_id,
            image=image,
            weights=request.weights,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
