"""Optimization endpoints with preview-scale search and ground truth."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.image_io import base64_to_image, image_to_base64_png
from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal
from app.schemas.models import (
    AIAnalysisSchema,
    AIExplanationSchema,
    AIOptimizationSuggestionSchema,
    AIRecommendationSchema,
    EvaluationSchema,
    OptimizeCandidateSchema,
    OptimizeRequest,
    OptimizeResponse,
    PipelineStepSchema,
)
from app.services.ai_service import AIService
from app.services.experiment_store import ExperimentStore

router = APIRouter(prefix="/optimize", tags=["optimize"])


def _serialize_candidate(record) -> OptimizeCandidateSchema:
    return OptimizeCandidateSchema(
        name=record.name,
        template=record.template,
        steps=[
            PipelineStepSchema(
                step_id=s.step_id,
                algorithm_id=s.algorithm_id,
                parameters=s.parameters,
                enabled=s.enabled,
            )
            for s in record.steps
        ],
        output_base64=image_to_base64_png(record.output_image),
        total_elapsed_ms=record.total_elapsed_ms,
        evaluation=EvaluationSchema(metrics=record.metrics, notes=record.notes),
        objective_scores=record.objective_scores,
        weighted_score=record.weighted_score,
        is_pareto_optimal=record.is_pareto_optimal,
        error=record.error,
    )


@router.post("/run", response_model=OptimizeResponse)
def run_optimization(request: OptimizeRequest) -> OptimizeResponse:
    goal_id = request.goal_id
    weights = request.weights
    strategy = request.strategy
    max_trials = request.max_trials_per_template
    parsed_goal = None

    try:
        image = base64_to_image(request.image_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gt_mask = None
    if request.ground_truth_mask_base64:
        try:
            gt_mask = base64_to_image(request.ground_truth_mask_base64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid GT mask: {exc}") from exc

    if request.natural_language_goal:
        try:
            parsed = AIService().parse_goal(request.natural_language_goal, image=image)
            parsed_goal = parsed.get("parsed")
            goal_id = parsed_goal["goal_id"]
            if weights is None:
                weights = parsed_goal.get("suggested_weights")
            if request.strategy == "random" and parsed_goal.get("suggested_strategy"):
                strategy = parsed_goal["suggested_strategy"]
            suggestion = parsed.get("optimization_suggestion")
            if suggestion and request.max_trials_per_template == 6:
                max_trials = int(suggestion.get("max_trials_per_template", max_trials))
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        get_goal(goal_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        engine = OptimizationEngine()
        result = engine.optimize(
            image,
            goal_id,
            strategy=strategy,
            max_candidates=request.max_candidates,
            max_trials_per_template=max_trials,
            weights=weights,
            seed=request.seed,
            preview_max_side=request.preview_max_side,
            full_res_refine=request.full_res_refine,
            ground_truth_mask=gt_mask,
            ground_truth_boxes=[b.model_dump() for b in request.ground_truth_boxes],
            supervised_blend=request.supervised_blend,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    candidates = [_serialize_candidate(c) for c in result.candidates]
    used_gt = bool(gt_mask or request.ground_truth_boxes)

    ai_mode = None
    ai_analysis = None
    ai_recommendation = None
    ai_explanation = None
    ai_suggestion = None

    if request.include_ai:
        bundle = AIService().build_post_optimization_bundle(
            image=image,
            goal_id=result.goal_id,
            candidates=[c.model_dump() for c in candidates],
            best_by_weighted_score=result.best_by_weighted_score,
            pareto_front=result.pareto_front,
            weights=result.weights,
        )
        ai_mode = bundle["mode"]
        ai_analysis = AIAnalysisSchema(**bundle["analysis"])
        ai_recommendation = AIRecommendationSchema(**bundle["recommendation"])
        ai_explanation = AIExplanationSchema(**bundle["explanation"])
        ai_suggestion = AIOptimizationSuggestionSchema(**bundle["optimization_suggestion"])

    experiment_id = None
    if request.save_experiment:
        store = ExperimentStore()
        best_score = None
        if result.best_by_weighted_score:
            best = next(
                (c for c in candidates if c.name == result.best_by_weighted_score),
                None,
            )
            best_score = best.weighted_score if best else None
        saved = store.create(
            {
                "name": request.experiment_name
                or f"{result.goal_id}:{result.strategy}",
                "goal_id": result.goal_id,
                "strategy": result.strategy,
                "weights": result.weights,
                "image_base64": request.image_base64,
                "candidates": [c.model_dump() for c in candidates],
                "pareto_front": result.pareto_front,
                "best_by_weighted_score": result.best_by_weighted_score,
                "best_weighted_score": best_score,
                "trials_evaluated": result.trials_evaluated,
                "trials_failed": result.trials_failed,
                "seed": request.seed,
                "natural_language_goal": request.natural_language_goal,
                "parsed_goal": parsed_goal,
                "ai_recommendation": ai_recommendation.model_dump() if ai_recommendation else None,
                "ai_explanation": ai_explanation.model_dump() if ai_explanation else None,
                "preview_max_side": result.preview_max_side,
                "full_res_refined": result.full_res_refined,
                "used_ground_truth": used_gt,
            }
        )
        experiment_id = saved["id"]

    return OptimizeResponse(
        goal_id=result.goal_id,
        strategy=result.strategy,
        weights=result.weights,
        candidates=candidates,
        pareto_front=result.pareto_front,
        best_by_weighted_score=result.best_by_weighted_score,
        trials_evaluated=result.trials_evaluated,
        trials_failed=result.trials_failed,
        experiment_id=experiment_id,
        ai_mode=ai_mode,
        ai_analysis=ai_analysis,
        ai_recommendation=ai_recommendation,
        ai_explanation=ai_explanation,
        ai_optimization_suggestion=ai_suggestion,
        parsed_goal=parsed_goal,
        preview_max_side=result.preview_max_side,
        full_res_refined=result.full_res_refined,
        used_ground_truth=used_gt,
    )
