"""Optimization endpoints with preview-scale search, GT, and SSE progress."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any, Callable

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.core.image_io import base64_to_image, image_to_base64_png
from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal
from app.core.optimization.progress import ProgressEvent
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
    evaluation_payload = record.evaluation_result or {
        "metrics": record.metrics,
        "notes": record.notes,
    }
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
        evaluation=EvaluationSchema(**evaluation_payload),
        objective_scores=record.objective_scores,
        weighted_score=record.weighted_score,
        is_pareto_optimal=record.is_pareto_optimal,
        error=record.error,
        candidate_label=getattr(record, "candidate_label", "Heuristic Candidate"),
        scoring=getattr(record, "scoring", {}) or {},
    )


def _prepare_request(request: OptimizeRequest) -> tuple[Any, str, dict | None, str, int, Any, Any]:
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

    return image, goal_id, weights, strategy, max_trials, parsed_goal, gt_mask


def _build_response(
    request: OptimizeRequest,
    *,
    image,
    result,
    parsed_goal,
    gt_mask,
) -> OptimizeResponse:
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
                "budget_history": result.budget_history,
                "search_backend": result.search_backend,
                "goal_schema_version": 2,
                "metric_schema_version": 2,
                "experiment_schema_version": 2,
                "tags": request.tags,
                "notes": request.notes or "",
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
        budget_history=result.budget_history,
        search_backend=result.search_backend,
        total_budget=result.total_budget,
        elapsed_ms=result.elapsed_ms,
    )


def _run_optimize(
    request: OptimizeRequest,
    *,
    progress_callback: Callable[[ProgressEvent], None] | None = None,
) -> OptimizeResponse:
    image, goal_id, weights, strategy, max_trials, parsed_goal, gt_mask = _prepare_request(
        request
    )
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
            progress_callback=progress_callback,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _build_response(
        request,
        image=image,
        result=result,
        parsed_goal=parsed_goal,
        gt_mask=gt_mask,
    )


@router.post("/run", response_model=OptimizeResponse)
def run_optimization(request: OptimizeRequest) -> OptimizeResponse:
    return _run_optimize(request)


@router.post("/run/stream")
def run_optimization_stream(request: OptimizeRequest) -> StreamingResponse:
    """SSE stream: progress events, then a final `result` event."""
    event_q: queue.Queue[tuple[str, Any]] = queue.Queue()

    def worker() -> None:
        try:

            def on_progress(event: ProgressEvent) -> None:
                event_q.put(("progress", event.to_dict()))

            response = _run_optimize(request, progress_callback=on_progress)
            event_q.put(("result", response.model_dump()))
        except HTTPException as exc:
            event_q.put(("error", {"detail": exc.detail, "status_code": exc.status_code}))
        except Exception as exc:  # noqa: BLE001
            event_q.put(("error", {"detail": str(exc), "status_code": 500}))
        finally:
            event_q.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()

    def generate():
        while True:
            kind, payload = event_q.get()
            if kind == "done":
                break
            body = json.dumps(payload, ensure_ascii=False, default=str)
            yield f"event: {kind}\ndata: {body}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
