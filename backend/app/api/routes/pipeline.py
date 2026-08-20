"""Pipeline execution and comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.evaluation import EvaluationContext, EvaluationEngine
from app.core.image_io import (
    DEFAULT_PREVIEW_MAX_SIDE,
    base64_to_image,
    downscale_image,
    image_to_response_base64,
)
from app.core.pipeline import PipelineEngine, PipelineStep
from app.schemas.models import (
    CandidateResultSchema,
    CompareRequest,
    CompareResponse,
    EvaluationSchema,
    PipelineRunRequest,
    PipelineRunResponse,
    StepResultSchema,
)

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


def _to_steps(raw_steps) -> list[PipelineStep]:
    return [
        PipelineStep(
            algorithm_id=s.algorithm_id,
            parameters=s.parameters,
            enabled=s.enabled,
            step_id=s.step_id,
        )
        for s in raw_steps
    ]


def _serialize_steps(result) -> list[StepResultSchema]:
    serialized: list[StepResultSchema] = []
    for step in result.steps:
        serialized.append(
            StepResultSchema(
                step_id=step.step_id,
                algorithm_id=step.algorithm_id,
                parameters=step.parameters,
                enabled=step.enabled,
                elapsed_ms=step.elapsed_ms,
                image_base64=(
                    image_to_response_base64(step.image) if step.image is not None else None
                ),
                error=step.error,
            )
        )
    return serialized


@router.post("/run", response_model=PipelineRunResponse)
def run_pipeline(request: PipelineRunRequest) -> PipelineRunResponse:
    try:
        # Interactive lab contract: same cap as upload preview. Avoids multi-MB
        # PNG/JPEG JSON and Windows connection resets on full-resolution POSTs.
        image = downscale_image(
            base64_to_image(request.image_base64),
            max_side=DEFAULT_PREVIEW_MAX_SIDE,
        )
        engine = PipelineEngine()
        result = engine.execute(
            image,
            _to_steps(request.steps),
            keep_intermediates=request.keep_intermediates,
        )
    except (ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    evaluation = None
    if request.evaluate:
        eval_engine = EvaluationEngine()
        eval_result = eval_engine.evaluate_context(
            EvaluationContext(
                source_image=image,
                processed_image=result.output_image,
                processing_time_ms=result.total_elapsed_ms,
                processed_artifact=result.output_artifact,
            )
        )
        evaluation = EvaluationSchema(
            **eval_result.to_dict()
        )

    intermediates = []
    if request.keep_intermediates:
        intermediates = [image_to_response_base64(img) for img in result.intermediate_images]

    return PipelineRunResponse(
        output_base64=image_to_response_base64(result.output_image),
        total_elapsed_ms=result.total_elapsed_ms,
        steps=_serialize_steps(result),
        intermediate_base64=intermediates,
        evaluation=evaluation,
        schema_version=3,
        output_artifact=result.output_artifact.to_metadata_dict(),
    )


@router.post("/compare", response_model=CompareResponse)
def compare_pipelines(request: CompareRequest) -> CompareResponse:
    if not request.candidates:
        raise HTTPException(status_code=400, detail="At least one candidate is required")
    if len(request.candidates) > 3:
        raise HTTPException(status_code=400, detail="Phase 1 supports up to 3 candidates")

    try:
        image = downscale_image(
            base64_to_image(request.image_base64),
            max_side=DEFAULT_PREVIEW_MAX_SIDE,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    engine = PipelineEngine()
    eval_engine = EvaluationEngine()
    candidate_results: list[CandidateResultSchema] = []

    for candidate in request.candidates:
        try:
            result = engine.execute(
                image,
                _to_steps(candidate.steps),
                keep_intermediates=request.keep_intermediates,
            )
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Candidate '{candidate.name}' failed: {exc}",
            ) from exc

        evaluation = eval_engine.evaluate_context(
            EvaluationContext(
                source_image=image,
                processed_image=result.output_image,
                processing_time_ms=result.total_elapsed_ms,
            )
        )
        candidate_results.append(
            CandidateResultSchema(
                name=candidate.name,
                output_base64=image_to_response_base64(result.output_image),
                total_elapsed_ms=result.total_elapsed_ms,
                steps=_serialize_steps(result),
                evaluation=EvaluationSchema(**evaluation.to_dict()),
            )
        )

    return CompareResponse(
        original_base64=image_to_response_base64(image),
        candidates=candidate_results,
    )
