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
from app.core.pipeline_graph import (
    PipelineGraphEngine,
    PipelineGraphNode,
    PipelineGraphOutput,
)
from app.schemas.models import (
    CandidateResultSchema,
    CompareRequest,
    CompareResponse,
    EvaluationSchema,
    PipelineRunRequest,
    PipelineRunResponse,
    PipelineGraphRunRequest,
    StepResultSchema,
)

router = APIRouter(prefix="/pipeline", tags=["pipeline"])
MAX_COMPARE_PIPELINES = 8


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


@router.post("/graph/run", response_model=CompareResponse)
def run_pipeline_graph(request: PipelineGraphRunRequest) -> CompareResponse:
    """Execute a branching graph once per node and evaluate every declared output."""
    try:
        nodes = [
            PipelineGraphNode(
                node_id=node.node_id,
                parent_id=node.parent_id,
                step=_to_steps([node.step])[0],
            )
            for node in request.nodes
        ]
        outputs = [
            PipelineGraphOutput(node_id=output.node_id, name=output.name)
            for output in request.outputs
        ]
        graph_engine = PipelineGraphEngine()
        # Validate before decoding so malformed graph errors remain deterministic.
        graph_engine.validate(nodes, outputs)
        image = downscale_image(
            base64_to_image(request.image_base64),
            max_side=DEFAULT_PREVIEW_MAX_SIDE,
        )
        graph_result = graph_engine.execute(
            image,
            nodes,
            outputs,
            keep_intermediates=request.keep_intermediates,
        )
        eval_engine = EvaluationEngine()
        candidate_results: list[CandidateResultSchema] = []
        for output in graph_result.outputs:
            serialized_steps: list[StepResultSchema] = []
            for node_result in output.path_results:
                serialized_steps.extend(_serialize_steps(node_result))

            evaluation = eval_engine.evaluate_context(
                EvaluationContext(
                    source_image=image,
                    processed_image=output.leaf_result.output_image,
                    processing_time_ms=output.total_elapsed_ms,
                    processed_artifact=output.leaf_result.output_artifact,
                )
            )
            candidate_results.append(
                CandidateResultSchema(
                    name=output.name,
                    output_base64=image_to_response_base64(output.leaf_result.output_image),
                    total_elapsed_ms=output.total_elapsed_ms,
                    steps=serialized_steps,
                    evaluation=EvaluationSchema(**evaluation.to_dict()),
                )
            )
    except (ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return CompareResponse(
        original_base64=image_to_response_base64(image),
        candidates=candidate_results,
    )


@router.post("/compare", response_model=CompareResponse)
def compare_pipelines(request: CompareRequest) -> CompareResponse:
    if not request.candidates:
        raise HTTPException(status_code=400, detail="At least one candidate is required")
    if len(request.candidates) > MAX_COMPARE_PIPELINES:
        raise HTTPException(
            status_code=400,
            detail=f"Up to {MAX_COMPARE_PIPELINES} pipeline branches can be compared at once",
        )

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
