"""Pydantic models for API request/response."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ParameterDefinitionSchema(BaseModel):
    name: str
    label: str
    type: str
    default: Any
    description: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[Any] | None = None
    odd_only: bool = False


class AlgorithmSchema(BaseModel):
    id: str
    name: str
    category: str
    description: str
    parameters: list[ParameterDefinitionSchema]
    phase: int = 1
    source: str = "builtin"
    tags: list[str] = Field(default_factory=list)


class ImageInfoSchema(BaseModel):
    width: int
    height: int
    channels: int
    color_space: str
    file_size: int
    bit_depth: int


class ImageUploadResponse(BaseModel):
    image_id: str
    info: ImageInfoSchema
    preview_base64: str


class PipelineStepSchema(BaseModel):
    step_id: str | None = None
    algorithm_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class PipelineRunRequest(BaseModel):
    image_base64: str
    steps: list[PipelineStepSchema]
    keep_intermediates: bool = True
    evaluate: bool = True


class StepResultSchema(BaseModel):
    step_id: str | None = None
    algorithm_id: str
    parameters: dict[str, Any]
    enabled: bool
    elapsed_ms: float
    image_base64: str | None = None
    error: str | None = None


class EvaluationSchema(BaseModel):
    metrics: dict[str, float]
    notes: list[str] = Field(default_factory=list)


class PipelineRunResponse(BaseModel):
    output_base64: str
    total_elapsed_ms: float
    steps: list[StepResultSchema]
    intermediate_base64: list[str] = Field(default_factory=list)
    evaluation: EvaluationSchema | None = None


class CandidatePipelineSchema(BaseModel):
    name: str
    steps: list[PipelineStepSchema]


class CompareRequest(BaseModel):
    image_base64: str
    candidates: list[CandidatePipelineSchema]
    keep_intermediates: bool = False


class CandidateResultSchema(BaseModel):
    name: str
    output_base64: str
    total_elapsed_ms: float
    steps: list[StepResultSchema]
    evaluation: EvaluationSchema


class CompareResponse(BaseModel):
    original_base64: str
    candidates: list[CandidateResultSchema]


class ErrorResponse(BaseModel):
    detail: str


class BBoxSchema(BaseModel):
    x: float
    y: float
    w: float
    h: float
    label: str = "object"
    confidence: float = 1.0


class OptimizeRequest(BaseModel):
    image_base64: str
    goal_id: str
    strategy: str = "random"
    max_candidates: int = Field(default=12, ge=1, le=40)
    max_trials_per_template: int = Field(default=6, ge=1, le=40)
    weights: dict[str, float] | None = None
    seed: int = 42
    save_experiment: bool = True
    experiment_name: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    include_ai: bool = True
    natural_language_goal: str | None = None
    preview_max_side: int | None = Field(default=512, ge=64, le=4096)
    full_res_refine: bool = True
    ground_truth_mask_base64: str | None = None
    ground_truth_boxes: list[BBoxSchema] = Field(default_factory=list)
    supervised_blend: float = Field(default=0.45, ge=0.0, le=1.0)


class OptimizeCandidateSchema(BaseModel):
    name: str
    template: list[str]
    steps: list[PipelineStepSchema]
    output_base64: str
    total_elapsed_ms: float
    evaluation: EvaluationSchema
    objective_scores: dict[str, float]
    weighted_score: float
    is_pareto_optimal: bool = False
    error: str | None = None


class AIRecommendationSchema(BaseModel):
    recommended_candidate: str | None = None
    recommendation_score: float | None = None
    pipeline_summary: list[str] = Field(default_factory=list)
    reason: str = ""
    comparison_notes: list[str] = Field(default_factory=list)
    caution: str = ""
    source: str = "heuristic"


class AIExplanationSchema(BaseModel):
    summary: str
    source: str = "heuristic"
    best_pipeline: list[str] = Field(default_factory=list)
    best_score: float | None = None
    best_time_ms: float | None = None


class AIAnalysisSchema(BaseModel):
    mode: str
    features: dict[str, Any]
    levels: dict[str, str]
    narrative: str


class AIOptimizationSuggestionSchema(BaseModel):
    goal_id: str
    strategy: str
    max_trials_per_template: int
    weights: dict[str, float]
    preferred_algorithms: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class OptimizeResponse(BaseModel):
    goal_id: str
    strategy: str
    weights: dict[str, float]
    candidates: list[OptimizeCandidateSchema]
    pareto_front: list[str]
    best_by_weighted_score: str | None
    trials_evaluated: int
    trials_failed: int
    experiment_id: str | None = None
    ai_mode: str | None = None
    ai_analysis: AIAnalysisSchema | None = None
    ai_recommendation: AIRecommendationSchema | None = None
    ai_explanation: AIExplanationSchema | None = None
    ai_optimization_suggestion: AIOptimizationSuggestionSchema | None = None
    parsed_goal: dict[str, Any] | None = None
    preview_max_side: int | None = None
    full_res_refined: bool = False
    used_ground_truth: bool = False
    budget_history: list[dict[str, Any]] = Field(default_factory=list)
    search_backend: str = "precomputed"
    total_budget: int = 0
    elapsed_ms: float = 0.0


class AnalyzeImageRequest(BaseModel):
    image_base64: str


class ParseGoalRequest(BaseModel):
    text: str
    image_base64: str | None = None


class RecommendRequest(BaseModel):
    goal_id: str
    image_base64: str | None = None
    best_by_weighted_score: str | None = None
    pareto_front: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    candidates: list[OptimizeCandidateSchema]


class ExplainRequest(BaseModel):
    goal_id: str
    image_base64: str | None = None
    best_by_weighted_score: str | None = None
    pareto_front: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    candidates: list[OptimizeCandidateSchema]


class SuggestOptimizationRequest(BaseModel):
    image_base64: str
    goal_id: str
    weights: dict[str, float] | None = None


class ExperimentCreateRequest(BaseModel):
    name: str | None = None
    goal_id: str
    strategy: str
    weights: dict[str, float] = Field(default_factory=dict)
    image_base64: str
    candidates: list[OptimizeCandidateSchema]
    pareto_front: list[str] = Field(default_factory=list)
    best_by_weighted_score: str | None = None
    notes: str | None = None
    tags: list[str] = Field(default_factory=list)


class ExperimentPatchRequest(BaseModel):
    name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None


class ExperimentSummarySchema(BaseModel):
    id: str
    name: str | None = None
    goal_id: str | None = None
    strategy: str | None = None
    created_at: str | None = None
    best_by_weighted_score: str | None = None
    best_weighted_score: float | None = None
    candidate_count: int = 0
    pareto_front: list[str] = Field(default_factory=list)
    image_hash: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class GroundTruthEvaluateRequest(BaseModel):
    prediction_base64: str
    ground_truth_mask_base64: str | None = None
    ground_truth_boxes: list[BBoxSchema] = Field(default_factory=list)
    iou_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
