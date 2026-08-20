"""Pydantic models for API request/response."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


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
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_details: dict[str, dict[str, Any]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    schema_version: int = 3
    context_metadata: dict[str, Any] = Field(default_factory=dict)
    scoring: dict[str, Any] = Field(default_factory=dict)


class PipelineRunResponse(BaseModel):
    output_base64: str
    total_elapsed_ms: float
    steps: list[StepResultSchema]
    intermediate_base64: list[str] = Field(default_factory=list)
    evaluation: EvaluationSchema | None = None
    schema_version: int = 3
    output_artifact: dict[str, Any] | None = None


class CandidatePipelineSchema(BaseModel):
    name: str
    steps: list[PipelineStepSchema]


class CompareRequest(BaseModel):
    image_base64: str
    candidates: list[CandidatePipelineSchema]
    keep_intermediates: bool = False


class PipelineGraphNodeSchema(BaseModel):
    node_id: str
    parent_id: str | None = None
    step: PipelineStepSchema


class PipelineGraphOutputSchema(BaseModel):
    node_id: str
    name: str


class PipelineGraphRunRequest(BaseModel):
    image_base64: str
    nodes: list[PipelineGraphNodeSchema]
    outputs: list[PipelineGraphOutputSchema]
    keep_intermediates: bool = True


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
    candidate_label: str = "Heuristic Candidate"
    scoring: dict[str, Any] = Field(default_factory=dict)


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


class DatasetItemSchema(BaseModel):
    id: str | None = None
    image_base64: str
    ground_truth_mask_base64: str | None = None
    ground_truth_boxes: list[BBoxSchema] = Field(default_factory=list)
    group_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetCreateRequest(BaseModel):
    name: str
    description: str = ""
    items: list[DatasetItemSchema]
    tags: list[str] = Field(default_factory=list)
    annotation_version: str = "1"


class DatasetItemSummarySchema(BaseModel):
    id: str
    image_hash: str
    ground_truth_mask_hash: str | None = None
    ground_truth_boxes: list[BBoxSchema] = Field(default_factory=list)
    group_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetSummarySchema(BaseModel):
    id: str
    name: str
    description: str = ""
    created_at: str | None = None
    version: str
    dataset_hash: str
    image_count: int
    annotation_version: str = "1"
    tags: list[str] = Field(default_factory=list)
    group_count: int = 0


class DatasetDetailSchema(DatasetSummarySchema):
    items: list[DatasetItemSummarySchema] = Field(default_factory=list)


class SplitPolicySchema(BaseModel):
    search_ratio: float = Field(default=0.6, ge=0.0, le=1.0)
    validation_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    seed: int = 42
    group_by: str = "group_id"


class SplitPreviewSchema(BaseModel):
    dataset_id: str
    policy: SplitPolicySchema
    assignments: dict[str, str] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    group_leakage: bool = False


class StudyCreateRequest(BaseModel):
    name: str
    dataset_id: str
    goal_id: str
    strategy: str = "random"
    metrics: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=lambda: [42])
    optimizer_seeds: list[int] | None = None
    split_seed: int | None = None
    split_policy: SplitPolicySchema = Field(default_factory=SplitPolicySchema)
    max_candidates: int = Field(default=6, ge=1, le=40)
    max_trials_per_template: int = Field(default=3, ge=1, le=40)
    preview_max_side: int | None = None
    full_res_refine: bool = True
    profile: str = "research_exact"
    notes: str = ""
    tags: list[str] = Field(default_factory=list)
    evaluation_config: dict[str, Any] = Field(default_factory=dict)
    evaluation_domain: str | None = None

    @model_validator(mode="after")
    def _check_preview_max_side(self) -> "StudyCreateRequest":
        if self.preview_max_side is not None and not (64 <= self.preview_max_side <= 4096):
            raise ValueError("preview_max_side must be between 64 and 4096")
        return self


class StudyPatchRequest(BaseModel):
    name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None
    weights: dict[str, float] | None = None
    metrics: list[str] | None = None
    strategy: str | None = None
    max_candidates: int | None = None
    max_trials_per_template: int | None = None
    evaluation_config: dict[str, Any] | None = None
    evaluation_domain: str | None = None
    allow_research_from_test: bool | None = None
    status: str | None = None
    profile: str | None = None
    preview_max_side: int | None = None
    split_policy: SplitPolicySchema | None = None
    seeds: list[int] | None = None
    optimizer_seeds: list[int] | None = None
    split_seed: int | None = None


class StudySummarySchema(BaseModel):
    id: str
    name: str
    dataset_id: str
    goal_id: str
    strategy: str
    created_at: str | None = None
    status: str = "draft"
    lifecycle_state: str = "DRAFT"
    profile: str = "research_exact"
    version: int = 1
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    run_count: int = 0
    lock_test_results: bool = False
    test_evaluated: bool = False
    evaluation_domain: str | None = None


class StudyDetailSchema(StudySummarySchema):
    metrics: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=list)
    optimizer_seeds: list[int] | None = None
    split_seed: int | None = None
    split_policy: SplitPolicySchema = Field(default_factory=SplitPolicySchema)
    max_candidates: int = 6
    max_trials_per_template: int = 3
    preview_max_side: int | None = None
    full_res_refine: bool = True
    evaluation_config: dict[str, Any] = Field(default_factory=dict)


class StudyRunRequestSchema(BaseModel):
    rerun_from_manifest: str | None = None
    force_research_from_test: bool = False


class DependencyVersionSchema(BaseModel):
    python: str
    opencv: str
    numpy: str
    scikit_image: str
    scipy: str | None = None


class EnvironmentSchema(BaseModel):
    os: str
    cpu_count: int
    thread_count: int


class RunManifestSchema(BaseModel):
    git_commit: str | None = None
    git_dirty: bool = False
    dependency_lock_hash: str | None = None
    dependencies: DependencyVersionSchema
    environment: EnvironmentSchema
    random_seed: int
    dataset_id: str
    dataset_hash: str
    dataset_version: str
    annotation_version: str
    goal_id: str
    goal_schema_version: int = 2
    metric_schema_version: int = 2
    split_policy: SplitPolicySchema
    selected_pipeline: list[PipelineStepSchema] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)


class RunRecordSchema(BaseModel):
    image_id: str
    split: str
    weighted_score: float | None = None
    total_elapsed_ms: float | None = None
    evaluation: EvaluationSchema = Field(default_factory=EvaluationSchema)
    selected: bool = True


class StudyAggregateMetricSchema(BaseModel):
    mean: float | None = None
    median: float | None = None
    sd: float | None = None
    iqr: float | None = None
    ci95_low: float | None = None
    ci95_high: float | None = None
    failures: int = 0
    mean_rank: float | None = None
    mean_time_ms: float | None = None
    count: int = 0


class StudyAggregateSchema(BaseModel):
    split: str
    metrics: dict[str, StudyAggregateMetricSchema] = Field(default_factory=dict)


class RunSummarySchema(BaseModel):
    id: str
    study_id: str
    created_at: str | None = None
    status: str = "completed"
    seed: int
    selected_pipeline_label: str = ""
    record_count: int = 0


class RunDetailSchema(RunSummarySchema):
    manifest: RunManifestSchema
    raw_records: list[RunRecordSchema] = Field(default_factory=list)
    split_aggregates: list[StudyAggregateSchema] = Field(default_factory=list)
    candidate_summary: list[dict[str, Any]] = Field(default_factory=list)


class PairedComparisonSchema(BaseModel):
    metric: str
    split: str
    test: str
    p_value: float | None = None
    corrected_p_value: float | None = None
    effect_size: float | None = None
    ci95_low: float | None = None
    ci95_high: float | None = None
    n_pairs: int = 0


class StudyComparisonRequest(BaseModel):
    left_run_id: str
    right_run_id: str
    metrics: list[str] = Field(default_factory=list)
    split: str = "test"
    test: str = "wilcoxon"


class StudyComparisonResponse(BaseModel):
    comparisons: list[PairedComparisonSchema] = Field(default_factory=list)


class ExportRequestSchema(BaseModel):
    format: str = "json"
