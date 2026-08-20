export type ParameterType = "int" | "float" | "select" | "bool";

export interface ParameterDefinition {
  name: string;
  label: string;
  type: ParameterType;
  default: unknown;
  description?: string;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  options?: unknown[] | null;
  odd_only?: boolean;
}

export interface Algorithm {
  id: string;
  name: string;
  category: string;
  description: string;
  parameters: ParameterDefinition[];
  phase?: number;
  source?: string;
  tags?: string[];
}

export interface ImageInfo {
  width: number;
  height: number;
  channels: number;
  color_space: string;
  file_size: number;
  bit_depth: number;
}

export interface PipelineStep {
  step_id?: string;
  algorithm_id: string;
  parameters: Record<string, unknown>;
  enabled: boolean;
}

export interface PipelineGraphNode extends PipelineStep {
  id: string;
  parent_id: string | null;
  output_name?: string;
}

export interface PipelineGraph {
  nodes: PipelineGraphNode[];
}

export interface PipelineGraphOutput {
  id: string;
  nodeId: string;
  name: string;
  steps: PipelineStep[];
}

export interface EvaluationResult {
  metrics: Record<string, number>;
  metric_details?: Record<string, MetricDetail>;
  notes: string[];
  schema_version?: number;
  context_metadata?: Record<string, unknown>;
}

export interface MetricDetail {
  id: string;
  label: string;
  kind: "full_reference" | "no_reference" | "supervised" | "diagnostic" | "performance";
  direction: "maximize" | "minimize" | "target";
  value: number | null;
  status: "ok" | "unavailable" | "error";
  unit?: string;
  nominal_range?: [number | null, number | null] | number[] | null;
  required_references?: string[];
  valid_goals?: string[];
  implementation_version?: number;
  note?: string;
  legacy_aliases?: string[];
}

export interface StepResult {
  step_id: string | null;
  algorithm_id: string;
  parameters: Record<string, unknown>;
  enabled: boolean;
  elapsed_ms: number;
  image_base64: string | null;
  error: string | null;
}

export interface PipelineRunResponse {
  output_base64: string;
  total_elapsed_ms: number;
  steps: StepResult[];
  intermediate_base64: string[];
  evaluation: EvaluationResult | null;
}

export interface CandidateResult {
  name: string;
  output_base64: string;
  total_elapsed_ms: number;
  steps: StepResult[];
  evaluation: EvaluationResult;
}

export interface CompareResponse {
  original_base64: string;
  candidates: CandidateResult[];
}

export interface CandidateDraft {
  name: string;
  steps: PipelineStep[];
}

export interface GoalObjective {
  id: string;
  label: string;
  metric: string;
  direction: "maximize" | "minimize";
}

export type EvaluationDomain =
  | "image_quality"
  | "denoising"
  | "edge"
  | "binary_mask"
  | "segmentation"
  | "detection"
  | "ocr"
  | "vessel";

export const EVALUATION_DOMAINS: EvaluationDomain[] = [
  "image_quality",
  "denoising",
  "edge",
  "binary_mask",
  "segmentation",
  "detection",
  "ocr",
  "vessel",
];

export interface GoalDefinition {
  id: string;
  name: string;
  category: string;
  description: string;
  metrics: string[];
  objectives: GoalObjective[];
  default_weights: Record<string, number>;
  pipeline_templates: string[][];
  schema_version?: number;
  profile?: string;
  evaluation_domain?: EvaluationDomain | string;
  objective_aliases?: Record<string, string>;
}

export interface OptimizeCandidate {
  name: string;
  template: string[];
  steps: PipelineStep[];
  output_base64?: string | null;
  output_hash?: string | null;
  total_elapsed_ms: number;
  evaluation: EvaluationResult;
  objective_scores: Record<string, number>;
  weighted_score: number;
  is_pareto_optimal: boolean;
  error?: string | null;
  candidate_label?: string;
  scoring?: Record<string, unknown>;
}

export interface AIAnalysis {
  mode: string;
  features: Record<string, number | string>;
  levels: Record<string, string>;
  narrative: string;
}

export interface AIRecommendation {
  recommended_candidate: string | null;
  recommendation_score: number | null;
  pipeline_summary: string[];
  reason: string;
  comparison_notes: string[];
  caution: string;
  source: string;
}

export interface AIExplanation {
  summary: string;
  source: string;
  best_pipeline: string[];
  best_score?: number | null;
  best_time_ms?: number | null;
}

export interface AIOptimizationSuggestion {
  goal_id: string;
  strategy: string;
  max_trials_per_template: number;
  weights: Record<string, number>;
  preferred_algorithms: string[];
  notes: string[];
}

export interface ParsedGoal {
  goal_id: string;
  confidence: number;
  interpreted_goal: string;
  important_metrics: string[];
  suggested_algorithms: string[];
  suggested_weights: Record<string, number>;
  suggested_strategy: string;
  rationale: string;
  matched_keywords: string[];
  source: string;
}

export interface OptimizeProgressEvent {
  event: string;
  trial: number;
  total_trials: number;
  elapsed_ms: number;
  best_score?: number | null;
  best_name?: string | null;
  current_name?: string | null;
  current_score?: number | null;
  current_template?: string[];
  failed?: number;
  message?: string;
  budget_history?: BudgetPoint[];
}

export interface BudgetPoint {
  trial: number;
  score: number;
  best_score?: number | null;
  elapsed_ms: number;
  name?: string;
  template?: string[];
}

export interface OptimizeResponse {
  goal_id: string;
  strategy: string;
  weights: Record<string, number>;
  candidates: OptimizeCandidate[];
  pareto_front: string[];
  best_by_weighted_score: string | null;
  trials_evaluated: number;
  trials_failed: number;
  experiment_id: string | null;
  ai_mode?: string | null;
  ai_analysis?: AIAnalysis | null;
  ai_recommendation?: AIRecommendation | null;
  ai_explanation?: AIExplanation | null;
  ai_optimization_suggestion?: AIOptimizationSuggestion | null;
  parsed_goal?: ParsedGoal | null;
  preview_max_side?: number | null;
  full_res_refined?: boolean;
  used_ground_truth?: boolean;
  budget_history?: BudgetPoint[];
  search_backend?: string;
  total_budget?: number;
  elapsed_ms?: number;
}

export interface ParseGoalResponse {
  mode: string;
  parsed: ParsedGoal;
  optimization_suggestion?: AIOptimizationSuggestion | null;
}

export interface ExperimentSummary {
  id: string;
  name?: string | null;
  goal_id?: string | null;
  strategy?: string | null;
  created_at?: string | null;
  best_by_weighted_score?: string | null;
  best_weighted_score?: number | null;
  candidate_count: number;
  pareto_front: string[];
  image_hash?: string | null;
  tags?: string[];
  notes?: string;
}

export interface HistoryDashboard {
  experiment_count: number;
  score_over_time: {
    id?: string;
    name?: string | null;
    created_at?: string | null;
    goal_id?: string | null;
    strategy?: string | null;
    score: number;
    tags?: string[];
  }[];
  by_goal: { key: string; count: number; mean_score: number; max_score: number }[];
  by_tag: { key: string; count: number; mean_score: number; max_score: number }[];
  by_strategy: { key: string; count: number; mean_score: number; max_score: number }[];
  param_sensitivity: {
    parameter: string;
    spread: number;
    values: { value: string; count: number; mean_score: number }[];
  }[];
  recent: ExperimentSummary[];
}

export interface ExperimentDiff {
  left: ExperimentSummary;
  right: ExperimentSummary;
  score_delta: {
    left?: number | null;
    right?: number | null;
    delta?: number | null;
  };
  metric_delta: Record<
    string,
    { left?: number | null; right?: number | null; delta?: number | null }
  >;
  same_goal: boolean;
  same_input_image: boolean;
}

export interface ExperimentDetail extends ExperimentSummary {
  image_base64?: string;
  weights?: Record<string, number>;
  candidates: OptimizeCandidate[];
  budget_history?: BudgetPoint[];
}

export interface DatasetItemSummary {
  id: string;
  image_hash: string;
  ground_truth_mask_hash?: string | null;
  ground_truth_boxes: { x: number; y: number; w: number; h: number; label?: string; confidence?: number }[];
  group_id?: string | null;
  metadata: Record<string, unknown>;
}

export interface DatasetSummary {
  id: string;
  name: string;
  description: string;
  created_at?: string | null;
  version: string;
  dataset_hash: string;
  image_count: number;
  annotation_version: string;
  tags: string[];
  group_count: number;
}

export interface DatasetDetail extends DatasetSummary {
  items: DatasetItemSummary[];
}

export interface SplitPolicy {
  search_ratio: number;
  validation_ratio: number;
  test_ratio: number;
  seed: number;
  group_by?: string;
}

export interface SplitPreview {
  dataset_id: string;
  policy: SplitPolicy;
  assignments: Record<string, string>;
  counts: Record<string, number>;
  group_leakage: boolean;
}

export interface StudySummary {
  id: string;
  name: string;
  dataset_id: string;
  goal_id: string;
  strategy: string;
  created_at?: string | null;
  status: string;
  tags: string[];
  notes: string;
  run_count: number;
  lock_test_results?: boolean;
  lifecycle_state?: string;
  profile?: string;
  version?: number;
  test_evaluated?: boolean;
  evaluation_domain?: EvaluationDomain | string | null;
  /** Optional execution hints from API / profile resolution */
  execution_mode?: string;
  full_resolution?: boolean;
  processing_speed_in_score?: boolean;
}

export interface StudyDetail extends StudySummary {
  metrics: string[];
  weights: Record<string, number>;
  seeds: number[];
  split_policy: SplitPolicy;
  max_candidates: number;
  max_trials_per_template: number;
  preview_max_side?: number | null;
  full_res_refine: boolean;
  evaluation_config?: Record<string, unknown>;
  optimizer_seeds?: number[] | null;
  split_seed?: number | null;
}

export interface RunManifest {
  git_commit?: string | null;
  git_dirty: boolean;
  dependency_lock_hash?: string | null;
  dependencies: Record<string, string | null>;
  environment: { os: string; cpu_count: number; thread_count: number };
  random_seed: number;
  dataset_id: string;
  dataset_hash: string;
  dataset_version: string;
  annotation_version: string;
  goal_id: string;
  goal_schema_version: number;
  metric_schema_version: number;
  split_policy: SplitPolicy;
  selected_pipeline: PipelineStep[];
  timing_ms: Record<string, number>;
}

export interface RunRecord {
  image_id: string;
  split: string;
  weighted_score?: number | null;
  total_elapsed_ms?: number | null;
  evaluation: EvaluationResult;
  selected: boolean;
}

export interface StudyAggregateMetric {
  mean?: number | null;
  median?: number | null;
  sd?: number | null;
  iqr?: number | null;
  ci95_low?: number | null;
  ci95_high?: number | null;
  failures: number;
  mean_rank?: number | null;
  mean_time_ms?: number | null;
  count: number;
  valid_count?: number;
  unavailable_count?: number;
  failed_count?: number;
  empty_gt_count?: number;
  total_count?: number;
}

export interface StudyAggregate {
  split: string;
  metrics: Record<string, StudyAggregateMetric>;
  coverage?: Record<string, unknown>;
}

export interface RunSummary {
  id: string;
  study_id: string;
  created_at?: string | null;
  status: string;
  seed: number;
  selected_pipeline_label: string;
  record_count: number;
  run_kind?: string;
}

export interface RunDetail extends RunSummary {
  manifest: RunManifest;
  raw_records: RunRecord[];
  split_aggregates: StudyAggregate[];
  candidate_summary: {
    signature: string;
    mean_score: number;
    support: number;
    pipeline_label: string;
  }[];
  run_kind?: string;
  rerun_of?: string;
  reproducibility_comparison?: Record<string, unknown>;
  selection_basis?: Record<string, unknown>;
  validation_matrix?: unknown[];
}

export interface StudyJobProgress {
  completed?: number;
  total?: number;
  failed_count?: number;
  elapsed_ms?: number;
  phase?: string;
  current_split?: string | null;
  current_candidate?: string | null;
  current_image?: string | null;
  current_seed?: number | null;
  recovery?: boolean;
}

export interface StudyJob {
  id: string;
  study_id: string;
  state: string;
  config_sha256: string;
  progress: StudyJobProgress;
  tentative_validation_best?: Record<string, unknown> | null;
  run_ids: string[];
  error?: string | null;
  worker_count?: number;
  heartbeat_at?: string | null;
  updated_at?: string | null;
  lease_owner?: string | null;
  lease_expires_at?: string | null;
  cancel_requested?: boolean;
  cancel_confirmed?: boolean;
}

export interface StudyComparison {
  metric: string;
  split: string;
  test: string;
  p_value?: number | null;
  corrected_p_value?: number | null;
  effect_size?: number | null;
  ci95_low?: number | null;
  ci95_high?: number | null;
  n_pairs: number;
}
