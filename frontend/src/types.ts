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

export interface EvaluationResult {
  metrics: Record<string, number>;
  notes: string[];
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

export interface GoalDefinition {
  id: string;
  name: string;
  category: string;
  description: string;
  metrics: string[];
  objectives: GoalObjective[];
  default_weights: Record<string, number>;
  pipeline_templates: string[][];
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
