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
  step_id: string;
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
