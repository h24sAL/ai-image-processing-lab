import type {
  AIAnalysis,
  Algorithm,
  CompareResponse,
  ExperimentDetail,
  ExperimentDiff,
  ExperimentSummary,
  GoalDefinition,
  ImageInfo,
  OptimizeResponse,
  ParseGoalResponse,
  PipelineRunResponse,
  PipelineStep,
} from "./types";

const API_BASE = "/api";

async function parseError(response: Response): Promise<never> {
  let detail = response.statusText;
  try {
    const body = await response.json();
    detail = body.detail ?? JSON.stringify(body);
  } catch {
    // ignore
  }
  throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
}

export async function fetchAlgorithms(): Promise<Algorithm[]> {
  const res = await fetch(`${API_BASE}/algorithms`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchGoals(): Promise<GoalDefinition[]> {
  const res = await fetch(`${API_BASE}/goals`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function uploadImage(
  file: File,
): Promise<{ image_id: string; info: ImageInfo; preview_base64: string }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/images/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runPipeline(
  imageBase64: string,
  steps: PipelineStep[],
): Promise<PipelineRunResponse> {
  const res = await fetch(`${API_BASE}/pipeline/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageBase64,
      steps,
      keep_intermediates: true,
      evaluate: true,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function comparePipelines(
  imageBase64: string,
  candidates: { name: string; steps: PipelineStep[] }[],
): Promise<CompareResponse> {
  const res = await fetch(`${API_BASE}/pipeline/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageBase64,
      candidates,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runOptimization(payload: {
  image_base64: string;
  goal_id: string;
  strategy: string;
  max_candidates?: number;
  max_trials_per_template?: number;
  weights?: Record<string, number>;
  seed?: number;
  save_experiment?: boolean;
  experiment_name?: string;
  include_ai?: boolean;
  natural_language_goal?: string | null;
  preview_max_side?: number | null;
  full_res_refine?: boolean;
  ground_truth_mask_base64?: string | null;
  supervised_blend?: number;
}): Promise<OptimizeResponse> {
  const res = await fetch(`${API_BASE}/optimize/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function analyzeImage(imageBase64: string): Promise<AIAnalysis & { mode: string }> {
  const res = await fetch(`${API_BASE}/ai/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_base64: imageBase64 }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function parseGoalText(
  text: string,
  imageBase64?: string | null,
): Promise<ParseGoalResponse> {
  const res = await fetch(`${API_BASE}/ai/parse-goal`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      image_base64: imageBase64 ?? undefined,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function listExperiments(): Promise<ExperimentSummary[]> {
  const res = await fetch(`${API_BASE}/experiments`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function getExperiment(id: string): Promise<ExperimentDetail> {
  const res = await fetch(`${API_BASE}/experiments/${id}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function deleteExperiment(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/experiments/${id}`, { method: "DELETE" });
  if (!res.ok) await parseError(res);
}

export function toDataUrl(base64: string): string {
  if (base64.startsWith("data:")) return base64;
  return `data:image/png;base64,${base64}`;
}

export async function fetchVisionCapabilities(): Promise<{
  ocr_engines: string[];
  detection_engines: string[];
  segmentation_algorithms: string[];
  restoration_algorithms: string[];
  note: string;
}> {
  const res = await fetch(`${API_BASE}/vision/capabilities`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runOcr(payload: {
  image_base64: string;
  engine?: string;
  preprocess_steps?: PipelineStep[];
  ground_truth?: string;
}): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/vision/ocr`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runDetection(payload: {
  image_base64: string;
  engine?: string;
  min_area?: number;
  preprocess_steps?: PipelineStep[];
}): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/vision/detect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchPluginStatus(): Promise<{
  plugin_dir: string;
  plugin_algorithms: Algorithm[];
  count: number;
}> {
  const res = await fetch(`${API_BASE}/plugins/status`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function reloadPlugins(): Promise<{
  plugin_dir: string;
  loaded_files: string[];
  failed: { file: string; error: string }[];
  registered_algorithm_ids: string[];
}> {
  const res = await fetch(`${API_BASE}/plugins/reload`, { method: "POST" });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function bootstrapModels(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/models/bootstrap`, { method: "POST" });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchModelStatus(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/models/status`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function diffExperiments(
  leftId: string,
  rightId: string,
): Promise<ExperimentDiff> {
  const res = await fetch(`${API_BASE}/experiments/${leftId}/diff/${rightId}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function exportExperiment(id: string): Promise<Blob> {
  const res = await fetch(`${API_BASE}/experiments/${id}/export`);
  if (!res.ok) await parseError(res);
  return res.blob();
}

export async function importExperiment(file: File): Promise<{ id: string }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/experiments/import`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fileToBase64(file: File): Promise<string> {
  const buffer = await file.arrayBuffer();
  let binary = "";
  const bytes = new Uint8Array(buffer);
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}
