import type {
  AIAnalysis,
  Algorithm,
  CompareResponse,
  ExperimentDetail,
  ExperimentDiff,
  ExperimentSummary,
  GoalDefinition,
  HistoryDashboard,
  ImageInfo,
  OptimizeProgressEvent,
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
  keepIntermediates = false,
): Promise<CompareResponse> {
  const res = await fetch(`${API_BASE}/pipeline/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageBase64,
      candidates,
      keep_intermediates: keepIntermediates,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export type OptimizePayload = {
  image_base64: string;
  goal_id: string;
  strategy: string;
  max_candidates?: number;
  max_trials_per_template?: number;
  weights?: Record<string, number>;
  seed?: number;
  save_experiment?: boolean;
  experiment_name?: string;
  tags?: string[];
  notes?: string | null;
  include_ai?: boolean;
  natural_language_goal?: string | null;
  preview_max_side?: number | null;
  full_res_refine?: boolean;
  ground_truth_mask_base64?: string | null;
  supervised_blend?: number;
};

export async function runOptimization(payload: OptimizePayload): Promise<OptimizeResponse> {
  const res = await fetch(`${API_BASE}/optimize/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runOptimizationStream(
  payload: OptimizePayload,
  onProgress: (event: OptimizeProgressEvent) => void,
): Promise<OptimizeResponse> {
  const res = await fetch(`${API_BASE}/optimize/run/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  if (!res.body) throw new Error("Streaming body unavailable");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult: OptimizeResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() ?? "";
    for (const chunk of chunks) {
      const lines = chunk.split("\n");
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) continue;
      const data = JSON.parse(dataLines.join("\n"));
      if (eventName === "progress") onProgress(data as OptimizeProgressEvent);
      if (eventName === "result") finalResult = data as OptimizeResponse;
      if (eventName === "error") {
        throw new Error(
          typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail),
        );
      }
    }
  }

  if (!finalResult) throw new Error("Optimization stream ended without result");
  return finalResult;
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

export async function listExperiments(params?: {
  tag?: string;
  goal_id?: string;
  q?: string;
}): Promise<ExperimentSummary[]> {
  const qs = new URLSearchParams();
  if (params?.tag) qs.set("tag", params.tag);
  if (params?.goal_id) qs.set("goal_id", params.goal_id);
  if (params?.q) qs.set("q", params.q);
  const suffix = qs.toString() ? `?${qs}` : "";
  const res = await fetch(`${API_BASE}/experiments${suffix}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchHistoryDashboard(): Promise<HistoryDashboard> {
  const res = await fetch(`${API_BASE}/experiments/dashboard`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function patchExperiment(
  id: string,
  patch: { name?: string; notes?: string; tags?: string[] },
): Promise<ExperimentSummary> {
  const res = await fetch(`${API_BASE}/experiments/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export function experimentReportUrl(id: string): string {
  return `${API_BASE}/experiments/${id}/report`;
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

export async function uploadPluginZip(file: File): Promise<{
  installed_files?: string[];
  loaded_files: string[];
  failed: { file: string; error: string }[];
  registered_algorithm_ids: string[];
}> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/plugins/upload`, {
    method: "POST",
    body: form,
  });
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
