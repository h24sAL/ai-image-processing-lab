import type {
  AIAnalysis,
  Algorithm,
  CompareResponse,
  DatasetDetail,
  DatasetSummary,
  ExperimentDetail,
  ExperimentDiff,
  ExperimentSummary,
  GoalDefinition,
  HistoryDashboard,
  ImageInfo,
  OptimizeProgressEvent,
  OptimizeResponse,
  ParseGoalResponse,
  PipelineGraph,
  PipelineGraphOutput,
  PipelineRunResponse,
  PipelineStep,
  RunDetail,
  RunSummary,
  SplitPolicy,
  SplitPreview,
  StudyComparison,
  StudyDetail,
  StudyJob,
  StudySummary,
} from "./types";

/**
 * In Vite dev, call the API directly (bypass the Windows-flaky /api proxy).
 * Override with VITE_API_BASE; production builds default to same-origin `/api`.
 */
const API_BASE = (
  import.meta.env.VITE_API_BASE?.trim() ||
  (import.meta.env.DEV ? "http://127.0.0.1:8000/api" : "/api")
).replace(/\/$/, "");

const ACCESS_PASSWORD_KEY = "ailab_access_password";

/** Default ceiling so a dead/orphaned API cannot leave the UI busy forever. */
const DEFAULT_FETCH_TIMEOUT_MS = 180_000;
/** Upload should fail fast if the Vite proxy cannot reach a healthy API. */
const UPLOAD_FETCH_TIMEOUT_MS = 60_000;

export function getAccessPassword(): string | null {
  try {
    const value = localStorage.getItem(ACCESS_PASSWORD_KEY);
    return value && value.trim() ? value.trim() : null;
  } catch {
    return null;
  }
}

export function setAccessPassword(password: string): void {
  localStorage.setItem(ACCESS_PASSWORD_KEY, password.trim());
}

export function clearAccessPassword(): void {
  localStorage.removeItem(ACCESS_PASSWORD_KEY);
}

function authHeaders(): Record<string, string> {
  const password = getAccessPassword();
  if (!password) return {};
  return { "X-AILab-Password": password };
}

async function parseError(response: Response): Promise<never> {
  let detail: unknown = response.statusText;
  try {
    const body = await response.json();
    detail = body.detail ?? JSON.stringify(body);
  } catch {
    // ignore
  }
  if (
    detail &&
    typeof detail === "object" &&
    !Array.isArray(detail) &&
    (detail as { type?: string }).type === "ResearchDependencyError"
  ) {
    const d = detail as {
      message?: string;
      install_cmd?: string;
      missing?: Array<{ name?: string; install_cmd?: string }>;
    };
    const missingNames = (d.missing ?? [])
      .map((m) => m.name)
      .filter(Boolean)
      .join(", ");
    const parts = [
      d.message || "Research dependency missing",
      missingNames ? `Missing packages: ${missingNames}` : null,
      d.install_cmd ? `Install: ${d.install_cmd}` : null,
    ].filter(Boolean);
    throw new Error(parts.join("\n"));
  }
  throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
}

async function apiFetch(
  input: string,
  init: RequestInit = {},
  timeoutMs = DEFAULT_FETCH_TIMEOUT_MS,
): Promise<Response> {
  const timeoutSignal =
    typeof AbortSignal !== "undefined" && "timeout" in AbortSignal
      ? AbortSignal.timeout(timeoutMs)
      : undefined;
  const headers = new Headers(init.headers);
  const auth = authHeaders();
  for (const [key, value] of Object.entries(auth)) {
    if (!headers.has(key)) headers.set(key, value);
  }
  try {
    return await fetch(input, {
      ...init,
      headers,
      signal: init.signal ?? timeoutSignal,
    });
  } catch (err) {
    if (
      err instanceof DOMException &&
      (err.name === "TimeoutError" || err.name === "AbortError")
    ) {
      throw new Error(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s. The API may be stuck or down — check that http://127.0.0.1:8000/api/health responds.`,
      );
    }
    if (
      err instanceof TypeError ||
      (err instanceof Error && /failed to fetch|networkerror|load failed/i.test(err.message))
    ) {
      throw new Error(
        "API unreachable (proxy/network). Confirm http://127.0.0.1:8000/api/health and Vite on :5173, then hard-refresh.",
      );
    }
    throw err;
  }
}

export async function fetchHealth(): Promise<{
  status: string;
  version?: string;
  phase?: number;
  auth_required: boolean;
}> {
  const res = await apiFetch(`${API_BASE}/health`, {}, 15_000);
  if (!res.ok) await parseError(res);
  const body = await res.json();
  return {
    ...body,
    auth_required: Boolean(body.auth_required),
  };
}

export async function fetchAlgorithms(): Promise<Algorithm[]> {
  const res = await apiFetch(`${API_BASE}/algorithms`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchGoals(): Promise<GoalDefinition[]> {
  const res = await apiFetch(`${API_BASE}/goals`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function uploadImage(
  file: File,
): Promise<{ image_id: string; info: ImageInfo; preview_base64: string }> {
  const form = new FormData();
  form.append("file", file);
  const res = await apiFetch(
    `${API_BASE}/images/upload`,
    {
      method: "POST",
      body: form,
    },
    UPLOAD_FETCH_TIMEOUT_MS,
  );
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runPipeline(
  imageBase64: string,
  steps: PipelineStep[],
): Promise<PipelineRunResponse> {
  const res = await apiFetch(`${API_BASE}/pipeline/run`, {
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
  const res = await apiFetch(`${API_BASE}/pipeline/compare`, {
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

export async function runPipelineGraph(
  imageBase64: string,
  graph: PipelineGraph,
  outputs: PipelineGraphOutput[],
): Promise<CompareResponse> {
  const res = await apiFetch(`${API_BASE}/pipeline/graph/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageBase64,
      nodes: graph.nodes.map((node) => ({
        node_id: node.id,
        parent_id: node.parent_id,
        step: {
          step_id: node.step_id,
          algorithm_id: node.algorithm_id,
          parameters: node.parameters,
          enabled: node.enabled,
        },
      })),
      outputs: outputs.map((output) => ({
        node_id: output.nodeId,
        name: output.name,
      })),
      keep_intermediates: true,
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
  const res = await apiFetch(`${API_BASE}/optimize/run`, {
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
  const res = await apiFetch(`${API_BASE}/optimize/run/stream`, {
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
  const res = await apiFetch(`${API_BASE}/ai/analyze`, {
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
  const res = await apiFetch(`${API_BASE}/ai/parse-goal`, {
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
  const res = await apiFetch(`${API_BASE}/experiments${suffix}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchHistoryDashboard(): Promise<HistoryDashboard> {
  const res = await apiFetch(`${API_BASE}/experiments/dashboard`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function patchExperiment(
  id: string,
  patch: { name?: string; notes?: string; tags?: string[] },
): Promise<ExperimentSummary> {
  const res = await apiFetch(`${API_BASE}/experiments/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export function experimentReportUrl(id: string): string {
  const base = `${API_BASE}/experiments/${id}/report`;
  const password = getAccessPassword();
  if (!password) return base;
  const qs = new URLSearchParams({ ailab_password: password });
  return `${base}?${qs}`;
}

export async function getExperiment(id: string): Promise<ExperimentDetail> {
  const res = await apiFetch(`${API_BASE}/experiments/${id}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function deleteExperiment(id: string): Promise<void> {
  const res = await apiFetch(`${API_BASE}/experiments/${id}`, { method: "DELETE" });
  if (!res.ok) await parseError(res);
}

export function toDataUrl(base64: string | null | undefined): string {
  if (!base64) return "";
  if (base64.startsWith("data:")) return base64;
  // Strip whitespace; upload previews are JPEG (`/9j/…`), pipeline outputs PNG (`iVBOR…`).
  const raw = base64.trim();
  const mime = raw.startsWith("/9j/")
    ? "image/jpeg"
    : raw.startsWith("iVBOR")
      ? "image/png"
      : "image/png";
  return `data:${mime};base64,${raw}`;
}

export async function fetchVisionCapabilities(): Promise<{
  ocr_engines: string[];
  detection_engines: string[];
  segmentation_algorithms: string[];
  restoration_algorithms: string[];
  note: string;
}> {
  const res = await apiFetch(`${API_BASE}/vision/capabilities`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runOcr(payload: {
  image_base64: string;
  engine?: string;
  preprocess_steps?: PipelineStep[];
  ground_truth?: string;
}): Promise<Record<string, unknown>> {
  const res = await apiFetch(`${API_BASE}/vision/ocr`, {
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
  const res = await apiFetch(`${API_BASE}/vision/detect`, {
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
  const res = await apiFetch(`${API_BASE}/plugins/status`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function reloadPlugins(): Promise<{
  plugin_dir: string;
  loaded_files: string[];
  failed: { file: string; error: string }[];
  registered_algorithm_ids: string[];
}> {
  const res = await apiFetch(`${API_BASE}/plugins/reload`, { method: "POST" });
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
  const res = await apiFetch(`${API_BASE}/plugins/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function bootstrapModels(): Promise<Record<string, unknown>> {
  const res = await apiFetch(`${API_BASE}/models/bootstrap`, { method: "POST" });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchModelStatus(): Promise<Record<string, unknown>> {
  const res = await apiFetch(`${API_BASE}/models/status`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function diffExperiments(
  leftId: string,
  rightId: string,
): Promise<ExperimentDiff> {
  const res = await apiFetch(`${API_BASE}/experiments/${leftId}/diff/${rightId}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function exportExperiment(id: string): Promise<Blob> {
  const res = await apiFetch(`${API_BASE}/experiments/${id}/export`);
  if (!res.ok) await parseError(res);
  return res.blob();
}

export async function importExperiment(file: File): Promise<{ id: string }> {
  const form = new FormData();
  form.append("file", file);
  const res = await apiFetch(`${API_BASE}/experiments/import`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function listDatasets(): Promise<DatasetSummary[]> {
  const res = await apiFetch(`${API_BASE}/datasets`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function createDataset(payload: {
  name: string;
  description?: string;
  annotation_version?: string;
  items: {
    id?: string;
    image_base64: string;
    ground_truth_mask_base64?: string | null;
    group_id?: string | null;
    metadata?: Record<string, unknown>;
  }[];
}): Promise<DatasetDetail> {
  const res = await apiFetch(`${API_BASE}/datasets`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchDataset(id: string): Promise<DatasetDetail> {
  const res = await apiFetch(`${API_BASE}/datasets/${id}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function previewDatasetSplit(
  datasetId: string,
  policy: SplitPolicy,
): Promise<SplitPreview> {
  const res = await apiFetch(`${API_BASE}/datasets/${datasetId}/split-preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(policy),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function listStudies(): Promise<StudySummary[]> {
  const res = await apiFetch(`${API_BASE}/studies`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function createStudy(payload: {
  name: string;
  dataset_id: string;
  goal_id: string;
  strategy: string;
  metrics?: string[];
  weights?: Record<string, number>;
  seeds?: number[];
  split_policy?: SplitPolicy;
  max_candidates?: number;
  max_trials_per_template?: number;
  preview_max_side?: number | null;
  full_res_refine?: boolean;
  notes?: string;
  tags?: string[];
  profile?: string;
  evaluation_domain?: string;
  evaluation_config?: Record<string, unknown>;
}): Promise<StudyDetail> {
  const res = await apiFetch(`${API_BASE}/studies`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchStudy(id: string): Promise<StudyDetail> {
  const res = await apiFetch(`${API_BASE}/studies/${id}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function patchStudy(
  id: string,
  patch: {
    name?: string;
    notes?: string;
    tags?: string[];
    weights?: Record<string, number>;
    metrics?: string[];
    strategy?: string;
    max_candidates?: number;
    max_trials_per_template?: number;
    evaluation_config?: Record<string, unknown>;
    evaluation_domain?: string;
    profile?: string;
    preview_max_side?: number | null;
    split_policy?: SplitPolicy;
    seeds?: number[];
    status?: string;
  },
): Promise<StudyDetail> {
  const res = await apiFetch(`${API_BASE}/studies/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function createStudyVersion(id: string): Promise<StudyDetail> {
  const res = await apiFetch(`${API_BASE}/studies/${id}/new-version`, {
    method: "POST",
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

/** Sync study execution (fallback). Prefer createStudyJob for long runs. */
export async function runStudy(
  id: string,
  options?: { rerun_from_manifest?: string | null },
): Promise<RunDetail[]> {
  const res = await apiFetch(`${API_BASE}/studies/${id}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      rerun_from_manifest: options?.rerun_from_manifest ?? null,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function runStudyManifestVerification(
  id: string,
  manifestRunId: string,
): Promise<RunDetail[]> {
  return runStudy(id, { rerun_from_manifest: manifestRunId });
}

/** Enqueue durable study job (primary or verification). Prefer this over sync run. */
export async function createStudyJob(
  id: string,
  options?: { rerun_from_manifest?: string | null },
): Promise<StudyJob> {
  const res = await apiFetch(`${API_BASE}/studies/${id}/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      rerun_from_manifest: options?.rerun_from_manifest ?? null,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchResearchPreflight(): Promise<{
  ok: boolean;
  missing: Array<{ name: string; import_name: string; install_cmd: string }>;
  warnings: string[];
  install_cmd?: string;
}> {
  const res = await apiFetch(`${API_BASE}/system/research-preflight`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export type WorkerStatus = {
  running: boolean;
  pid: number | null;
  pid_file: string;
  pid_file_exists?: boolean;
  process_alive?: boolean;
  command_matches: boolean;
  command_line?: string | null;
  heartbeat_hint?: {
    job_id?: string;
    study_id?: string;
    state?: string;
    lease_owner?: string | null;
    heartbeat_at?: string | null;
    lease_expires_at?: string | null;
  } | null;
};

export async function fetchWorkerStatus(): Promise<WorkerStatus> {
  const res = await apiFetch(`${API_BASE}/system/worker-status`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchStudyJob(studyId: string, jobId: string): Promise<StudyJob> {
  const res = await apiFetch(`${API_BASE}/studies/${studyId}/jobs/${jobId}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function listStudyJobs(studyId: string): Promise<StudyJob[]> {
  const res = await apiFetch(`${API_BASE}/studies/${studyId}/jobs`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function pauseStudyJob(studyId: string, jobId: string): Promise<StudyJob> {
  const res = await apiFetch(`${API_BASE}/studies/${studyId}/jobs/${jobId}/pause`, {
    method: "POST",
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function resumeStudyJob(
  studyId: string,
  jobId: string,
  expectedConfigSha256?: string | null,
): Promise<StudyJob> {
  const res = await apiFetch(`${API_BASE}/studies/${studyId}/jobs/${jobId}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      expected_config_sha256: expectedConfigSha256 ?? null,
    }),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function cancelStudyJob(studyId: string, jobId: string): Promise<StudyJob> {
  const res = await apiFetch(`${API_BASE}/studies/${studyId}/jobs/${jobId}/cancel`, {
    method: "POST",
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function listRuns(studyId?: string): Promise<RunSummary[]> {
  const suffix = studyId ? `?study_id=${encodeURIComponent(studyId)}` : "";
  const res = await apiFetch(`${API_BASE}/runs${suffix}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function fetchRun(id: string): Promise<RunDetail> {
  const res = await apiFetch(`${API_BASE}/runs/${id}`);
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function compareStudyRuns(payload: {
  left_run_id: string;
  right_run_id: string;
  metrics: string[];
  split: string;
  test: string;
}): Promise<{ comparisons: StudyComparison[] }> {
  const res = await apiFetch(`${API_BASE}/study-stats/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) await parseError(res);
  return res.json();
}

export async function exportRunResults(id: string, format: "json" | "csv" | "parquet"): Promise<Blob> {
  const res = await apiFetch(`${API_BASE}/study-exports/runs/${id}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format }),
  });
  if (!res.ok) await parseError(res);
  return res.blob();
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
