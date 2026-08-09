import type {
  Algorithm,
  CompareResponse,
  ImageInfo,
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

export function toDataUrl(base64: string): string {
  return `data:image/png;base64,${base64}`;
}
