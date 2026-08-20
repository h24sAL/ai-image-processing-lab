import type { Algorithm, PipelineStep } from "../types";

export function createStep(algorithm: Algorithm): PipelineStep {
  const parameters: Record<string, unknown> = {};
  for (const param of algorithm.parameters) {
    parameters[param.name] = param.default;
  }
  return {
    step_id: crypto.randomUUID(),
    algorithm_id: algorithm.id,
    parameters,
    enabled: true,
  };
}

export function moveStep(
  steps: PipelineStep[],
  index: number,
  direction: -1 | 1,
): PipelineStep[] {
  const target = index + direction;
  if (target < 0 || target >= steps.length) return steps;
  const next = [...steps];
  const [item] = next.splice(index, 1);
  next.splice(target, 0, item);
  return next;
}

export function moveStepTo(
  steps: PipelineStep[],
  fromIndex: number,
  toIndex: number,
): PipelineStep[] {
  if (
    fromIndex === toIndex ||
    fromIndex < 0 ||
    toIndex < 0 ||
    fromIndex >= steps.length ||
    toIndex >= steps.length
  ) {
    return steps;
  }
  const next = [...steps];
  const [item] = next.splice(fromIndex, 1);
  next.splice(toIndex, 0, item);
  return next;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatMetric(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return "—";
  if (!Number.isFinite(value)) return "∞";
  if (Math.abs(value) >= 100) return value.toFixed(1);
  if (Math.abs(value) >= 10) return value.toFixed(2);
  return value.toFixed(3);
}
