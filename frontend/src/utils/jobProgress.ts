export type HeartbeatHealth = "active" | "delayed" | "stale" | "waiting" | "done";

export interface ProgressSnapshot {
  completed: number;
  total: number | null;
  percent: number | null;
  remainingMs: number | null;
}

const TERMINAL_STATES = new Set(["COMPLETED", "FAILED", "CANCELLED"]);

export function progressSnapshot(
  completedRaw?: number,
  totalRaw?: number,
  elapsedMs?: number,
  state?: string,
): ProgressSnapshot {
  const completed = Math.max(0, Number.isFinite(completedRaw) ? Number(completedRaw) : 0);
  const total = Number.isFinite(totalRaw) && Number(totalRaw) > 0 ? Number(totalRaw) : null;
  const terminalCompleted = state === "COMPLETED";
  const percent = terminalCompleted
    ? 100
    : total == null
      ? null
      : Math.max(0, Math.min(100, (completed / total) * 100));

  let remainingMs: number | null = null;
  if (
    total != null &&
    completed > 0 &&
    completed < total &&
    elapsedMs != null &&
    Number.isFinite(elapsedMs) &&
    elapsedMs > 0
  ) {
    remainingMs = (elapsedMs / completed) * (total - completed);
  }

  return { completed, total, percent, remainingMs };
}

export function heartbeatHealth(
  heartbeatAt: string | null | undefined,
  state: string,
  nowMs = Date.now(),
): HeartbeatHealth {
  if (TERMINAL_STATES.has(state)) return "done";
  if (!heartbeatAt) return "waiting";
  const timestamp = Date.parse(heartbeatAt);
  if (!Number.isFinite(timestamp)) return "waiting";
  const ageMs = Math.max(0, nowMs - timestamp);
  if (ageMs <= 15_000) return "active";
  if (ageMs <= 45_000) return "delayed";
  return "stale";
}

export function heartbeatAgeSeconds(
  heartbeatAt: string | null | undefined,
  nowMs = Date.now(),
): number | null {
  if (!heartbeatAt) return null;
  const timestamp = Date.parse(heartbeatAt);
  if (!Number.isFinite(timestamp)) return null;
  return Math.max(0, Math.floor((nowMs - timestamp) / 1000));
}

export function formatDuration(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms) || ms < 0) return "—";
  const seconds = Math.round(ms / 1000);
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  if (minutes < 60) return `${minutes}m ${remainingSeconds}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
}

export const STUDY_PHASES = [
  { id: "queue", label: "Prepare" },
  { id: "search", label: "Search" },
  { id: "validation", label: "Validate" },
  { id: "evaluation", label: "Evaluate" },
  { id: "publish", label: "Publish" },
] as const;

export function studyPhaseIndex(phaseRaw?: string, state?: string): number {
  if (state === "COMPLETED") return STUDY_PHASES.length - 1;
  const phase = String(phaseRaw ?? "").toLowerCase();
  if (phase.includes("publish") || phase.includes("completed")) return 4;
  if (phase.includes("test") || phase.includes("eval") || phase.includes("verification")) return 3;
  if (phase.includes("valid")) return 2;
  if (phase.includes("search")) return 1;
  return 0;
}
