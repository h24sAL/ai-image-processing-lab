import type { StudyDetail, StudySummary } from "../types";

const LIFECYCLE_LABELS: Record<string, string> = {
  DRAFT: "Draft",
  SEARCH_COMPLETED: "Search completed",
  VALIDATION_SELECTED: "Validation selected",
  TEST_EVALUATED: "Test evaluated",
  SEALED: "Sealed",
};

export function lifecycleLabel(state?: string): string {
  if (!state) return "Draft";
  const key = state.trim().toUpperCase().replace(/[-\s]/g, "_");
  return LIFECYCLE_LABELS[key] ?? state;
}

export function isStudySealed(
  study: Pick<StudySummary | StudyDetail, "lifecycle_state" | "status" | "lock_test_results"> | null | undefined,
): boolean {
  if (!study) return false;
  if (study.lock_test_results) return true;
  const raw = (study.lifecycle_state || study.status || "").toUpperCase().replace(/[-\s]/g, "_");
  return raw === "SEALED" || raw === "TEST_EVALUATED" || raw === "COMPLETED";
}

export function isStudyEditLocked(
  study: Pick<StudySummary | StudyDetail, "lifecycle_state" | "status" | "lock_test_results"> | null | undefined,
): boolean {
  return isStudySealed(study);
}

export function executionModeForProfile(profile?: string): string {
  if (profile === "realtime") return "compatibility";
  if (profile === "research_exact" || !profile) return "research_strict";
  return profile;
}
