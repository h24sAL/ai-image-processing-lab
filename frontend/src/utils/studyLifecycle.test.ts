import { describe, expect, it } from "vitest";
import {
  executionModeForProfile,
  isStudyEditLocked,
  isStudySealed,
  lifecycleLabel,
} from "./studyLifecycle";

describe("lifecycleLabel", () => {
  it("labels known lifecycle states", () => {
    expect(lifecycleLabel("SEALED")).toBe("Sealed");
    expect(lifecycleLabel("DRAFT")).toBe("Draft");
    expect(lifecycleLabel("TEST_EVALUATED")).toBe("Test evaluated");
    expect(lifecycleLabel("SEARCH_COMPLETED")).toBe("Search completed");
    expect(lifecycleLabel("VALIDATION_SELECTED")).toBe("Validation selected");
  });

  it("defaults missing state to Draft", () => {
    expect(lifecycleLabel(undefined)).toBe("Draft");
  });

  it("passes through unknown states", () => {
    expect(lifecycleLabel("CUSTOM_STATE")).toBe("CUSTOM_STATE");
  });
});

describe("isStudySealed", () => {
  it("detects SEALED and TEST_EVALUATED", () => {
    expect(isStudySealed({ lifecycle_state: "SEALED", status: "sealed", lock_test_results: false })).toBe(true);
    expect(
      isStudySealed({ lifecycle_state: "TEST_EVALUATED", status: "test_evaluated", lock_test_results: false }),
    ).toBe(true);
  });

  it("detects lock_test_results", () => {
    expect(isStudySealed({ lifecycle_state: "DRAFT", status: "draft", lock_test_results: true })).toBe(true);
  });

  it("returns false for draft", () => {
    expect(isStudySealed({ lifecycle_state: "DRAFT", status: "draft", lock_test_results: false })).toBe(false);
  });
});

describe("isStudyEditLocked", () => {
  it("locks sealed studies", () => {
    expect(isStudyEditLocked({ lifecycle_state: "SEALED", status: "sealed", lock_test_results: true })).toBe(true);
  });
});

describe("executionModeForProfile", () => {
  it("maps research_exact to research_strict", () => {
    expect(executionModeForProfile("research_exact")).toBe("research_strict");
    expect(executionModeForProfile(undefined)).toBe("research_strict");
  });

  it("maps realtime to compatibility", () => {
    expect(executionModeForProfile("realtime")).toBe("compatibility");
  });
});
