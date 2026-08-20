import { describe, expect, it } from "vitest";
import {
  formatDuration,
  heartbeatHealth,
  progressSnapshot,
  studyPhaseIndex,
} from "./jobProgress";

describe("job progress utils", () => {
  it("calculates bounded progress and ETA", () => {
    const result = progressSnapshot(4, 10, 20_000, "RUNNING");
    expect(result.percent).toBe(40);
    expect(result.remainingMs).toBe(30_000);
    expect(progressSnapshot(12, 10, 1_000, "RUNNING").percent).toBe(100);
  });

  it("handles unknown totals and terminal completion", () => {
    expect(progressSnapshot(2, 0, 1_000, "RUNNING").percent).toBeNull();
    expect(progressSnapshot(2, undefined, 1_000, "COMPLETED").percent).toBe(100);
  });

  it("classifies heartbeat freshness", () => {
    const now = Date.parse("2026-08-21T00:01:00Z");
    expect(heartbeatHealth("2026-08-21T00:00:50Z", "RUNNING", now)).toBe("active");
    expect(heartbeatHealth("2026-08-21T00:00:30Z", "RUNNING", now)).toBe("delayed");
    expect(heartbeatHealth("2026-08-21T00:00:00Z", "RUNNING", now)).toBe("stale");
    expect(heartbeatHealth(null, "QUEUED", now)).toBe("waiting");
  });

  it("maps phases and formats long durations", () => {
    expect(studyPhaseIndex("validation", "RUNNING")).toBe(2);
    expect(studyPhaseIndex("test", "RUNNING")).toBe(3);
    expect(studyPhaseIndex("search", "COMPLETED")).toBe(4);
    expect(formatDuration(3_661_000)).toBe("1h 1m");
  });
});
