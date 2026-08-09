import { describe, expect, it } from "vitest";
import { experimentReportUrl, toDataUrl } from "./api";

describe("API base", () => {
  it("builds experiment report URLs under /api", () => {
    expect(experimentReportUrl("abc")).toContain("/api/experiments/abc/report");
  });
});

describe("toDataUrl", () => {
  it("detects JPEG upload previews (/9j/)", () => {
    const jpeg = "/9j/4AAQSkZJRgABAQAAAQABAAD";
    expect(toDataUrl(jpeg)).toBe(`data:image/jpeg;base64,${jpeg}`);
  });

  it("detects PNG pipeline outputs (iVBOR)", () => {
    const png = "iVBORw0KGgoAAAANSUhEUg";
    expect(toDataUrl(png)).toBe(`data:image/png;base64,${png}`);
  });

  it("passes through existing data URLs", () => {
    const url = "data:image/jpeg;base64,/9j/abc";
    expect(toDataUrl(url)).toBe(url);
  });

  it("does not throw on null/undefined", () => {
    expect(toDataUrl(null)).toBe("");
    expect(toDataUrl(undefined)).toBe("");
  });
});
