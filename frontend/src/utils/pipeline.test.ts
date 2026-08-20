import { describe, expect, it } from "vitest";
import type { Algorithm } from "../types";
import { createStep, formatBytes, moveStep, moveStepTo } from "./pipeline";

const dummyAlgo: Algorithm = {
  id: "gaussian",
  name: "Gaussian Filter",
  category: "Noise Reduction",
  description: "test",
  parameters: [
    {
      name: "kernel_size",
      label: "Kernel Size",
      type: "select",
      default: 5,
      options: [3, 5, 7],
    },
  ],
};

describe("pipeline utils", () => {
  it("createStep fills defaults", () => {
    const step = createStep(dummyAlgo);
    expect(step.algorithm_id).toBe("gaussian");
    expect(step.parameters.kernel_size).toBe(5);
    expect(step.enabled).toBe(true);
  });

  it("moveStep reorders", () => {
    const a = createStep(dummyAlgo);
    const b = createStep({ ...dummyAlgo, id: "median", name: "Median" });
    const moved = moveStep([a, b], 0, 1);
    expect(moved[0].algorithm_id).toBe("median");
    expect(moved[1].algorithm_id).toBe("gaussian");
  });

  it("moveStepTo supports visual drag reordering", () => {
    const a = createStep(dummyAlgo);
    const b = createStep({ ...dummyAlgo, id: "median", name: "Median" });
    const c = createStep({ ...dummyAlgo, id: "canny", name: "Canny" });
    const moved = moveStepTo([a, b, c], 0, 2);
    expect(moved.map((step) => step.algorithm_id)).toEqual(["median", "canny", "gaussian"]);
  });

  it("formatBytes", () => {
    expect(formatBytes(500)).toBe("500 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
  });
});
