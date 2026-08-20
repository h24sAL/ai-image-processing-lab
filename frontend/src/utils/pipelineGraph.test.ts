import { describe, expect, it } from "vitest";
import type { Algorithm, PipelineGraph } from "../types";
import {
  createGraphNode,
  graphDescendantIds,
  graphOutputs,
  layoutPipelineGraph,
  removeGraphSubtree,
  reparentGraphNode,
} from "./pipelineGraph";

const algorithm: Algorithm = {
  id: "grayscale",
  name: "Grayscale",
  category: "Color",
  description: "test",
  parameters: [],
};

function branchedGraph(): PipelineGraph {
  const root = createGraphNode(algorithm, null);
  const left = createGraphNode({ ...algorithm, id: "gaussian" }, root.id, "Smooth");
  const right = createGraphNode({ ...algorithm, id: "canny" }, root.id, "Edges");
  return { nodes: [root, left, right] };
}

describe("pipeline graph", () => {
  it("extracts one root-to-leaf path per output", () => {
    const graph = branchedGraph();
    const outputs = graphOutputs(graph);
    expect(outputs.map((output) => output.name)).toEqual(["Smooth", "Edges"]);
    expect(outputs.map((output) => output.steps.map((step) => step.algorithm_id))).toEqual([
      ["grayscale", "gaussian"],
      ["grayscale", "canny"],
    ]);
  });

  it("removes a selected subtree without affecting siblings", () => {
    const graph = branchedGraph();
    const [root, left, right] = graph.nodes;
    expect(graphDescendantIds(graph, root.id)).toEqual(new Set([left.id, right.id]));
    expect(removeGraphSubtree(graph, left.id).nodes.map((node) => node.id)).toEqual([
      root.id,
      right.id,
    ]);
  });

  it("prevents reparenting a node below its descendant", () => {
    const graph = branchedGraph();
    const [root, left] = graph.nodes;
    expect(reparentGraphNode(graph, root.id, left.id)).toBe(graph);
    expect(reparentGraphNode(graph, left.id, null).nodes[1].parent_id).toBeNull();
  });

  it("places sibling branches on separate graph lanes", () => {
    const graph = branchedGraph();
    const layout = layoutPipelineGraph(graph);
    const [, left, right] = graph.nodes;
    expect(layout.nodes[left.id].y).not.toBe(layout.nodes[right.id].y);
    expect(layout.height).toBeGreaterThanOrEqual(480);
  });
});
