import type {
  Algorithm,
  PipelineGraph,
  PipelineGraphNode,
  PipelineGraphOutput,
  PipelineStep,
} from "../types";

export const MAX_GRAPH_OUTPUTS = 16;

export interface GraphPoint {
  x: number;
  y: number;
}

export interface PipelineGraphLayout {
  width: number;
  height: number;
  input: GraphPoint;
  nodes: Record<string, GraphPoint>;
  outputs: Record<string, GraphPoint>;
}

export function createEmptyPipelineGraph(): PipelineGraph {
  return { nodes: [] };
}

export function createGraphNode(
  algorithm: Algorithm,
  parentId: string | null,
  outputName?: string,
): PipelineGraphNode {
  const parameters: Record<string, unknown> = {};
  for (const parameter of algorithm.parameters) {
    parameters[parameter.name] = parameter.default;
  }
  return {
    id: crypto.randomUUID(),
    step_id: crypto.randomUUID(),
    parent_id: parentId,
    algorithm_id: algorithm.id,
    parameters,
    enabled: true,
    output_name: outputName,
  };
}

export function graphChildren(graph: PipelineGraph, parentId: string | null): PipelineGraphNode[] {
  return graph.nodes.filter((node) => node.parent_id === parentId);
}

export function graphDescendantIds(graph: PipelineGraph, nodeId: string): Set<string> {
  const descendants = new Set<string>();
  const visit = (parentId: string) => {
    for (const child of graphChildren(graph, parentId)) {
      if (descendants.has(child.id)) continue;
      descendants.add(child.id);
      visit(child.id);
    }
  };
  visit(nodeId);
  return descendants;
}

export function graphPathNodes(graph: PipelineGraph, nodeId: string): PipelineGraphNode[] {
  const byId = new Map(graph.nodes.map((node) => [node.id, node]));
  const reversed: PipelineGraphNode[] = [];
  const visited = new Set<string>();
  let current = byId.get(nodeId);
  while (current) {
    if (visited.has(current.id)) throw new Error("Pipeline graph contains a cycle");
    visited.add(current.id);
    reversed.push(current);
    current = current.parent_id == null ? undefined : byId.get(current.parent_id);
  }
  return reversed.reverse();
}

export function graphPathSteps(graph: PipelineGraph, nodeId: string): PipelineStep[] {
  return graphPathNodes(graph, nodeId).map((node) => ({
    step_id: node.step_id,
    algorithm_id: node.algorithm_id,
    parameters: { ...node.parameters },
    enabled: node.enabled,
  }));
}

export function graphLeafNodes(graph: PipelineGraph): PipelineGraphNode[] {
  const parentIds = new Set(
    graph.nodes.map((node) => node.parent_id).filter((id): id is string => id != null),
  );
  return graph.nodes.filter((node) => !parentIds.has(node.id));
}

export function graphOutputs(graph: PipelineGraph): PipelineGraphOutput[] {
  return graphLeafNodes(graph).map((node, index) => ({
    id: `output-${node.id}`,
    nodeId: node.id,
    name: node.output_name?.trim() || `Output ${index + 1}`,
    steps: graphPathSteps(graph, node.id),
  }));
}

export function removeGraphSubtree(graph: PipelineGraph, nodeId: string): PipelineGraph {
  const removed = graphDescendantIds(graph, nodeId);
  removed.add(nodeId);
  return { nodes: graph.nodes.filter((node) => !removed.has(node.id)) };
}

export function reparentGraphNode(
  graph: PipelineGraph,
  nodeId: string,
  parentId: string | null,
): PipelineGraph {
  if (nodeId === parentId) return graph;
  if (parentId != null && graphDescendantIds(graph, nodeId).has(parentId)) return graph;
  if (parentId != null && !graph.nodes.some((node) => node.id === parentId)) return graph;
  return {
    nodes: graph.nodes.map((node) =>
      node.id === nodeId ? { ...node, parent_id: parentId } : node,
    ),
  };
}

export function graphFromLinearSteps(steps: PipelineStep[]): PipelineGraph {
  let parentId: string | null = null;
  const nodes = steps.map((step, index) => {
    const id = crypto.randomUUID();
    const node: PipelineGraphNode = {
      ...step,
      id,
      step_id: step.step_id ?? crypto.randomUUID(),
      parent_id: parentId,
      parameters: { ...step.parameters },
      output_name: index === steps.length - 1 ? "Output 1" : undefined,
    };
    parentId = id;
    return node;
  });
  return { nodes };
}

export function layoutPipelineGraph(graph: PipelineGraph): PipelineGraphLayout {
  const children = new Map<string | null, PipelineGraphNode[]>();
  for (const node of graph.nodes) {
    const list = children.get(node.parent_id) ?? [];
    list.push(node);
    children.set(node.parent_id, list);
  }

  const positions: Record<string, GraphPoint> = {};
  let leafLane = 0;
  let maxDepth = 0;
  const visiting = new Set<string>();

  const place = (node: PipelineGraphNode, depth: number): number => {
    if (visiting.has(node.id)) return 80 + leafLane++ * 190;
    visiting.add(node.id);
    maxDepth = Math.max(maxDepth, depth);
    const descendants = children.get(node.id) ?? [];
    let y: number;
    if (descendants.length === 0) {
      y = 80 + leafLane++ * 190;
    } else {
      const childYs = descendants.map((child) => place(child, depth + 1));
      y = childYs.reduce((sum, value) => sum + value, 0) / childYs.length;
    }
    visiting.delete(node.id);
    positions[node.id] = { x: 180 + depth * 238, y };
    return y;
  };

  const roots = children.get(null) ?? [];
  roots.forEach((root) => place(root, 0));
  const leaves = graphLeafNodes(graph);
  const outputPositions: Record<string, GraphPoint> = {};
  for (const leaf of leaves) {
    const point = positions[leaf.id] ?? { x: 180, y: 80 };
    outputPositions[leaf.id] = { x: point.x + 215, y: point.y + 32 };
  }

  const occupiedLanes = Math.max(1, leafLane);
  const height = Math.max(480, 115 + occupiedLanes * 190);
  const width = Math.max(760, 180 + (maxDepth + 1) * 238 + 245);
  const rootYs = roots.map((root) => positions[root.id]?.y ?? height / 2);
  const inputY = rootYs.length
    ? rootYs.reduce((sum, value) => sum + value, 0) / rootYs.length
    : height / 2;

  return {
    width,
    height,
    input: { x: 24, y: inputY },
    nodes: positions,
    outputs: outputPositions,
  };
}
