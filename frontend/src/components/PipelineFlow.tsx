import { useMemo, useRef, useState } from "react";
import type { Algorithm, PipelineGraph, PipelineGraphNode } from "../types";
import { graphOutputs, layoutPipelineGraph } from "../utils/pipelineGraph";
import { PipelineGraphCanvas } from "./pipeline-graph/PipelineGraphCanvas";
import { PipelineGraphInspector } from "./pipeline-graph/PipelineGraphInspector";

interface Props {
  algorithmsById: Record<string, Algorithm>;
  algorithms: Algorithm[];
  graph: PipelineGraph;
  selectedNodeId: string | null;
  onGraphChange: (graph: PipelineGraph) => void;
  onSelectNode: (nodeId: string | null) => void;
}

export function PipelineFlow({
  algorithmsById,
  algorithms,
  graph,
  selectedNodeId,
  onGraphChange,
  onSelectNode,
}: Props) {
  const [zoom, setZoom] = useState(0.8);
  const viewportRef = useRef<HTMLDivElement>(null);
  const layout = useMemo(() => layoutPipelineGraph(graph), [graph]);
  const outputs = useMemo(() => graphOutputs(graph), [graph]);

  function updateNode(nodeId: string, update: (node: PipelineGraphNode) => PipelineGraphNode) {
    onGraphChange({
      nodes: graph.nodes.map((node) => (node.id === nodeId ? update(node) : node)),
    });
  }

  function centerGraph() {
    const viewport = viewportRef.current;
    if (!viewport) return;
    viewport.scrollTo({
      left: 0,
      top: Math.max(0, layout.input.y * zoom - 210),
      behavior: "smooth",
    });
  }

  return (
    <div className="pipeline-flow-wrap pipeline-graph-wrap">
      <div className="pipeline-flow-toolbar pipeline-graph-toolbar">
        <div>
          <span className="pipeline-live-dot" aria-hidden="true" />
          <strong>Graph Field</strong>
          <span className="muted">
            {graph.nodes.length} nodes · {outputs.length} outputs · shared execution
          </span>
        </div>
        <div className="graph-zoom-controls" aria-label="Graph display size">
          <button type="button" onClick={() => setZoom(0.65)} aria-pressed={zoom === 0.65}>
            Compact
          </button>
          <button type="button" onClick={() => setZoom(0.8)} aria-pressed={zoom === 0.8}>
            Medium
          </button>
          <button type="button" onClick={() => setZoom(1)} aria-pressed={zoom === 1}>
            100%
          </button>
          <button type="button" onClick={centerGraph}>Center</button>
        </div>
      </div>

      <div className="pipeline-graph-workbench">
        <PipelineGraphCanvas
          algorithmsById={algorithmsById}
          graph={graph}
          layout={layout}
          outputs={outputs}
          selectedNodeId={selectedNodeId}
          viewportRef={viewportRef}
          zoom={zoom}
          onSelectNode={onSelectNode}
          onToggleNode={(nodeId) =>
            updateNode(nodeId, (node) => ({ ...node, enabled: !node.enabled }))
          }
        />
        <PipelineGraphInspector
          algorithmsById={algorithmsById}
          algorithms={algorithms}
          graph={graph}
          selectedNodeId={selectedNodeId}
          onGraphChange={onGraphChange}
          onSelectNode={onSelectNode}
        />
      </div>
    </div>
  );
}
