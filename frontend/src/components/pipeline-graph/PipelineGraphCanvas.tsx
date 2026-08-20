import type { RefObject } from "react";
import type {
  Algorithm,
  PipelineGraph,
  PipelineGraphOutput,
} from "../../types";
import type { PipelineGraphLayout } from "../../utils/pipelineGraph";

interface Props {
  algorithmsById: Record<string, Algorithm>;
  graph: PipelineGraph;
  layout: PipelineGraphLayout;
  outputs: PipelineGraphOutput[];
  selectedNodeId: string | null;
  viewportRef: RefObject<HTMLDivElement | null>;
  zoom: number;
  onSelectNode: (nodeId: string | null) => void;
  onToggleNode: (nodeId: string) => void;
}

const NODE_WIDTH = 178;
const NODE_HEIGHT = 158;

function parameterSummary(parameters: Record<string, unknown>): string {
  const entries = Object.entries(parameters);
  if (entries.length === 0) return "default parameters";
  return entries
    .slice(0, 2)
    .map(([key, value]) => `${key}=${String(value)}`)
    .join(" · ");
}

function edgePath(sourceX: number, sourceY: number, targetX: number, targetY: number): string {
  const bend = Math.max(45, (targetX - sourceX) * 0.48);
  return `M ${sourceX} ${sourceY} C ${sourceX + bend} ${sourceY}, ${
    targetX - bend
  } ${targetY}, ${targetX} ${targetY}`;
}

export function PipelineGraphCanvas({
  algorithmsById,
  graph,
  layout,
  outputs,
  selectedNodeId,
  viewportRef,
  zoom,
  onSelectNode,
  onToggleNode,
}: Props) {
  const childCounts = new Map<string | null, number>();
  for (const node of graph.nodes) {
    childCounts.set(node.parent_id, (childCounts.get(node.parent_id) ?? 0) + 1);
  }

  return (
    <div
      ref={viewportRef}
      className="pipeline-graph-viewport"
      aria-label="Branching pipeline graph editor"
    >
      <div
        className="pipeline-graph-scaler"
        style={{ width: layout.width * zoom, height: layout.height * zoom }}
      >
        <div
          className="pipeline-graph-surface"
          style={{
            width: layout.width,
            height: layout.height,
            transform: `scale(${zoom})`,
          }}
        >
          <svg
            className="pipeline-graph-edges"
            width={layout.width}
            height={layout.height}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            aria-hidden="true"
          >
            {graph.nodes.map((node) => {
              const target = layout.nodes[node.id];
              if (!target) return null;
              const parent = node.parent_id ? layout.nodes[node.parent_id] : null;
              const sourceX = parent ? parent.x + NODE_WIDTH : layout.input.x + 92;
              const sourceY = parent ? parent.y + NODE_HEIGHT / 2 : layout.input.y + 52;
              const targetY = target.y + NODE_HEIGHT / 2;
              const path = edgePath(sourceX, sourceY, target.x, targetY);
              return (
                <g key={`edge-${node.id}`}>
                  <path className="pipeline-graph-edge pipeline-graph-edge--halo" d={path} />
                  <path className="pipeline-graph-edge" d={path} />
                  <circle className="pipeline-graph-packet" r="4">
                    <animateMotion
                      dur={`${1.7 + (node.id.charCodeAt(0) % 5) * 0.13}s`}
                      repeatCount="indefinite"
                      path={path}
                    />
                  </circle>
                </g>
              );
            })}
            {outputs.map((output) => {
              const nodePoint = layout.nodes[output.nodeId];
              const outputPoint = layout.outputs[output.nodeId];
              if (!nodePoint || !outputPoint) return null;
              return (
                <path
                  key={`output-edge-${output.nodeId}`}
                  className="pipeline-graph-edge pipeline-graph-edge--output"
                  d={edgePath(
                    nodePoint.x + NODE_WIDTH,
                    nodePoint.y + NODE_HEIGHT / 2,
                    outputPoint.x,
                    outputPoint.y + 36,
                  )}
                />
              );
            })}
          </svg>

          <button
            type="button"
            className={`graph-input-node ${selectedNodeId == null ? "graph-input-node--selected" : ""}`}
            style={{ left: layout.input.x, top: layout.input.y }}
            onClick={() => onSelectNode(null)}
          >
            <span className="flow-terminal__port" />
            <small>SOURCE</small>
            <strong>Input</strong>
            <span>{childCounts.get(null) ?? 0} branches</span>
          </button>

          {graph.nodes.map((node, index) => {
            const point = layout.nodes[node.id];
            const algorithm = algorithmsById[node.algorithm_id];
            const childCount = childCounts.get(node.id) ?? 0;
            const selected = selectedNodeId === node.id;
            if (!point) return null;
            return (
              <article
                key={node.id}
                className={`graph-method-node ${selected ? "graph-method-node--selected" : ""} ${
                  node.enabled ? "" : "graph-method-node--disabled"
                }`}
                style={{ left: point.x, top: point.y }}
                tabIndex={0}
                onClick={() => onSelectNode(node.id)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    onSelectNode(node.id);
                  }
                }}
              >
                <div className="flow-node__ports" aria-hidden="true">
                  <span />
                  <span />
                </div>
                <div className="graph-method-node__header">
                  <span className="flow-node__index">{String(index + 1).padStart(2, "0")}</span>
                  <span className="flow-node__category">
                    {algorithm?.category ?? "Algorithm"}
                  </span>
                  {childCount > 1 && <span className="graph-branch-count">{childCount}×</span>}
                </div>
                <strong>{algorithm?.name ?? node.algorithm_id}</strong>
                <code title={JSON.stringify(node.parameters)}>
                  {parameterSummary(node.parameters)}
                </code>
                <div className="graph-method-node__actions">
                  <button
                    type="button"
                    onClick={(event) => {
                      event.stopPropagation();
                      onSelectNode(node.id);
                    }}
                    title="このNodeから分岐を追加"
                  >
                    + Branch
                  </button>
                  <button
                    type="button"
                    className={node.enabled ? "graph-node-enabled" : ""}
                    onClick={(event) => {
                      event.stopPropagation();
                      onToggleNode(node.id);
                    }}
                    aria-pressed={node.enabled}
                  >
                    {node.enabled ? "ON" : "OFF"}
                  </button>
                </div>
              </article>
            );
          })}

          {outputs.map((output, index) => {
            const point = layout.outputs[output.nodeId];
            if (!point) return null;
            return (
              <button
                type="button"
                key={output.id}
                className="graph-output-node"
                style={{ left: point.x, top: point.y }}
                onClick={() => onSelectNode(output.nodeId)}
                title={`${output.steps.length} method path`}
              >
                <small>OUTPUT {index + 1}</small>
                <strong>{output.name}</strong>
                <span>{output.steps.length} methods</span>
              </button>
            );
          })}

          {graph.nodes.length === 0 && (
            <div className="graph-empty-hint">
              <strong>Inputが選択されています</strong>
              <span>右のMethod selectorから最初の処理を追加してください。</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
