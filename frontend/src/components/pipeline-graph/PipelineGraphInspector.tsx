import { useEffect, useMemo, useState } from "react";
import type { Algorithm, PipelineGraph, PipelineGraphNode } from "../../types";
import {
  createGraphNode,
  graphChildren,
  graphDescendantIds,
  graphLeafNodes,
  graphOutputs,
  MAX_GRAPH_OUTPUTS,
  removeGraphSubtree,
  reparentGraphNode,
} from "../../utils/pipelineGraph";
import { ParameterForm } from "../ParameterForm";

interface Props {
  algorithmsById: Record<string, Algorithm>;
  algorithms: Algorithm[];
  graph: PipelineGraph;
  selectedNodeId: string | null;
  onGraphChange: (graph: PipelineGraph) => void;
  onSelectNode: (nodeId: string | null) => void;
}

export function PipelineGraphInspector({
  algorithmsById,
  algorithms,
  graph,
  selectedNodeId,
  onGraphChange,
  onSelectNode,
}: Props) {
  const [algorithmToAdd, setAlgorithmToAdd] = useState("");
  const selectedNode = graph.nodes.find((node) => node.id === selectedNodeId) ?? null;
  const selectedAlgorithm = selectedNode
    ? algorithmsById[selectedNode.algorithm_id]
    : undefined;
  const children = graphChildren(graph, selectedNodeId);
  const descendants = selectedNodeId ? graphDescendantIds(graph, selectedNodeId) : new Set<string>();
  const leaves = useMemo(() => new Set(graphLeafNodes(graph).map((node) => node.id)), [graph]);
  const outputCount = useMemo(() => graphOutputs(graph).length, [graph]);
  const outputLimitReached = outputCount >= MAX_GRAPH_OUTPUTS && children.length > 0;
  const groupedAlgorithms = useMemo(
    () =>
      algorithms.reduce<Record<string, Algorithm[]>>((groups, algorithm) => {
        (groups[algorithm.category] ??= []).push(algorithm);
        return groups;
      }, {}),
    [algorithms],
  );

  useEffect(() => {
    if (!algorithmToAdd && algorithms[0]) setAlgorithmToAdd(algorithms[0].id);
  }, [algorithmToAdd, algorithms]);

  function updateNode(nodeId: string, update: (node: PipelineGraphNode) => PipelineGraphNode) {
    onGraphChange({
      nodes: graph.nodes.map((node) => (node.id === nodeId ? update(node) : node)),
    });
  }

  function addMethod() {
    const algorithm = algorithmsById[algorithmToAdd];
    if (!algorithm) return;
    const node = createGraphNode(algorithm, selectedNodeId);
    onGraphChange({ nodes: [...graph.nodes, node] });
    onSelectNode(node.id);
  }

  return (
    <aside className="pipeline-inspector graph-inspector" aria-label="Graph node inspector">
      <header>
        <span>{selectedNode ? "Node inspector" : "Input inspector"}</span>
        <strong>{selectedAlgorithm?.name ?? "Input"}</strong>
      </header>

      <section className="graph-method-picker">
        <label className="field">
          <span>{children.length > 0 ? "Add another branch" : "Add next method"}</span>
          <select value={algorithmToAdd} onChange={(event) => setAlgorithmToAdd(event.target.value)}>
            {Object.entries(groupedAlgorithms).map(([category, items]) => (
              <optgroup key={category} label={category}>
                {items.map((algorithm) => (
                  <option key={algorithm.id} value={algorithm.id}>
                    {algorithm.name}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="primary"
          disabled={!algorithmToAdd || outputLimitReached}
          onClick={addMethod}
        >
          {children.length > 0 ? "+ Add Branch" : "+ Add Method"}
        </button>
        <p>
          Parent: <strong>{selectedAlgorithm?.name ?? "Input"}</strong>
        </p>
        {outputLimitReached && <p className="value-danger">Output上限は{MAX_GRAPH_OUTPUTS}です。</p>}
      </section>

      {selectedNode && selectedAlgorithm && (
        <>
          <div className="pipeline-inspector__selection">
            <span>
              {children.length} children · {leaves.has(selectedNode.id) ? "Output node" : "Shared node"}
            </span>
            <strong>{selectedAlgorithm.name}</strong>
            <small>{selectedAlgorithm.description}</small>
          </div>

          <label className="field graph-parent-field">
            <span>Parent connection</span>
            <select
              value={selectedNode.parent_id ?? "input"}
              onChange={(event) => {
                const parentId = event.target.value === "input" ? null : event.target.value;
                onGraphChange(reparentGraphNode(graph, selectedNode.id, parentId));
              }}
            >
              <option value="input">Input</option>
              {graph.nodes
                .filter((node) => node.id !== selectedNode.id && !descendants.has(node.id))
                .map((node) => (
                  <option key={node.id} value={node.id}>
                    {algorithmsById[node.algorithm_id]?.name ?? node.algorithm_id}
                  </option>
                ))}
            </select>
          </label>

          {leaves.has(selectedNode.id) && (
            <label className="field">
              <span>Output name</span>
              <input
                value={selectedNode.output_name ?? ""}
                placeholder="Output name"
                onChange={(event) =>
                  updateNode(selectedNode.id, (node) => ({
                    ...node,
                    output_name: event.target.value,
                  }))
                }
              />
            </label>
          )}

          <div className="graph-parameter-section">
            <h4>Parameters</h4>
            <ParameterForm
              algorithm={selectedAlgorithm}
              values={selectedNode.parameters}
              onChange={(name, value) =>
                updateNode(selectedNode.id, (node) => ({
                  ...node,
                  parameters: { ...node.parameters, [name]: value },
                }))
              }
            />
          </div>

          <button
            type="button"
            className="danger graph-delete-subtree"
            onClick={() => {
              const count = descendants.size + 1;
              if (!window.confirm(`このNode以下の${count}個を削除しますか？`)) return;
              onGraphChange(removeGraphSubtree(graph, selectedNode.id));
              onSelectNode(selectedNode.parent_id);
            }}
          >
            Delete node{descendants.size > 0 ? ` + ${descendants.size} descendants` : ""}
          </button>
        </>
      )}
    </aside>
  );
}
