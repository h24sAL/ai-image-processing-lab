import type { Algorithm, PipelineGraph } from "../types";
import { PipelineFlow } from "./PipelineFlow";

interface Props {
  algorithms: Algorithm[];
  graph: PipelineGraph;
  selectedNodeId: string | null;
  onGraphChange: (graph: PipelineGraph) => void;
  onSelectNode: (nodeId: string | null) => void;
}

export function PipelineBuilder({
  algorithms,
  graph,
  selectedNodeId,
  onGraphChange,
  onSelectNode,
}: Props) {
  const algorithmsById = Object.fromEntries(
    algorithms.map((algorithm) => [algorithm.id, algorithm]),
  );

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Pipeline Graph Builder</h2>
        <p>任意Nodeを選択して子Methodを追加し、共有処理から複数Outputへ分岐</p>
      </header>
      <PipelineFlow
        algorithmsById={algorithmsById}
        algorithms={algorithms}
        graph={graph}
        selectedNodeId={selectedNodeId}
        onGraphChange={onGraphChange}
        onSelectNode={onSelectNode}
      />
      <p className="pipeline-graph-help">
        操作: InputまたはMethodを選択 → 右側で「Add Method / Add Branch」。Nodeを選び直して複数回追加すると分岐します。
        Parent connectionを変更すると既存Nodeを別の枝へ接続できます。
      </p>
    </section>
  );
}
