"""Execution model for branching image-processing graphs."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from app.core.pipeline import PipelineEngine, PipelineExecutionResult, PipelineStep

MAX_GRAPH_NODES = 64
MAX_GRAPH_OUTPUTS = 16


@dataclass(frozen=True)
class PipelineGraphNode:
    node_id: str
    parent_id: str | None
    step: PipelineStep


@dataclass(frozen=True)
class PipelineGraphOutput:
    node_id: str
    name: str


@dataclass(frozen=True)
class PipelineGraphOutputResult:
    name: str
    node_id: str
    path_ids: list[str]
    path_results: list[PipelineExecutionResult]
    leaf_result: PipelineExecutionResult
    total_elapsed_ms: float


@dataclass(frozen=True)
class PipelineGraphExecutionResult:
    outputs: list[PipelineGraphOutputResult]
    executed_node_count: int


class PipelineGraphEngine:
    """Execute each graph node once and share typed artifacts across children."""

    def __init__(self, pipeline_engine: PipelineEngine | None = None) -> None:
        self.pipeline_engine = pipeline_engine or PipelineEngine()

    def validate(
        self,
        nodes: list[PipelineGraphNode],
        outputs: list[PipelineGraphOutput],
    ) -> dict[str, PipelineGraphNode]:
        if not nodes:
            raise ValueError("Pipeline graph requires at least one node")
        if len(nodes) > MAX_GRAPH_NODES:
            raise ValueError(f"Pipeline graph supports up to {MAX_GRAPH_NODES} nodes")
        if not outputs:
            raise ValueError("Pipeline graph requires at least one output")
        if len(outputs) > MAX_GRAPH_OUTPUTS:
            raise ValueError(
                f"Up to {MAX_GRAPH_OUTPUTS} graph outputs can be evaluated at once"
            )

        nodes_by_id = {node.node_id: node for node in nodes}
        if len(nodes_by_id) != len(nodes):
            raise ValueError("Pipeline graph node IDs must be unique")

        for node in nodes:
            if node.parent_id is not None and node.parent_id not in nodes_by_id:
                raise ValueError(
                    f"Node '{node.node_id}' references missing parent '{node.parent_id}'"
                )
            self.path_ids(node.node_id, nodes_by_id)
        for output in outputs:
            if output.node_id not in nodes_by_id:
                raise ValueError(f"Output '{output.name}' references a missing node")
        return nodes_by_id

    @staticmethod
    def path_ids(
        node_id: str,
        nodes_by_id: dict[str, PipelineGraphNode],
    ) -> list[str]:
        path: list[str] = []
        visited: set[str] = set()
        current_id: str | None = node_id
        while current_id is not None:
            if current_id in visited:
                raise ValueError("Pipeline graph contains a cycle")
            visited.add(current_id)
            node = nodes_by_id.get(current_id)
            if node is None:
                raise ValueError(f"Pipeline graph references missing node '{current_id}'")
            path.append(current_id)
            current_id = node.parent_id
        return list(reversed(path))

    def execute(
        self,
        image: np.ndarray,
        nodes: list[PipelineGraphNode],
        outputs: list[PipelineGraphOutput],
        *,
        keep_intermediates: bool = True,
    ) -> PipelineGraphExecutionResult:
        nodes_by_id = self.validate(nodes, outputs)
        executions: dict[str, PipelineExecutionResult] = {}

        def execute_node(node_id: str) -> PipelineExecutionResult:
            cached = executions.get(node_id)
            if cached is not None:
                return cached
            node = nodes_by_id[node_id]
            if node.parent_id is None:
                result = self.pipeline_engine.execute(
                    image,
                    [node.step],
                    keep_intermediates=keep_intermediates,
                )
            else:
                parent_result = execute_node(node.parent_id)
                result = self.pipeline_engine.execute_from_artifact(
                    copy.deepcopy(parent_result.output_artifact),
                    [node.step],
                    keep_intermediates=keep_intermediates,
                )
            executions[node_id] = result
            return result

        output_results: list[PipelineGraphOutputResult] = []
        for output in outputs:
            path_ids = self.path_ids(output.node_id, nodes_by_id)
            path_results = [execute_node(node_id) for node_id in path_ids]
            output_results.append(
                PipelineGraphOutputResult(
                    name=output.name,
                    node_id=output.node_id,
                    path_ids=path_ids,
                    path_results=path_results,
                    leaf_result=path_results[-1],
                    total_elapsed_ms=sum(result.total_elapsed_ms for result in path_results),
                )
            )

        return PipelineGraphExecutionResult(
            outputs=output_results,
            executed_node_count=len(executions),
        )
