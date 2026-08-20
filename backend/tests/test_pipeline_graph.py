from __future__ import annotations

import numpy as np

from app.core.pipeline import PipelineEngine, PipelineStep
from app.core.pipeline_graph import (
    PipelineGraphEngine,
    PipelineGraphNode,
    PipelineGraphOutput,
)


class CountingPipelineEngine(PipelineEngine):
    def __init__(self) -> None:
        super().__init__()
        self.execution_count = 0

    def execute(self, *args, **kwargs):
        self.execution_count += 1
        return super().execute(*args, **kwargs)

    def execute_from_artifact(self, *args, **kwargs):
        self.execution_count += 1
        return super().execute_from_artifact(*args, **kwargs)


def test_shared_parent_executes_once_for_two_outputs() -> None:
    pipeline_engine = CountingPipelineEngine()
    graph_engine = PipelineGraphEngine(pipeline_engine)
    nodes = [
        PipelineGraphNode(
            node_id="gray",
            parent_id=None,
            step=PipelineStep(algorithm_id="grayscale"),
        ),
        PipelineGraphNode(
            node_id="smooth",
            parent_id="gray",
            step=PipelineStep(
                algorithm_id="gaussian",
                parameters={"kernel_size": 3, "sigma_x": 1.0, "sigma_y": 1.0},
            ),
        ),
        PipelineGraphNode(
            node_id="edges",
            parent_id="gray",
            step=PipelineStep(
                algorithm_id="canny",
                parameters={
                    "threshold_low": 50,
                    "threshold_high": 150,
                    "aperture_size": 3,
                },
            ),
        ),
    ]
    outputs = [
        PipelineGraphOutput(node_id="smooth", name="Smooth"),
        PipelineGraphOutput(node_id="edges", name="Edges"),
    ]
    image = np.random.default_rng(7).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)

    result = graph_engine.execute(image, nodes, outputs)

    assert result.executed_node_count == 3
    assert pipeline_engine.execution_count == 3
    assert [output.name for output in result.outputs] == ["Smooth", "Edges"]
    assert [len(output.path_results) for output in result.outputs] == [2, 2]
