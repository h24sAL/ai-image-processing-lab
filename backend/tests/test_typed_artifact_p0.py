from __future__ import annotations

import numpy as np
import pytest

from app.core.algorithms import get_registry
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.types import artifact_from_ndarray
from app.core.pipeline import PipelineEngine, PipelineStep


def test_frangi_keeps_float_until_evaluation() -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    result = PipelineEngine().execute(
        image,
        [PipelineStep("frangi_vessel", {"scale_min": 1, "scale_max": 2, "scale_step": 1})],
        keep_intermediates=False,
    )
    art = result.output_artifact
    assert art.kind == ArtifactKind.VESSELNESS_MAP
    assert art.data is not None
    assert np.issubdtype(art.data.dtype, np.floating)
    assert art.dtype.startswith("float")
    # Preview may be uint8, raw must remain float
    assert result.output_image.dtype == np.uint8


def test_watershed_preserves_label_ids() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:28, 8:28] = 40
    image[36:56, 36:56] = 40
    result = PipelineEngine().execute(
        image,
        [PipelineStep("watershed_segmentation", {})],
        keep_intermediates=False,
    )
    art = result.output_artifact
    assert art.kind == ArtifactKind.LABEL_MAP
    assert art.data is not None
    labels = np.unique(art.data)
    assert labels.min() >= 0
    assert len(labels) >= 2
    assert "label_ids" in art.metadata


def test_detection_keeps_score_and_class() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[20:50, 20:50] = 255
    result = PipelineEngine().execute(
        image,
        [PipelineStep("contour_detection", {"min_area": 50})],
        keep_intermediates=False,
    )
    art = result.output_artifact
    assert art.kind == ArtifactKind.DETECTIONS
    assert art.detections
    det = art.detections[0]
    assert det.class_id
    assert 0.0 <= det.score <= 1.0


def test_invalid_artifact_connection_rejected_before_execute() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    # Force DETECTIONS then Frangi (Frangi does not accept DETECTIONS)
    engine = PipelineEngine()
    with pytest.raises((ValueError, RuntimeError)):
        engine.execute(
            image,
            [
                PipelineStep("contour_detection", {"min_area": 10}),
                PipelineStep("frangi_vessel", {}),
            ],
            keep_intermediates=False,
        )


def test_algorithm_metadata_includes_types() -> None:
    meta = get_registry().get("frangi_vessel").to_metadata()
    assert meta["output_type"] == "VESSELNESS_MAP"
    assert "IMAGE_COLOR" in meta["input_types"]
