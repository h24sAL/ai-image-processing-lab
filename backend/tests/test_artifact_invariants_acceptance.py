"""Acceptance tests for TypedArtifact detection invariants and NaN policy."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.types import (
    Detection,
    TypedArtifact,
    artifact_from_detections,
    artifact_from_ndarray,
    validate_detections,
)


def test_detection_score_bounds() -> None:
    with pytest.raises(ValueError, match="score"):
        artifact_from_detections(
            [Detection(x=1, y=1, w=2, h=2, score=1.5, class_id="a")],
            reference_shape=(16, 16),
        )
    with pytest.raises(ValueError, match="score"):
        artifact_from_detections(
            [Detection(x=1, y=1, w=2, h=2, score=-0.1, class_id="a")],
            reference_shape=(16, 16),
        )


def test_detection_empty_class_id() -> None:
    with pytest.raises(ValueError, match="class_id"):
        artifact_from_detections(
            [Detection(x=1, y=1, w=2, h=2, score=0.5, class_id="")],
            reference_shape=(16, 16),
        )
    with pytest.raises(ValueError, match="class_id"):
        artifact_from_detections(
            [Detection(x=1, y=1, w=2, h=2, score=0.5, class_id="   ")],
            reference_shape=(16, 16),
        )


def test_detection_nonfinite_and_nonpositive_box() -> None:
    with pytest.raises(ValueError, match="finite"):
        artifact_from_detections(
            [Detection(x=math.nan, y=1, w=2, h=2, score=0.5, class_id="a")],
            reference_shape=(16, 16),
        )
    with pytest.raises(ValueError, match="w and h"):
        artifact_from_detections(
            [Detection(x=1, y=1, w=0, h=2, score=0.5, class_id="a")],
            reference_shape=(16, 16),
        )


def test_detection_oob_error_default() -> None:
    with pytest.raises(ValueError, match="outside"):
        artifact_from_detections(
            [Detection(x=10, y=10, w=20, h=5, score=0.9, class_id="obj")],
            reference_shape=(16, 16),
        )


def test_detection_oob_clip_records_original() -> None:
    det = Detection(x=10, y=10, w=20, h=5, score=0.9, class_id="obj")
    art = artifact_from_detections(
        [det],
        reference_shape=(16, 16),
        out_of_bounds_policy="clip",
    )
    assert art.metadata["out_of_bounds_policy"] == "clip"
    clipped = art.metadata["clipped_detections"]
    assert len(clipped) == 1
    assert clipped[0]["original"] == {"x": 10.0, "y": 10.0, "w": 20.0, "h": 5.0}
    assert clipped[0]["clipped"]["x"] == 10.0
    assert clipped[0]["clipped"]["w"] == 6.0  # clipped to width 16
    assert art.detections[0].w == 6.0
    assert art.detections[0].x + art.detections[0].w <= 16


def test_validate_detections_helper_error_policy() -> None:
    dets = [Detection(x=-1, y=0, w=4, h=4, score=1.0, class_id="a")]
    with pytest.raises(ValueError, match="outside"):
        validate_detections(dets, (8, 8), "error")


def test_nan_replace_zero_counts() -> None:
    arr = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=np.float64)
    art = artifact_from_ndarray(
        arr,
        kind=ArtifactKind.VESSELNESS_MAP,
        metadata={"nan_inf_policy": "replace_zero"},
    )
    assert art.metadata["nan_count"] == 1
    assert art.metadata["inf_count"] == 2
    assert art.metadata["nan_inf_replaced_count"] == 3
    assert np.all(np.isfinite(art.data))
    assert float(art.data[0, 1]) == 0.0
    assert float(art.data[1, 0]) == 0.0
    assert float(art.data[1, 1]) == 0.0


def test_nan_allow_forbidden() -> None:
    arr = np.array([[np.nan]], dtype=np.float64)
    with pytest.raises(ValueError, match="allow is forbidden"):
        TypedArtifact(
            kind=ArtifactKind.VESSELNESS_MAP,
            data=arr,
            metadata={"nan_inf_policy": "allow"},
        )
