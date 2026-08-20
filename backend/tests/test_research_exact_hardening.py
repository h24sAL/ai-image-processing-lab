"""research_strict pipeline + TypedArtifact invariants + manifest rerun."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.core.algorithms.registry import get_registry
from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.types import TypedArtifact, artifact_from_detections, artifact_from_ndarray
from app.core.pipeline import PipelineEngine, PipelineStep
from app.core.pipeline_mode import ExecutionMode
from app.core.image_io import image_to_base64_png
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_execution_service import StudyExecutionService
from app.services.study_store import StudyStore


def test_typed_artifact_mask_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="MASK_BINARY"):
        TypedArtifact(kind=ArtifactKind.MASK_BINARY, data=np.array([[0, 128]], dtype=np.uint8))


def test_typed_artifact_label_requires_int() -> None:
    with pytest.raises(ValueError, match="LABEL_MAP"):
        TypedArtifact(kind=ArtifactKind.LABEL_MAP, data=np.zeros((2, 2), dtype=np.float32))


def test_typed_artifact_edge_requires_float() -> None:
    with pytest.raises(ValueError, match="EDGE_RESPONSE"):
        TypedArtifact(kind=ArtifactKind.EDGE_RESPONSE, data=np.zeros((2, 2), dtype=np.uint8))


def test_detections_forbid_data_array() -> None:
    with pytest.raises(ValueError, match="data=None"):
        TypedArtifact(
            kind=ArtifactKind.DETECTIONS,
            data=np.zeros((8, 8, 3), dtype=np.uint8),
            detections=[],
            shape=(8, 8),
        )
    art = artifact_from_detections([], reference_shape=(8, 8))
    assert art.data is None


def test_nan_policy_metadata() -> None:
    arr = np.array([[1.0, np.nan]], dtype=np.float64)
    with pytest.raises(ValueError, match="NaN"):
        artifact_from_ndarray(arr, kind=ArtifactKind.VESSELNESS_MAP)
    with pytest.raises(ValueError, match="allow is forbidden"):
        artifact_from_ndarray(
            arr,
            kind=ArtifactKind.VESSELNESS_MAP,
            metadata={"nan_inf_policy": "allow"},
        )
    ok = artifact_from_ndarray(
        arr,
        kind=ArtifactKind.VESSELNESS_MAP,
        metadata={"nan_inf_policy": "replace_zero"},
    )
    assert ok.metadata["nan_inf_detected"] is True
    assert ok.metadata["nan_inf_policy"] == "replace_zero"
    assert ok.metadata["nan_inf_replaced_count"] == 1
    assert float(ok.data[0, 1]) == 0.0


def test_all_builtins_declare_types() -> None:
    for algo in get_registry().list_all():
        if getattr(algo, "source", "builtin") != "builtin":
            continue
        assert algo.types_declared is True, algo.id
        assert algo.input_types, algo.id
        assert algo.output_type is not None


def test_research_strict_frangi_threshold() -> None:
    engine = PipelineEngine(execution_mode=ExecutionMode.RESEARCH_STRICT)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[20:40, 10:50] = (40, 180, 40)
    result = engine.execute(
        image,
        [
            PipelineStep("frangi_vessel", {"scale_min": 1.0, "scale_max": 3.0, "scale_step": 1.0}),
            PipelineStep("threshold", {"threshold": 30, "invert": False}),
        ],
    )
    assert result.execution_mode == "research_strict"
    assert result.output_artifact.kind == ArtifactKind.MASK_BINARY
    assert result.output_preview is not None
    assert result.output_artifact.data is not None
    assert result.step_artifact_manifest
    assert result.step_artifact_manifest[0]["output_artifact"]["kind"] == "VESSELNESS_MAP"


def test_research_strict_watershed() -> None:
    engine = PipelineEngine(execution_mode=ExecutionMode.RESEARCH_STRICT)
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[5:20, 5:20] = 200
    image[28:42, 28:42] = 200
    result = engine.execute(image, [PipelineStep("watershed_segmentation", {})])
    assert result.output_artifact.kind == ArtifactKind.LABEL_MAP
    assert np.issubdtype(result.output_artifact.data.dtype, np.integer)


def test_research_strict_detection() -> None:
    engine = PipelineEngine(execution_mode=ExecutionMode.RESEARCH_STRICT)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    cv_img = image.copy()
    import cv2

    cv2.rectangle(cv_img, (10, 10), (40, 40), (255, 255, 255), -1)
    result = engine.execute(cv_img, [PipelineStep("contour_detection", {})])
    assert result.output_artifact.kind == ArtifactKind.DETECTIONS
    assert result.output_artifact.data is None
    assert result.output_preview is not None


def test_research_strict_rejects_undeclared_plugin_like() -> None:
    from app.core.algorithms.base import BaseAlgorithm

    class Undeclared(BaseAlgorithm):
        id = "undeclared_tmp"
        name = "Undeclared"
        category = "Test"
        description = "compat only"
        parameters = []
        types_declared = False
        input_types = ()

        def apply(self, image, params):
            return image

    reg = get_registry()
    reg.register(Undeclared(), overwrite=True)
    try:
        engine = PipelineEngine(execution_mode=ExecutionMode.RESEARCH_STRICT)
        with pytest.raises((RuntimeError, ValueError), match="undeclared|research_strict"):
            engine.execute(
                np.zeros((8, 8, 3), dtype=np.uint8),
                [PipelineStep("undeclared_tmp", {})],
            )
    finally:
        reg.unregister("undeclared_tmp")


def test_manifest_rerun_compares_hashes(tmp_path: Path, monkeypatch) -> None:
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {
                    "id": f"i{i}",
                    "image_base64": image_to_base64_png(np.full((32, 32, 3), 40 + i * 10, dtype=np.uint8)),
                    "group_id": f"g{i}",
                }
                for i in range(5)
            ],
        }
    )
    study = studies.create(
        {
            "name": "repro",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [5],
            "preview_max_side": 64,
            "full_res_refine": False,
            "profile": "research_exact",
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 5,
            },
        }
    )
    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )

    def fake_search(**kwargs):
        return [
            {
                "signature": "A",
                "steps": [
                    {
                        "algorithm_id": "gaussian",
                        "parameters": {"kernel_size": 3, "sigma_x": 0.0, "sigma_y": 0.0},
                        "enabled": True,
                    }
                ],
                "search_probe_score": 0.5,
            }
        ]

    monkeypatch.setattr(service, "_generate_search_candidates", fake_search)
    primary = service.execute_study(study["id"])[0]
    primary_id = primary["id"]
    # Verification rerun must not overwrite primary
    verify = service.execute_study(study["id"], rerun_from_manifest=primary_id)[0]
    assert verify["run_kind"] == "reproducibility_verification"
    assert verify["rerun_of"] == primary_id
    cmp_ = verify["reproducibility_comparison"]
    assert cmp_["selected_pipeline_match"] is True
    assert "artifact_hash_mismatches" in cmp_
    sealed = studies.get(study["id"])
    assert sealed["lifecycle_state"] == "SEALED"
    assert primary_id in sealed["run_ids"]
    assert verify["id"] in sealed.get("verification_run_ids", [])
