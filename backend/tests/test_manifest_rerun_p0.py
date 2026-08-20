from __future__ import annotations

from pathlib import Path

import numpy as np

from app.core.image_io import image_to_base64_png
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_execution_service import StudyExecutionService
from app.services.study_store import StudyStore


def test_rerun_from_manifest_reproduces_pipeline(tmp_path: Path) -> None:
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")

    dataset = datasets.create(
        {
            "name": "manifest-ds",
            "description": "",
            "items": [
                {"id": f"i{i}", "image_base64": image_to_base64_png(np.full((28, 28, 3), c, dtype=np.uint8))}
                for i, c in enumerate([30, 90, 150, 210])
            ],
        }
    )
    study = studies.create(
        {
            "name": "manifest-study",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "strategy": "random",
            "seeds": [7],
            "split_policy": {
                "search_ratio": 0.5,
                "validation_ratio": 0.25,
                "test_ratio": 0.25,
                "seed": 7,
            },
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "preview_max_side": 64,
            "full_res_refine": False,
        }
    )
    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    first = service.execute_study(study["id"])[0]
    assert first["manifest"]["selected_pipeline"]
    assert first["manifest"]["metrics"] is not None
    assert "opencv_threads" in first["manifest"]
    assert first["manifest"]["timing_ms"]["process"] >= 0

    second = service.execute_study(study["id"], rerun_from_manifest=first["id"])[0]
    assert second["manifest"]["selected_pipeline"] == first["manifest"]["selected_pipeline"]
    assert second["manifest"]["assignments"] == first["manifest"]["assignments"]
    assert second["selection_basis"]["rerun_from_manifest"] == first["id"]
