from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.image_io import image_to_base64_png
from app.main import app
from app.api.routes import studies as studies_routes
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_execution_service import StudyExecutionService
from app.services.study_store import StudyStore


def _make_stores(tmp_path: Path):
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")
    return assets, datasets, studies, runs


def _png_b64(color: int) -> str:
    image = np.full((32, 32, 3), color, dtype=np.uint8)
    return image_to_base64_png(image)


def test_search_generates_validation_selects_full_pool(tmp_path: Path) -> None:
    assets, datasets, studies, runs = _make_stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds",
            "description": "",
            "annotation_version": "1",
            "items": [
                {"id": f"img-{i}", "image_base64": _png_b64(color)}
                for i, color in enumerate([40, 80, 120, 160, 200])
            ],
        }
    )
    study = studies.create(
        {
            "name": "s1",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "strategy": "random",
            "metrics": ["noise_estimate", "edge_preservation"],
            "weights": {"noise_reduction": 0.5, "edge_preservation": 0.5},
            "seeds": [1],
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
            "max_candidates": 3,
            "max_trials_per_template": 1,
            "preview_max_side": 64,
            "full_res_refine": False,
        }
    )
    service = StudyExecutionService(
        datasets=datasets,
        studies=studies,
        runs=runs,
        assets=assets,
    )
    out = service.execute_study(study["id"])
    assert len(out) == 1
    run = out[0]
    assert run["selection_basis"]["method"] == "mean_validation_score_over_full_candidate_pool"
    assert "validation_score" in run["selection_basis"]
    matrix = run["validation_matrix"]
    signatures = {row["signature"] for row in matrix}
    images = {row["image_id"] for row in matrix}
    assert len(matrix) == len(signatures) * len(images)
    assert run["manifest"]["candidate_pool"]
    assert run["manifest"]["selection_basis"]["validation_score"] is not None


def test_test_lock_forbids_weight_patch(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _make_stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds2",
            "description": "",
            "items": [
                {"id": "a", "image_base64": _png_b64(90)},
                {"id": "b", "image_base64": _png_b64(100)},
                {"id": "c", "image_base64": _png_b64(110)},
            ],
        }
    )
    study = studies.create(
        {
            "name": "locked",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "strategy": "random",
            "seeds": [2],
            "split_policy": {
                "search_ratio": 0.34,
                "validation_ratio": 0.33,
                "test_ratio": 0.33,
                "seed": 2,
            },
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "preview_max_side": 64,
            "full_res_refine": False,
            "lock_test_results": True,
        }
    )
    monkeypatch.setattr(studies_routes, "StudyStore", lambda: studies)
    client = TestClient(app)
    response = client.patch(f"/api/studies/{study['id']}", json={"weights": {"noise_reduction": 1.0}})
    assert response.status_code in (400, 409)
