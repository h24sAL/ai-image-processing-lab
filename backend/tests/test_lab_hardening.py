from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.evaluation.supervised import BBox, detection_metrics, mask_metrics
from app.core.optimization.engine import OptimizationEngine
from app.main import app
from app.services.experiment_store import ExperimentStore

client = TestClient(app)


def _encode_png(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_mask_metrics_perfect() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    m = mask_metrics(mask, mask)
    assert m["f1"] == 1.0
    assert m["iou"] == 1.0


def test_detection_metrics_matching() -> None:
    gt = [BBox(10, 10, 20, 20)]
    pred = [BBox(12, 12, 20, 20, confidence=0.9)]
    m = detection_metrics(pred, gt, iou_threshold=0.3)
    assert m["f1"] > 0.5
    assert m["map"] > 0.0


def test_ground_truth_api() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:30, 5:30] = 255
    response = client.post(
        "/api/ground-truth/evaluate",
        json={
            "prediction_base64": _encode_png(mask),
            "ground_truth_mask_base64": _encode_png(mask),
        },
    )
    assert response.status_code == 200
    assert response.json()["metrics"]["f1"] == 1.0


def test_optimize_preview_and_gt(sample_bgr: np.ndarray) -> None:
    # Make a larger image to force preview downscale
    big = cv2.resize(sample_bgr, (800, 800), interpolation=cv2.INTER_LINEAR)
    gt = np.zeros((800, 800), dtype=np.uint8)
    gt[200:600, 200:600] = 255
    engine = OptimizationEngine()
    result = engine.optimize(
        big,
        "binarization",
        strategy="random",
        max_candidates=2,
        max_trials_per_template=1,
        seed=1,
        preview_max_side=256,
        full_res_refine=True,
        ground_truth_mask=gt,
    )
    assert result.preview_max_side == 256
    assert result.candidates
    assert any("f1" in c.metrics for c in result.candidates if c.error is None)


def test_experiment_hash_diff_export(tmp_path: Path, sample_bgr: np.ndarray) -> None:
    from app.services.asset_store import AssetStore

    store = ExperimentStore(root=tmp_path / "exp", assets=AssetStore(tmp_path / "assets"))
    b64 = _encode_png(sample_bgr)
    a = store.create(
        {
            "name": "A",
            "goal_id": "edge_detection",
            "strategy": "random",
            "weights": {},
            "image_base64": b64,
            "candidates": [
                {
                    "name": "Candidate 1",
                    "template": ["median"],
                    "steps": [],
                    "output_base64": b64,
                    "total_elapsed_ms": 1.0,
                    "evaluation": {"metrics": {"f1": 0.5, "ssim": 0.8}, "notes": []},
                    "objective_scores": {},
                    "weighted_score": 70.0,
                    "is_pareto_optimal": True,
                }
            ],
            "pareto_front": ["Candidate 1"],
            "best_by_weighted_score": "Candidate 1",
            "best_weighted_score": 70.0,
        }
    )
    b = store.create(
        {
            "name": "B",
            "goal_id": "edge_detection",
            "strategy": "random",
            "weights": {},
            "image_base64": b64,
            "candidates": [
                {
                    "name": "Candidate 1",
                    "template": ["gaussian"],
                    "steps": [],
                    "output_base64": b64,
                    "total_elapsed_ms": 2.0,
                    "evaluation": {"metrics": {"f1": 0.8, "ssim": 0.7}, "notes": []},
                    "objective_scores": {},
                    "weighted_score": 85.0,
                    "is_pareto_optimal": True,
                }
            ],
            "pareto_front": ["Candidate 1"],
            "best_by_weighted_score": "Candidate 1",
            "best_weighted_score": 85.0,
        }
    )
    raw = store.get(a["id"], hydrate=False)
    assert "image_hash" in raw
    assert "image_base64" not in raw
    diff = store.diff(a["id"], b["id"])
    assert diff["score_delta"]["delta"] == 15.0
    assert diff["same_input_image"] is True
    zipped = store.export_zip(a["id"])
    assert len(zipped) > 100
    imported = store.import_zip(zipped)
    assert imported["id"] != a["id"]


def test_models_bootstrap() -> None:
    response = client.post("/api/models/bootstrap")
    assert response.status_code == 200
    body = response.json()
    assert body["manifest"]["builtin"]["contour_detection"] is True
    assert "capabilities" in body
    status = client.get("/api/models/status")
    assert status.status_code == 200


def test_builtin_model_algorithms_listed() -> None:
    response = client.get("/api/algorithms")
    ids = {item["id"] for item in response.json()}
    assert "haar_cascade" in ids
    assert "hog_people" in ids
