from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _encode_png(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _dataset_payload() -> dict:
    base = np.zeros((32, 32, 3), dtype=np.uint8)
    base[8:24, 8:24] = 255
    darker = np.zeros((32, 32, 3), dtype=np.uint8)
    darker[10:22, 10:22] = 180
    return {
        "name": "stage2-demo",
        "description": "demo dataset",
        "annotation_version": "1",
        "items": [
            {
                "id": "img-a",
                "image_base64": _encode_png(base),
                "ground_truth_mask_base64": _encode_png(base),
                "group_id": "g1",
            },
            {
                "id": "img-b",
                "image_base64": _encode_png(darker),
                "ground_truth_mask_base64": _encode_png(darker),
                "group_id": "g2",
            },
            {
                "id": "img-c",
                "image_base64": _encode_png(base),
                "ground_truth_mask_base64": _encode_png(base),
                "group_id": "g3",
            },
        ],
    }


def test_dataset_split_study_run_and_export_flow() -> None:
    created = client.post("/api/datasets", json=_dataset_payload())
    assert created.status_code == 200
    dataset = created.json()
    assert dataset["dataset_hash"]

    split = client.post(
        f"/api/datasets/{dataset['id']}/split-preview",
        json={"search_ratio": 0.34, "validation_ratio": 0.33, "test_ratio": 0.33, "seed": 7},
    )
    assert split.status_code == 200
    preview = split.json()
    assert preview["group_leakage"] is False
    assert sum(preview["counts"].values()) == 3

    study = client.post(
        "/api/studies",
        json={
            "name": "study-demo",
            "dataset_id": dataset["id"],
            "goal_id": "segmentation_preprocess",
            "strategy": "random",
            "profile": "realtime",
            "seeds": [3],
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "split_policy": {
                "search_ratio": 0.34,
                "validation_ratio": 0.33,
                "test_ratio": 0.33,
                "seed": 7,
            },
        },
    )
    assert study.status_code == 200
    study_id = study.json()["id"]

    run_resp = client.post(f"/api/studies/{study_id}/run", json={})
    assert run_resp.status_code == 200
    runs = run_resp.json()
    assert len(runs) == 1
    run = runs[0]
    assert run["manifest"]["dataset_id"] == dataset["id"]
    assert run["raw_records"]
    assert run["split_aggregates"]

    listed_runs = client.get(f"/api/runs?study_id={study_id}")
    assert listed_runs.status_code == 200
    assert listed_runs.json()[0]["id"] == run["id"]

    export_json = client.post(f"/api/study-exports/runs/{run['id']}", json={"format": "json"})
    assert export_json.status_code == 200
    assert export_json.headers["content-type"].startswith("application/json")

    export_csv = client.post(f"/api/study-exports/runs/{run['id']}", json={"format": "csv"})
    assert export_csv.status_code == 200
    assert "image_id" in export_csv.text


def test_run_comparison_endpoint() -> None:
    dataset = client.post("/api/datasets", json=_dataset_payload()).json()
    study = client.post(
        "/api/studies",
        json={
            "name": "study-compare",
            "dataset_id": dataset["id"],
            "goal_id": "segmentation_preprocess",
            "strategy": "random",
            "profile": "realtime",
            "seeds": [1, 2],
            "max_candidates": 2,
            "max_trials_per_template": 1,
        },
    ).json()
    runs = client.post(f"/api/studies/{study['id']}/run", json={}).json()
    assert len(runs) == 2

    compare = client.post(
        "/api/study-stats/compare",
        json={
            "left_run_id": runs[0]["id"],
            "right_run_id": runs[1]["id"],
            "metrics": ["processing_time_ms"],
            "split": "test",
            "test": "permutation",
        },
    )
    assert compare.status_code == 200
    body = compare.json()
    assert body["comparisons"][0]["metric"] == "processing_time_ms"
