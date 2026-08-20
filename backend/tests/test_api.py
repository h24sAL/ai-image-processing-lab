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


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["phase"] == 4


def test_list_goals() -> None:
    response = client.get("/api/goals")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()}
    assert "edge_detection" in ids


def test_optimize_and_list_experiments() -> None:
    image = np.random.default_rng(3).integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    payload = {
        "image_base64": _encode_png(image),
        "goal_id": "edge_detection",
        "strategy": "random",
        "max_candidates": 3,
        "max_trials_per_template": 1,
        "seed": 7,
        "save_experiment": True,
        "experiment_name": "api-test",
        "include_ai": True,
    }
    response = client.post("/api/optimize/run", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["candidates"]
    assert body["experiment_id"]
    assert body["best_by_weighted_score"]
    assert "objective_scores" in body["candidates"][0]
    assert body["ai_recommendation"]["recommended_candidate"] == body["best_by_weighted_score"]

    listed = client.get("/api/experiments")
    assert listed.status_code == 200
    assert any(item["id"] == body["experiment_id"] for item in listed.json())

    detail = client.get(f"/api/experiments/{body['experiment_id']}")
    assert detail.status_code == 200
    assert detail.json()["goal_id"] == "edge_detection"

    deleted = client.delete(f"/api/experiments/{body['experiment_id']}")
    assert deleted.status_code == 200


def test_list_algorithms_includes_phase1() -> None:
    response = client.get("/api/algorithms")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()}
    assert {"grayscale", "gaussian", "median", "canny", "otsu", "threshold", "clahe"} <= ids


def test_run_pipeline() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[8:24, 8:24] = 255
    payload = {
        "image_base64": _encode_png(image),
        "steps": [
            {"algorithm_id": "grayscale", "parameters": {}, "enabled": True},
            {
                "algorithm_id": "gaussian",
                "parameters": {"kernel_size": 3, "sigma_x": 1.0, "sigma_y": 1.0},
                "enabled": True,
            },
        ],
        "keep_intermediates": True,
        "evaluate": True,
    }
    response = client.post("/api/pipeline/run", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["output_base64"]
    assert body["evaluation"]["metric_details"]["ssim"]["status"] == "unavailable"
    assert body["evaluation"]["schema_version"] == 3
    assert len(body["steps"]) == 2


def test_compare_pipelines() -> None:
    image = np.random.default_rng(1).integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    payload = {
        "image_base64": _encode_png(image),
        "candidates": [
            {
                "name": "A",
                "steps": [{"algorithm_id": "median", "parameters": {"kernel_size": 3}}],
            },
            {
                "name": "B",
                "steps": [
                    {"algorithm_id": "grayscale", "parameters": {}},
                    {
                        "algorithm_id": "canny",
                        "parameters": {
                            "threshold_low": 50,
                            "threshold_high": 150,
                            "aperture_size": 3,
                        },
                    },
                ],
            },
        ],
    }
    response = client.post("/api/pipeline/compare", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["original_base64"]
    assert len(body["candidates"]) == 2
    assert (
        body["candidates"][0]["evaluation"]["metric_details"]["ssim"]["status"] == "unavailable"
    )


def test_compare_pipelines_rejects_more_than_eight_branches() -> None:
    payload = {
        "image_base64": "not-decoded-because-limit-is-checked-first",
        "candidates": [
            {
                "name": f"Pipeline {index}",
                "steps": [{"algorithm_id": "grayscale", "parameters": {}}],
            }
            for index in range(9)
        ],
    }
    response = client.post("/api/pipeline/compare", json=payload)
    assert response.status_code == 400
    assert "Up to 8 pipeline branches" in response.json()["detail"]


def test_run_branching_pipeline_graph() -> None:
    image = np.random.default_rng(3).integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    payload = {
        "image_base64": _encode_png(image),
        "nodes": [
            {
                "node_id": "gray",
                "parent_id": None,
                "step": {"algorithm_id": "grayscale", "parameters": {}},
            },
            {
                "node_id": "smooth",
                "parent_id": "gray",
                "step": {
                    "algorithm_id": "gaussian",
                    "parameters": {"kernel_size": 3, "sigma_x": 1.0, "sigma_y": 1.0},
                },
            },
            {
                "node_id": "edges",
                "parent_id": "gray",
                "step": {
                    "algorithm_id": "canny",
                    "parameters": {
                        "threshold_low": 50,
                        "threshold_high": 150,
                        "aperture_size": 3,
                    },
                },
            },
        ],
        "outputs": [
            {"node_id": "smooth", "name": "Smoothed"},
            {"node_id": "edges", "name": "Edges"},
        ],
        "keep_intermediates": True,
    }
    response = client.post("/api/pipeline/graph/run", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [candidate["name"] for candidate in body["candidates"]] == [
        "Smoothed",
        "Edges",
    ]
    assert [len(candidate["steps"]) for candidate in body["candidates"]] == [2, 2]
    assert body["candidates"][0]["steps"][0] == body["candidates"][1]["steps"][0]


def test_run_pipeline_graph_rejects_cycles() -> None:
    payload = {
        "image_base64": "cycle-is-checked-before-image-decode",
        "nodes": [
            {
                "node_id": "a",
                "parent_id": "b",
                "step": {"algorithm_id": "grayscale", "parameters": {}},
            },
            {
                "node_id": "b",
                "parent_id": "a",
                "step": {"algorithm_id": "grayscale", "parameters": {}},
            },
        ],
        "outputs": [{"node_id": "b", "name": "Invalid"}],
    }
    response = client.post("/api/pipeline/graph/run", json=payload)
    assert response.status_code == 400
    assert "cycle" in response.json()["detail"].lower()
