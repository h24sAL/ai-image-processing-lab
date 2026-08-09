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
    assert response.json()["phase"] == 1


def test_list_algorithms_includes_phase1() -> None:
    response = client.get("/api/algorithms")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()}
    assert {"grayscale", "gaussian", "median", "canny", "otsu", "clahe"} <= ids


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
    assert body["evaluation"]["metrics"]["ssim"] <= 1.0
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
