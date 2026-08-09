from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.algorithms import get_registry
from app.core.plugins import load_plugins
from app.main import app
from app.services.ocr_service import OCRService
from app.services.segmentation_service import dice_coefficient, iou_score

client = TestClient(app)


def _encode_png(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_phase4_algorithms_registered() -> None:
    ids = set(get_registry().ids())
    assert {
        "nlm_denoise",
        "super_resolution",
        "kmeans_segmentation",
        "watershed_segmentation",
        "contour_detection",
        "ocr_binarize",
        "text_region_highlight",
    } <= ids


def test_plugin_example_loaded() -> None:
    # Startup should load example plugin; reload is idempotent.
    report = load_plugins()
    assert "example_emboss.py" in report["loaded_files"]
    assert "plugin_emboss" in get_registry().ids()


def test_nlm_and_sr_pipeline(sample_bgr: np.ndarray) -> None:
    payload = {
        "image_base64": _encode_png(sample_bgr),
        "steps": [
            {"algorithm_id": "nlm_denoise", "parameters": {"h": 8.0}},
            {"algorithm_id": "super_resolution", "parameters": {"scale": 2, "method": "cubic"}},
        ],
        "keep_intermediates": False,
        "evaluate": True,
    }
    response = client.post("/api/pipeline/run", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["output_base64"]
    assert body["total_elapsed_ms"] >= 0


def test_vision_capabilities_and_ocr(sample_bgr: np.ndarray) -> None:
    caps = client.get("/api/vision/capabilities")
    assert caps.status_code == 200
    assert "heuristic" in caps.json()["ocr_engines"]

    response = client.post(
        "/api/vision/ocr",
        json={
            "image_base64": _encode_png(sample_bgr),
            "engine": "heuristic",
            "preprocess_steps": [{"algorithm_id": "ocr_binarize", "parameters": {}}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "heuristic"
    assert "processed_base64" in body


def test_vision_detect(sample_bgr: np.ndarray) -> None:
    response = client.post(
        "/api/vision/detect",
        json={"image_base64": _encode_png(sample_bgr), "engine": "contour", "min_area": 50},
    )
    assert response.status_code == 200
    body = response.json()
    assert "detections" in body
    assert "annotated_base64" in body


def test_ocr_accuracy_metric() -> None:
    service = OCRService()
    assert service.character_accuracy("hello", "hello") == 1.0
    assert service.character_error_rate("hallo", "hello") > 0


def test_segmentation_dice_iou() -> None:
    a = np.zeros((32, 32), dtype=np.uint8)
    b = np.zeros((32, 32), dtype=np.uint8)
    a[8:24, 8:24] = 255
    b[10:26, 10:26] = 255
    assert 0.0 < dice_coefficient(a, b) <= 1.0
    assert 0.0 < iou_score(a, b) <= 1.0


def test_plugins_api() -> None:
    status = client.get("/api/plugins/status")
    assert status.status_code == 200
    assert Path(status.json()["plugin_dir"]).name == "plugins"
    reloaded = client.post("/api/plugins/reload")
    assert reloaded.status_code == 200
    assert "example_emboss.py" in reloaded.json()["loaded_files"]


def test_health_phase4() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["phase"] == 4
