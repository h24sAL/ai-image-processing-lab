from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

from app.services.asset_store import AssetStore
from app.services.experiment_store import ExperimentStore


def _encode_png(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_experiment_store_roundtrip(tmp_path: Path) -> None:
    store = ExperimentStore(root=tmp_path / "exp", assets=AssetStore(tmp_path / "assets"))
    image_b64 = _encode_png(np.zeros((16, 16, 3), dtype=np.uint8))
    created = store.create(
        {
            "name": "demo",
            "goal_id": "edge_detection",
            "strategy": "random",
            "weights": {"edge_accuracy": 1.0},
            "image_base64": image_b64,
            "candidates": [
                {
                    "name": "Candidate 1",
                    "weighted_score": 80.0,
                    "output_base64": image_b64,
                    "evaluation": {"metrics": {"ssim": 0.9}, "notes": []},
                }
            ],
            "pareto_front": ["Candidate 1"],
            "best_by_weighted_score": "Candidate 1",
            "best_weighted_score": 80.0,
        }
    )
    assert created["id"]
    assert created.get("image_base64")
    listed = store.list()
    assert listed[0]["id"] == created["id"]
    assert listed[0].get("image_hash")
    loaded = store.get(created["id"], hydrate=False)
    assert "image_hash" in loaded
    assert "image_base64" not in loaded
    store.delete(created["id"])
    assert store.list() == []
