"""Common lab features: progress, bayesian, tags, dashboard, report, plugins."""

from __future__ import annotations

import io
import zipfile

import numpy as np
from fastapi.testclient import TestClient

from app.core.optimization.engine import OptimizationEngine  # noqa: E402
from app.core.optimization.progress import ProgressEvent
from app.core.plugins.loader import install_plugin_zip
from app.services.experiment_store import ExperimentStore
from app.services.report import experiment_report_html


def test_optimization_progress_and_budget(sample_bgr: np.ndarray) -> None:
    events: list[ProgressEvent] = []
    engine = OptimizationEngine()
    result = engine.optimize(
        sample_bgr,
        "edge_detection",
        strategy="random",
        max_candidates=3,
        max_trials_per_template=2,
        seed=2,
        preview_max_side=128,
        full_res_refine=False,
        progress_callback=events.append,
    )
    assert events
    assert events[0].event == "started"
    assert events[-1].event == "completed"
    assert result.budget_history
    assert result.total_budget >= 1
    assert any(e.event == "trial" for e in events)


def test_bayesian_strategy_runs(sample_bgr: np.ndarray) -> None:
    engine = OptimizationEngine()
    result = engine.optimize(
        sample_bgr,
        "noise_reduction",
        strategy="bayesian",
        max_candidates=3,
        max_trials_per_template=2,
        seed=3,
        preview_max_side=96,
        full_res_refine=False,
    )
    assert result.candidates
    assert result.search_backend in {"skopt", "heuristic_bayesian"}
    assert result.budget_history


def test_experiment_tags_dashboard_report(tmp_path) -> None:
    store = ExperimentStore(root=tmp_path / "experiments")
    tiny = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    a = store.create(
        {
            "name": "noise-run",
            "goal_id": "noise_reduction",
            "strategy": "bayesian",
            "tags": ["noise", "lab"],
            "notes": "first pass",
            "image_base64": tiny,
            "best_weighted_score": 70.0,
            "best_by_weighted_score": "Candidate 1",
            "candidates": [
                {
                    "name": "Candidate 1",
                    "template": ["gaussian"],
                    "steps": [
                        {
                            "algorithm_id": "gaussian",
                            "parameters": {"ksize": 5},
                            "enabled": True,
                        }
                    ],
                    "weighted_score": 70.0,
                    "objective_scores": {},
                    "is_pareto_optimal": True,
                    "total_elapsed_ms": 1.0,
                    "evaluation": {"metrics": {"ssim": 0.9}, "notes": []},
                    "output_base64": tiny,
                }
            ],
        }
    )
    store.create(
        {
            "name": "ocr-run",
            "goal_id": "edge_detection",
            "strategy": "random",
            "tags": ["ocr"],
            "notes": "second",
            "image_base64": tiny,
            "best_weighted_score": 55.0,
            "candidates": [],
        }
    )
    listed = store.list(tag="noise")
    assert len(listed) == 1
    assert listed[0]["id"] == a["id"]
    dash = store.dashboard()
    assert dash["experiment_count"] == 2
    assert dash["score_over_time"]
    html = experiment_report_html(store.get(a["id"]))
    assert "noise-run" in html
    assert "Print / Save as PDF" in html


def test_plugin_zip_install(tmp_path) -> None:
    plugin_src = '''
from typing import Any
import numpy as np
from app.core.algorithms.base import BaseAlgorithm
from app.core.algorithms.registry import register_algorithm

@register_algorithm
class ZipProbe(BaseAlgorithm):
    id = "zip_probe_algo"
    name = "Zip Probe"
    category = "plugin"
    description = "installed from zip"
    source = "plugin"
    parameters = []

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return image
'''
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("zip_probe.py", plugin_src)
    report = install_plugin_zip(buf.getvalue(), directory=tmp_path / "plugins")
    assert "zip_probe.py" in report["installed_files"]
    assert "zip_probe_algo" in report["registered_algorithm_ids"]
    assert not report["failed"]


def test_optimize_stream_and_dashboard_api() -> None:
    import base64

    import cv2
    from app.main import app

    client = TestClient(app)
    image = np.random.default_rng(9).integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    png_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    with client.stream(
        "POST",
        "/api/optimize/run/stream",
        json={
            "image_base64": png_b64,
            "goal_id": "edge_detection",
            "strategy": "random",
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "include_ai": False,
            "save_experiment": True,
            "tags": ["stream"],
            "notes": "sse test",
            "preview_max_side": 96,
            "full_res_refine": False,
        },
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    assert "event: progress" in body
    assert "event: result" in body

    dash = client.get("/api/experiments/dashboard")
    assert dash.status_code == 200
    assert "score_over_time" in dash.json()
