"""API / worker lifecycle separation (P0-5).

Simulates API restart without killing the worker: the same job_id continues
and reaches COMPLETED while the worker loop keeps running.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from app.core.image_io import image_to_base64_png
from app.core.optimization.engine import CandidateRecord, OptimizationEngine, OptimizationResult
from app.core.pipeline import PipelineStep
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_job_service import StudyJobService
from app.services.study_job_store import StudyJobStore
from app.services.study_store import StudyStore
from app.workers.study_worker import run_loop


def _png(v: int = 80) -> str:
    return image_to_base64_png(np.full((24, 24, 3), v, dtype=np.uint8))


def _fake_result(algo: str = "gaussian") -> OptimizationResult:
    params = (
        {"kernel_size": 3, "sigma_x": 0.0, "sigma_y": 0.0}
        if algo == "gaussian"
        else {"kernel_size": 3}
    )
    steps = [PipelineStep(algorithm_id=algo, parameters=params)]
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    rec = CandidateRecord(
        name="c0",
        template=[algo],
        steps=steps,
        output_image=img,
        total_elapsed_ms=1.0,
        metrics={"noise_estimate": 0.5},
        objective_scores={"noise_reduction": 0.5},
        weighted_score=0.5,
    )
    return OptimizationResult(
        goal_id="noise_reduction",
        strategy="random",
        weights={"noise_reduction": 1.0},
        candidates=[rec],
        pareto_front=["c0"],
        best_by_weighted_score="c0",
        trials_evaluated=1,
        trials_failed=0,
        preview_max_side=64,
    )


def test_worker_survives_simulated_api_restart(tmp_path: Path, monkeypatch) -> None:
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")
    jobs = StudyJobStore(tmp_path / "jobs", db_path=tmp_path / "jobs" / "study_jobs.sqlite3")
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {"id": f"i{i}", "image_base64": _png(30 + i * 10), "group_id": f"g{i}"}
                for i in range(5)
            ],
        }
    )
    study = studies.create(
        {
            "name": "lifecycle-study",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [1],
            "preview_max_side": 64,
            "full_res_refine": False,
            "profile": "research_exact",
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
        }
    )
    service = StudyJobService(
        jobs=jobs, datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())

    # "API" enqueues then "restarts" (goes away) without stopping the worker.
    job = service.create_and_start(study["id"])
    job_id = job["id"]
    assert job["state"] == "QUEUED"

    stop = threading.Event()

    def worker_thread() -> None:
        while not stop.is_set():
            claimed = jobs.claim_job("lifecycle-worker", lease_seconds=120)
            if claimed is None:
                time.sleep(0.05)
                continue
            token = str(claimed["lease_token"])
            # Heartbeat keeps lease alive across the simulated API gap.
            jobs.heartbeat(claimed["id"], "lifecycle-worker", token, lease_seconds=120)
            service.run_claimed_job(
                claimed["id"],
                "lifecycle-worker",
                lease_token=token,
                lease_seconds=120,
            )
            break

    t = threading.Thread(target=worker_thread, daemon=True)
    t.start()

    # Simulated API restart gap: no API process, worker still owns the job.
    time.sleep(0.15)
    mid = jobs.get(job_id)
    assert mid["id"] == job_id
    assert mid["state"] in {"QUEUED", "RUNNING", "COMPLETED"}

    deadline = time.time() + 30
    final = jobs.get(job_id)
    while final.get("state") not in {"COMPLETED", "FAILED", "CANCELLED"} and time.time() < deadline:
        time.sleep(0.05)
        final = jobs.get(job_id)

    stop.set()
    t.join(timeout=5)

    assert final["state"] == "COMPLETED", final.get("error")
    assert final["id"] == job_id
    fetched = jobs.get(job_id)
    assert fetched["state"] == "COMPLETED"
    assert fetched.get("run_ids")


def test_research_exact_sync_run_disabled_via_api(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from app.api.routes import studies as studies_routes
    from app.main import app

    studies = StudyStore(tmp_path / "studies")
    monkeypatch.setattr(studies_routes, "StudyStore", lambda: studies)

    study = studies.create(
        {
            "name": "sync-block",
            "dataset_id": "ds-x",
            "goal_id": "noise_reduction",
            "profile": "research_exact",
            "seeds": [1],
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
        }
    )
    client = TestClient(app)
    resp = client.post(f"/api/studies/{study['id']}/run", json={})
    assert resp.status_code == 409
    assert "sync run is disabled" in resp.json()["detail"]


def test_research_preflight_endpoint() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    r = client.get("/api/system/research-preflight")
    assert r.status_code == 200
    body = r.json()
    assert "ok" in body
    assert "missing" in body
    assert "warnings" in body

    alias = client.get("/api/research/dependencies")
    assert alias.status_code == 200
    assert "ok" in alias.json()


def test_worker_run_loop_completes_after_enqueue(tmp_path: Path, monkeypatch) -> None:
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")
    jobs = StudyJobStore(tmp_path / "jobs", db_path=tmp_path / "jobs" / "study_jobs.sqlite3")
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {"id": f"i{i}", "image_base64": _png(20 + i), "group_id": f"g{i}"}
                for i in range(5)
            ],
        }
    )
    study = studies.create(
        {
            "name": "loop-study",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [1],
            "preview_max_side": 64,
            "full_res_refine": False,
            "profile": "research_exact",
            "max_candidates": 1,
            "max_trials_per_template": 1,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
        }
    )
    service = StudyJobService(
        jobs=jobs, datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    run_loop(poll_seconds=0.05, lease_seconds=60, worker_id="loop-w", max_jobs=1, service=service)
    done = jobs.get(job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
