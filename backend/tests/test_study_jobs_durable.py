"""Durable Study Job checkpoint / resume / worker tests (Windows-safe SQLite)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.image_io import image_to_base64_png
from app.core.optimization.engine import CandidateRecord, OptimizationEngine, OptimizationResult
from app.core.pipeline import PipelineStep
from app.main import app
from app.api.routes import study_jobs as job_routes
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_job_service import StudyJobService
from app.services.study_job_store import StudyJobStore, sha256_json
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


def _setup(tmp_path: Path):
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
            "name": "job-study",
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
    return service, studies, study, jobs, datasets, assets, runs


def _run_one(service: StudyJobService, jobs: StudyJobStore, worker_id: str = "test-worker") -> dict:
    claimed = jobs.claim_job(worker_id, lease_seconds=120)
    assert claimed is not None
    assert claimed.get("lease_token")
    service.run_claimed_job(
        claimed["id"],
        worker_id,
        lease_token=claimed["lease_token"],
        lease_seconds=120,
    )
    return jobs.get(claimed["id"])


def test_job_continues_after_api_returns(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    assert job["state"] == "QUEUED"
    # API returned; worker (here in-process) continues independently of HTTP
    done = _run_one(service, jobs)
    assert done["state"] == "COMPLETED", done.get("error")
    assert done.get("run_ids")
    sealed = studies.get(study["id"])
    assert sealed.get("lifecycle_state") == "SEALED"


def test_completed_trials_not_recomputed(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)
    calls = {"n": 0}

    def counting_optimize(self, *a, **k):
        calls["n"] += 1
        return _fake_result("median")

    monkeypatch.setattr(OptimizationEngine, "optimize", counting_optimize)
    job = service.create_and_start(study["id"])
    done = _run_one(service, jobs, "w1")
    assert done["state"] == "COMPLETED", done.get("error")
    n1 = calls["n"]
    assert n1 >= 1
    cps = jobs.list_checkpoints(job["id"])
    search_cps = [c for c in cps if str(c.get("trial_key", "")).startswith("search|")]
    assert search_cps
    assert all(c.get("status") == "completed" for c in search_cps)

    # Second worker on same completed job: nothing to claim
    assert jobs.claim_job("w2") is None

    try:
        service.resume(job["id"], expected_config_sha256="0" * 64)
        ok = False
    except ValueError:
        ok = True
    assert ok


def test_stale_lease_reclaimed_by_new_worker(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    claimed = jobs.claim_job("worker-A", lease_seconds=1)
    assert claimed is not None
    # Expire lease without finishing
    jobs.update(
        job["id"],
        {
            "lease_expires_at": "2000-01-01T00:00:00+00:00",
            "state": "RUNNING",
            "lease_owner": "worker-A",
        },
    )
    reclaimed = jobs.claim_job("worker-B", lease_seconds=60)
    assert reclaimed is not None
    assert reclaimed["id"] == job["id"]
    assert reclaimed["lease_owner"] == "worker-B"
    assert reclaimed.get("lease_token")
    assert reclaimed.get("attempt_number", 0) >= 2
    service.run_claimed_job(
        job["id"],
        "worker-B",
        lease_token=reclaimed["lease_token"],
        lease_seconds=60,
    )
    assert jobs.get(job["id"])["state"] == "COMPLETED"


def test_two_workers_cannot_claim_same_job(tmp_path: Path) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)
    service.create_and_start(study["id"])
    a = jobs.claim_job("A", lease_seconds=60)
    b = jobs.claim_job("B", lease_seconds=60)
    assert a is not None
    assert b is None


def test_resume_rejects_config_mismatch(tmp_path: Path) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)
    cfg = {"study_id": study["id"], "x": 1}
    job = jobs.create(
        {
            "study_id": study["id"],
            "state": "PAUSED",
            "config": cfg,
            "config_sha256": sha256_json(cfg),
        }
    )
    try:
        service.resume(job["id"], expected_config_sha256="deadbeef")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_api_job_create_returns_queued(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)

    class FakeService(StudyJobService):
        def __init__(self):
            super().__init__(
                jobs=jobs, datasets=datasets, studies=studies, runs=runs, assets=assets
            )

    monkeypatch.setattr(job_routes, "StudyJobService", FakeService)
    monkeypatch.setattr(job_routes, "StudyJobStore", lambda: jobs)
    client = TestClient(app)
    res = client.post(f"/api/studies/{study['id']}/jobs", json={})
    assert res.status_code == 200
    body = res.json()
    assert body["state"] == "QUEUED"
    assert body["worker_count"] == 1
    assert "config_sha256" in body


def test_worker_loop_processes_queued_job(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    run_loop(
        poll_seconds=0.05,
        lease_seconds=60,
        worker_id="loop-worker",
        max_jobs=1,
        service=service,
    )
    assert jobs.get(job["id"])["state"] == "COMPLETED"


def test_durable_suite_stress_no_permission_error(tmp_path: Path, monkeypatch) -> None:
    """Run the critical path repeatedly (Windows race detector)."""
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    for i in range(10):
        service, studies, study, jobs, datasets, assets, runs = _setup(tmp_path / f"stress-{i}")
        job = service.create_and_start(study["id"])
        done = _run_one(service, jobs, f"w-{i}")
        assert done["state"] == "COMPLETED", done.get("error")
