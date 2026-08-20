"""Lease fencing (P0-4) and heartbeat (P0-3) tests."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.core.image_io import image_to_base64_png
from app.core.optimization.engine import CandidateRecord, OptimizationEngine, OptimizationResult
from app.core.pipeline import PipelineStep
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.lease_errors import LeaseLostError
from app.services.run_store import RunStore
from app.services.study_job_service import StudyJobService
from app.services.study_job_store import StudyJobStore
from app.services.study_store import StudyStore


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
            "name": "lease-study",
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
    return service, studies, study, jobs


def test_late_commit_after_reclaim_raises_lease_lost(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    claimed_a = jobs.claim_job("worker-A", lease_seconds=2)
    assert claimed_a is not None
    token_a = claimed_a["lease_token"]
    assert token_a
    assert claimed_a["attempt_number"] == 1

    # Stop heartbeats and expire lease so B can reclaim.
    jobs.update(
        job["id"],
        {
            "lease_expires_at": "2000-01-01T00:00:00+00:00",
            "state": "RUNNING",
            "lease_owner": "worker-A",
        },
    )
    claimed_b = jobs.claim_job("worker-B", lease_seconds=60)
    assert claimed_b is not None
    assert claimed_b["lease_owner"] == "worker-B"
    token_b = claimed_b["lease_token"]
    assert token_b and token_b != token_a
    assert claimed_b["attempt_number"] == 2

    trial_key = "search|seed=1|image=i0"
    with pytest.raises(LeaseLostError):
        jobs.commit_trial_fenced(
            job["id"],
            "worker-A",
            token_a,
            trial_key,
            {"status": "completed", "phase": "search", "candidates": [{"signature": "stale"}]},
        )
    with pytest.raises(LeaseLostError):
        jobs.update_fenced(
            job["id"],
            "worker-A",
            token_a,
            {"progress": {"completed": 99, "phase": "search"}},
        )

    jobs.commit_trial_fenced(
        job["id"],
        "worker-B",
        token_b,
        trial_key,
        {
            "status": "completed",
            "phase": "search",
            "candidates": [{"signature": "owner-b"}],
        },
    )
    # Duplicate completed trial_key must not overwrite.
    jobs.commit_trial_fenced(
        job["id"],
        "worker-B",
        token_b,
        trial_key,
        {
            "status": "completed",
            "phase": "search",
            "candidates": [{"signature": "dup"}],
        },
    )
    loaded = jobs.load_checkpoint(job["id"], trial_key)
    assert loaded is not None
    assert loaded["candidates"] == [{"signature": "owner-b"}]
    with jobs.db.snapshot() as conn:
        n = conn.execute(
            "SELECT COUNT(*) AS c FROM trials WHERE job_id = ? AND trial_key = ?",
            (job["id"], trial_key),
        ).fetchone()["c"]
    assert n == 1

    service.run_claimed_job(
        job["id"],
        "worker-B",
        lease_token=token_b,
        lease_seconds=60,
    )
    assert jobs.get(job["id"])["state"] == "COMPLETED"


def test_heartbeat_prevents_reclaim_during_long_work(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs = _setup(tmp_path)
    lease_seconds = 2
    barrier = threading.Barrier(2)
    hold = threading.Event()
    calls = {"n": 0}

    def slow_optimize(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            barrier.wait(timeout=10)
            # Block longer than lease; heartbeat must keep ownership.
            hold.wait(timeout=10)
            time.sleep(lease_seconds + 1.0)
        return _fake_result()

    monkeypatch.setattr(OptimizationEngine, "optimize", slow_optimize)
    job = service.create_and_start(study["id"])
    claimed = jobs.claim_job("worker-A", lease_seconds=lease_seconds)
    assert claimed is not None
    token = claimed["lease_token"]

    errors: list[BaseException] = []

    def run_a() -> None:
        try:
            service.run_claimed_job(
                job["id"],
                "worker-A",
                lease_token=token,
                lease_seconds=lease_seconds,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run_a, daemon=True)
    t.start()
    barrier.wait(timeout=10)
    # A is inside long work with heartbeat running.
    time.sleep(0.3)
    assert jobs.claim_job("worker-B", lease_seconds=lease_seconds) is None
    # Wait past original lease window; still cannot reclaim while A heartbeats.
    time.sleep(lease_seconds + 0.5)
    assert jobs.claim_job("worker-B", lease_seconds=lease_seconds) is None
    hold.set()
    t.join(timeout=60)
    assert not t.is_alive()
    assert not errors, errors
    assert jobs.get(job["id"])["state"] == "COMPLETED"
    assert jobs.get(job["id"])["lease_owner"] is None
    assert jobs.get(job["id"])["lease_token"] is None
    assert jobs.get(job["id"])["lease_expires_at"] is None


def test_heartbeat_thread_stops_on_completion(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    claimed = jobs.claim_job("worker-A", lease_seconds=30)
    assert claimed is not None
    service.run_claimed_job(
        job["id"],
        "worker-A",
        lease_token=claimed["lease_token"],
        lease_seconds=30,
    )
    assert jobs.get(job["id"])["state"] == "COMPLETED"
    hb = getattr(service, "_active_heartbeat_thread", None)
    assert hb is None or not hb.is_alive()
