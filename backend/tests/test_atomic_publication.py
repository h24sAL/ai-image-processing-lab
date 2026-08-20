"""Atomic Research Result Publication — crash recovery / lease fencing tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.core.image_io import image_to_base64_png
from app.core.optimization.engine import CandidateRecord, OptimizationEngine, OptimizationResult
from app.core.pipeline import PipelineStep
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.failpoints import FailpointAbort, set_failpoint
from app.services.lease_errors import LeaseLostError
from app.services.result_publication import ResultPublicationService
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
            "name": "atomic-study",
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
    return service, studies, study, jobs, runs


def _assert_lease_cleared(job: dict) -> None:
    assert job.get("lease_owner") is None
    assert job.get("lease_token") is None
    assert job.get("lease_expires_at") is None


def _expire_lease(jobs: StudyJobStore, job_id: str, owner: str) -> None:
    jobs.update(
        job_id,
        {
            "lease_expires_at": "2000-01-01T00:00:00+00:00",
            "state": "RUNNING",
            "lease_owner": owner,
        },
    )


def _run_until_failpoint(
    service: StudyJobService,
    jobs: StudyJobStore,
    job_id: str,
    failpoint: str,
    worker_id: str = "worker-A",
) -> str:
    set_failpoint(failpoint)
    claimed = jobs.claim_job(worker_id, lease_seconds=120)
    assert claimed is not None
    token = claimed["lease_token"]
    with pytest.raises(FailpointAbort) as excinfo:
        service.run_claimed_job(
            job_id,
            worker_id,
            lease_token=token,
            lease_seconds=120,
        )
    assert excinfo.value.name == failpoint
    set_failpoint(None)
    job = jobs.get(job_id)
    assert job["state"] == "RUNNING", job.get("error")
    return str(token)


def _reclaim_and_finish(
    service: StudyJobService,
    jobs: StudyJobStore,
    job_id: str,
    *,
    previous_owner: str = "worker-A",
    worker_id: str = "worker-B",
) -> dict:
    _expire_lease(jobs, job_id, previous_owner)
    claimed = jobs.claim_job(worker_id, lease_seconds=120)
    assert claimed is not None
    assert claimed["lease_owner"] == worker_id
    service.run_claimed_job(
        job_id,
        worker_id,
        lease_token=claimed["lease_token"],
        lease_seconds=120,
    )
    return jobs.get(job_id)


def _count_runs_for_study(runs: RunStore, study_id: str) -> int:
    return len(runs.list(study_id=study_id))


def _run_key_counts(runs: RunStore) -> dict[str, int]:
    with runs._connect() as conn:  # noqa: SLF001
        rows = conn.execute(
            "SELECT run_key, COUNT(*) AS c FROM runs GROUP BY run_key"
        ).fetchall()
    return {str(r["run_key"]): int(r["c"]) for r in rows}


def test_a_crash_after_artifact_resume_one_run(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    _run_until_failpoint(service, jobs, job["id"], "after_artifact")
    done = _reclaim_and_finish(service, jobs, job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
    _assert_lease_cleared(done)
    assert _count_runs_for_study(runs, study["id"]) == 1
    assert all(c == 1 for c in _run_key_counts(runs).values())
    assert studies.get(study["id"]).get("lifecycle_state") == "SEALED"


def test_b_crash_after_prepared_resume_sealed(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    _run_until_failpoint(service, jobs, job["id"], "after_prepared")
    pubs = jobs.list_publications_for_job(job["id"])
    assert any(p["state"] == "PREPARED" for p in pubs)
    done = _reclaim_and_finish(service, jobs, job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
    _assert_lease_cleared(done)
    assert _count_runs_for_study(runs, study["id"]) == 1
    assert all(c == 1 for c in _run_key_counts(runs).values())
    sealed = studies.get(study["id"])
    assert sealed.get("lifecycle_state") == "SEALED"
    pubs_after = jobs.list_publications_for_job(job["id"])
    assert pubs_after and all(p["state"] == "PUBLISHED" for p in pubs_after)


def test_c_stale_worker_publish_raises_lease_lost(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    claimed_a = jobs.claim_job("worker-A", lease_seconds=120)
    assert claimed_a is not None
    token_a = claimed_a["lease_token"]

    _expire_lease(jobs, job["id"], "worker-A")
    claimed_b = jobs.claim_job("worker-B", lease_seconds=120)
    assert claimed_b is not None
    token_b = claimed_b["lease_token"]
    assert token_b != token_a

    runs_before = _count_runs_for_study(runs, study["id"])
    study_before = studies.get(study["id"])
    lifecycle_before = study_before.get("lifecycle_state")
    run_ids_before = list(study_before.get("run_ids") or [])

    pub = ResultPublicationService(jobs=jobs, runs=runs, studies=studies)
    with pytest.raises(LeaseLostError):
        pub.publish_primary_run(
            job_id=job["id"],
            worker_id="worker-A",
            lease_token=str(token_a),
            study_id=study["id"],
            study_version=int(study.get("version", 1)),
            seed=1,
            run_kind="primary_test",
            manifest={"stale": True},
            manifest_sha256=None,
            run_payload={
                "status": "completed",
                "seed": 1,
                "run_kind": "primary_test",
                "selected_pipeline_label": "stale",
                "raw_records": [],
                "manifest": {"stale": True},
            },
            seal_study=True,
        )
    with pytest.raises(LeaseLostError):
        jobs.update_fenced(
            job["id"],
            "worker-A",
            str(token_a),
            {"progress": {"phase": "stale", "completed": 99}},
        )

    assert _count_runs_for_study(runs, study["id"]) == runs_before
    study_after_a = studies.get(study["id"])
    assert study_after_a.get("lifecycle_state") == lifecycle_before
    assert list(study_after_a.get("run_ids") or []) == run_ids_before

    service.run_claimed_job(
        job["id"],
        "worker-B",
        lease_token=token_b,
        lease_seconds=120,
    )
    done = jobs.get(job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
    _assert_lease_cleared(done)
    assert _count_runs_for_study(runs, study["id"]) == 1
    assert all(c == 1 for c in _run_key_counts(runs).values())


def test_d_crash_before_completed_reuses_published_run(tmp_path: Path, monkeypatch) -> None:
    service, studies, study, jobs, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())
    job = service.create_and_start(study["id"])
    _run_until_failpoint(service, jobs, job["id"], "before_completed")
    pubs = jobs.list_publications_for_job(job["id"])
    assert pubs and all(p["state"] == "PUBLISHED" for p in pubs)
    assert _count_runs_for_study(runs, study["id"]) == 1
    assert studies.get(study["id"]).get("lifecycle_state") == "SEALED"

    done = _reclaim_and_finish(service, jobs, job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
    _assert_lease_cleared(done)
    assert _count_runs_for_study(runs, study["id"]) == 1
    assert all(c == 1 for c in _run_key_counts(runs).values())


def test_e_verification_crash_does_not_reseal_or_replace_primary(
    tmp_path: Path, monkeypatch
) -> None:
    service, studies, study, jobs, runs = _setup(tmp_path)
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_result())

    primary_job = service.create_and_start(study["id"])
    claimed = jobs.claim_job("worker-primary", lease_seconds=120)
    assert claimed is not None
    service.run_claimed_job(
        primary_job["id"],
        "worker-primary",
        lease_token=claimed["lease_token"],
        lease_seconds=120,
    )
    primary_done = jobs.get(primary_job["id"])
    assert primary_done["state"] == "COMPLETED", primary_done.get("error")
    primary_runs = runs.list(study_id=study["id"])
    assert len(primary_runs) == 1
    primary_run_id = primary_runs[0]["id"]
    sealed = studies.get(study["id"])
    assert sealed.get("lifecycle_state") == "SEALED"
    seal_run_ids = list(sealed.get("run_ids") or [])
    verification_ids_before = list(sealed.get("verification_run_ids") or [])

    fake_payload = {
        "status": "completed",
        "seed": 1,
        "run_kind": "reproducibility_verification",
        "selected_pipeline_label": "verify",
        "raw_records": [],
        "manifest": {
            "study_id": study["id"],
            "seed": 1,
            "selected_pipeline": [{"algorithm_id": "gaussian"}],
            "source_run_id": primary_run_id,
        },
    }

    def _fake_execute(self, *a, **k):
        return [dict(fake_payload)]

    monkeypatch.setattr(
        "app.services.study_execution_service.StudyExecutionService.execute_study",
        _fake_execute,
    )

    ver_job = service.create_and_start(
        study["id"],
        rerun_from_manifest=primary_run_id,
    )
    _run_until_failpoint(service, jobs, ver_job["id"], "after_prepared")

    mid = studies.get(study["id"])
    assert mid.get("lifecycle_state") == "SEALED"
    assert list(mid.get("run_ids") or []) == seal_run_ids
    assert list(mid.get("verification_run_ids") or []) == verification_ids_before
    assert _count_runs_for_study(runs, study["id"]) == 1

    done = _reclaim_and_finish(service, jobs, ver_job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
    _assert_lease_cleared(done)

    after = studies.get(study["id"])
    assert after.get("lifecycle_state") == "SEALED"
    assert primary_run_id in (after.get("run_ids") or [])
    v_ids = list(after.get("verification_run_ids") or [])
    assert len(v_ids) == 1
    assert v_ids[0] != primary_run_id

    all_runs = runs.list(study_id=study["id"])
    assert len(all_runs) == 2
    kinds = {r.get("run_kind") for r in all_runs}
    assert "primary_test" in kinds or None in kinds or "primary" in kinds
    assert "reproducibility_verification" in kinds
    assert all(c == 1 for c in _run_key_counts(runs).values())
    # Primary run payload unchanged identity
    assert runs.get(primary_run_id)["id"] == primary_run_id
