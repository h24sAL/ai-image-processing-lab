"""SQLite WAL StudyJobStore concurrency and lease tests."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from app.services.study_job_store import StudyJobStore, sha256_json


def _store(tmp_path: Path) -> StudyJobStore:
    return StudyJobStore(tmp_path / "jobs")


def _queued_job(store: StudyJobStore, study_id: str = "study-1") -> dict:
    cfg = {"study_id": study_id, "x": 1}
    return store.create(
        {
            "study_id": study_id,
            "state": "QUEUED",
            "config": cfg,
            "config_sha256": sha256_json(cfg),
            "progress": {"completed": 0},
            "run_ids": [],
            "failed_trials": [],
        }
    )


def test_concurrent_update_and_get_no_permission_error(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _queued_job(store)
    job_id = job["id"]
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def updater() -> None:
        try:
            barrier.wait(timeout=5)
            for i in range(50):
                store.update(
                    job_id,
                    {
                        "progress": {"completed": i, "phase": "search"},
                        "state": "RUNNING",
                    },
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            barrier.wait(timeout=5)
            for _ in range(50):
                data = store.get(job_id)
                assert isinstance(data["config"], dict)
                assert isinstance(data["progress"], dict)
                assert data["id"] == job_id
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=updater)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)
    assert not t1.is_alive() and not t2.is_alive()
    assert not errors, f"unexpected errors: {errors!r}"
    assert not any(isinstance(e, PermissionError) for e in errors)
    final = store.get(job_id)
    assert final["state"] == "RUNNING"
    assert final["progress"]["completed"] == 49


def test_duplicate_trial_key_commit_is_idempotent(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _queued_job(store)
    job_id = job["id"]
    trial_key = "search|seed=1|image=i0"
    store.save_checkpoint(
        job_id,
        trial_key,
        {"status": "completed", "phase": "search", "candidates": [{"signature": "a"}]},
    )
    first = store.load_checkpoint(job_id, trial_key)
    assert first is not None
    assert first["status"] == "completed"
    assert first["candidates"] == [{"signature": "a"}]

    store.save_checkpoint(
        job_id,
        trial_key,
        {"status": "completed", "phase": "search", "candidates": [{"signature": "b"}]},
    )
    second = store.load_checkpoint(job_id, trial_key)
    assert second is not None
    assert second["candidates"] == [{"signature": "a"}]

    with store.db.snapshot() as conn:
        n = conn.execute(
            "SELECT COUNT(*) AS c FROM trials WHERE job_id = ? AND trial_key = ?",
            (job_id, trial_key),
        ).fetchone()["c"]
    assert n == 1


def test_claim_job_exclusive_two_workers(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _queued_job(store)
    claimed: list[str | None] = []
    lock = threading.Lock()

    def worker(wid: str) -> str | None:
        got = store.claim_job(wid, lease_seconds=60)
        with lock:
            claimed.append(None if got is None else got["id"])
        return None if got is None else got["lease_owner"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, "w1"), pool.submit(worker, "w2")]
        owners = [f.result(timeout=10) for f in as_completed(futures)]

    assert claimed.count(job["id"]) == 1
    assert claimed.count(None) == 1
    assert owners.count("w1") + owners.count("w2") == 1
    assert owners.count(None) == 1

    held = store.get(job["id"])
    assert held["state"] == "RUNNING"
    assert held["lease_owner"] in {"w1", "w2"}
    assert held["lease_expires_at"]
    assert held["heartbeat_at"]
