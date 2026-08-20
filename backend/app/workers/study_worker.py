"""Independent Study Job worker process.

Usage:
  python -m app.workers.study_worker

The FastAPI process only enqueues QUEUED jobs. This worker claims jobs via
SQLite lease transactions and executes them with checkpoint resume.
"""

from __future__ import annotations

import argparse
import os
import socket
import time
import uuid
from pathlib import Path

from app.services.study_job_service import StudyJobService
from app.services.study_job_store import StudyJobStore


def default_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def run_loop(
    *,
    poll_seconds: float = 1.0,
    lease_seconds: int = 60,
    worker_id: str | None = None,
    db_path: Path | None = None,
    root: Path | None = None,
    max_jobs: int | None = None,
    service: StudyJobService | None = None,
) -> None:
    wid = worker_id or default_worker_id()
    jobs = service.jobs if service is not None else StudyJobStore(root=root, db_path=db_path)
    svc = service or StudyJobService(jobs=jobs)
    print(f"[study_worker] started id={wid} db={jobs.db.path}", flush=True)
    completed = 0
    while max_jobs is None or completed < max_jobs:
        claimed = jobs.claim_job(wid, lease_seconds=lease_seconds)
        if not claimed:
            time.sleep(poll_seconds)
            continue
        job_id = claimed["id"]
        lease_token = claimed.get("lease_token")
        print(
            f"[study_worker] claimed job={job_id} state={claimed.get('state')} "
            f"attempt={claimed.get('attempt_number')}",
            flush=True,
        )
        prog = dict(claimed.get("progress") or {})
        if jobs.list_checkpoints(job_id) and lease_token:
            prog["recovery"] = True
            try:
                jobs.update_fenced(job_id, wid, str(lease_token), {"progress": prog})
            except Exception as exc:  # noqa: BLE001
                print(f"[study_worker] recovery flag skipped: {exc}", flush=True)
        svc.run_claimed_job(
            job_id,
            wid,
            lease_token=str(lease_token) if lease_token else None,
            lease_seconds=lease_seconds,
        )
        final = jobs.get(job_id)
        print(f"[study_worker] finished job={job_id} state={final.get('state')}", flush=True)
        completed += 1
    print(f"[study_worker] exiting after {completed} job(s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AI Lab Study Job worker")
    parser.add_argument("--poll", type=float, default=1.0)
    parser.add_argument("--lease", type=int, default=60)
    parser.add_argument("--worker-id", type=str, default=None)
    parser.add_argument("--max-jobs", type=int, default=None, help="Exit after N jobs (tests)")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--root", type=str, default=None)
    args = parser.parse_args(argv)
    run_loop(
        poll_seconds=args.poll,
        lease_seconds=args.lease,
        worker_id=args.worker_id,
        db_path=Path(args.db) if args.db else None,
        root=Path(args.root) if args.root else None,
        max_jobs=args.max_jobs,
    )


if __name__ == "__main__":
    main()

