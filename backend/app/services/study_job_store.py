"""Durable Study Job persistence via SQLite WAL + artifact files."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.services.atomic_io import atomic_write_json, sha256_json
from app.services.lease_errors import LeaseLostError
from app.services.study_job_db import StudyJobDB, default_db_path

# Re-export for callers that imported these from study_job_store.
__all__ = [
    "StudyJobStore",
    "atomic_write_json",
    "sha256_json",
    "JOB_STATES",
]


JOB_STATES = (
    "QUEUED",
    "RUNNING",
    "PAUSING",
    "PAUSED",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
)

_TERMINAL_STATES = frozenset({"COMPLETED", "FAILED", "PAUSED", "CANCELLED"})

_JOB_PATCH_KEYS = frozenset(
    {
        "state",
        "config",
        "config_sha256",
        "manifest_sha256",
        "progress",
        "tentative_validation_best",
        "run_ids",
        "failed_trials",
        "error",
        "pause_requested",
        "cancel_requested",
        "cancel_confirmed",
        "lease_owner",
        "lease_token",
        "lease_expires_at",
        "heartbeat_at",
        "attempt_number",
        "worker_count",
    }
)


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "study_jobs"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _loads(raw: str | None, *, label: str) -> Any:
    if raw is None:
        raise ValueError(f"Missing JSON for {label}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt JSON for {label}: {exc}") from exc


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return bool(int(value))


class StudyJobStore:
    def __init__(
        self,
        root: Path | None = None,
        db_path: Path | None = None,
    ) -> None:
        self.root = Path(root) if root is not None else _default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        if db_path is not None:
            resolved_db = Path(db_path)
        elif root is None:
            resolved_db = default_db_path()
        else:
            resolved_db = self.root / "study_jobs.sqlite3"
        self.db = StudyJobDB(resolved_db)
        self._migrate_job_json_once()

    def _job_dir(self, job_id: str) -> Path:
        safe = job_id.replace("/", "_").replace("\\", "_")
        return self.root / safe

    def _artifacts_dir(self, job_id: str) -> Path:
        d = self._job_dir(job_id) / "artifacts"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        job_id = str(payload.get("id") or uuid.uuid4())
        now = _utc_now_iso()
        config = payload.get("config") if payload.get("config") is not None else {}
        if not isinstance(config, dict):
            raise TypeError("config must be a dict")
        progress = payload.get("progress") if payload.get("progress") is not None else {}
        run_ids = payload.get("run_ids") if payload.get("run_ids") is not None else []
        failed_trials = payload.get("failed_trials") if payload.get("failed_trials") is not None else []
        tentative = payload.get("tentative_validation_best")
        config_sha = payload.get("config_sha256") or sha256_json(config)
        row = {
            "id": job_id,
            "study_id": str(payload["study_id"]),
            "state": str(payload.get("state") or "QUEUED"),
            "config_json": _dumps(config),
            "config_sha256": str(config_sha),
            "manifest_sha256": payload.get("manifest_sha256"),
            "progress_json": _dumps(progress if isinstance(progress, dict) else {}),
            "tentative_validation_best_json": _dumps(tentative) if tentative is not None else None,
            "run_ids_json": _dumps(run_ids if isinstance(run_ids, list) else []),
            "failed_trials_json": _dumps(failed_trials if isinstance(failed_trials, list) else []),
            "error": payload.get("error"),
            "pause_requested": 1 if _as_bool(payload.get("pause_requested")) else 0,
            "cancel_requested": 1 if _as_bool(payload.get("cancel_requested")) else 0,
            "cancel_confirmed": 1 if _as_bool(payload.get("cancel_confirmed")) else 0,
            "lease_owner": payload.get("lease_owner"),
            "lease_token": payload.get("lease_token"),
            "lease_expires_at": payload.get("lease_expires_at"),
            "heartbeat_at": payload.get("heartbeat_at"),
            "attempt_number": int(payload.get("attempt_number") or 0),
            "worker_count": int(payload.get("worker_count") or 1),
            "created_at": now,
            "updated_at": now,
        }
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                  id, study_id, state, config_json, config_sha256, manifest_sha256,
                  progress_json, tentative_validation_best_json, run_ids_json,
                  failed_trials_json, error, pause_requested, cancel_requested,
                  cancel_confirmed, lease_owner, lease_token, lease_expires_at,
                  heartbeat_at, attempt_number, worker_count, created_at, updated_at
                ) VALUES (
                  :id, :study_id, :state, :config_json, :config_sha256, :manifest_sha256,
                  :progress_json, :tentative_validation_best_json, :run_ids_json,
                  :failed_trials_json, :error, :pause_requested, :cancel_requested,
                  :cancel_confirmed, :lease_owner, :lease_token, :lease_expires_at,
                  :heartbeat_at, :attempt_number, :worker_count, :created_at, :updated_at
                )
                """,
                row,
            )
        self._job_dir(job_id).mkdir(parents=True, exist_ok=True)
        self._artifacts_dir(job_id)
        return self.get(job_id)

    def get(self, job_id: str) -> dict[str, Any]:
        with self.db.snapshot() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Study job not found: {job_id}")
            trials = conn.execute(
                """
                SELECT trial_key, phase, status, result_path, result_sha256,
                       error, weighted_score, created_at, updated_at
                FROM trials WHERE job_id = ? ORDER BY id ASC
                """,
                (job_id,),
            ).fetchall()
            return self._assemble_job(row, trials)

    def update(self, job_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """Unfenced control-plane update (API pause/cancel/resume/enqueue)."""
        return self._update_internal(job_id, patch, fence=None)

    def update_fenced(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        patch: dict[str, Any],
    ) -> dict[str, Any]:
        """Worker update gated by lease_owner + lease_token."""
        return self._update_internal(
            job_id,
            patch,
            fence=(worker_id, lease_token),
        )

    def update_control(self, job_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """API-only control flags (pause/cancel) without requiring a lease."""
        allowed = {
            k: v
            for k, v in patch.items()
            if k
            in {
                "state",
                "pause_requested",
                "cancel_requested",
                "cancel_confirmed",
                "error",
                "lease_owner",
                "lease_token",
                "lease_expires_at",
                "heartbeat_at",
            }
        }
        return self.update(job_id, allowed)

    def _update_internal(
        self,
        job_id: str,
        patch: dict[str, Any],
        *,
        fence: tuple[str, str] | None,
    ) -> dict[str, Any]:
        filtered = {k: v for k, v in patch.items() if k in _JOB_PATCH_KEYS and v is not None}
        for key in ("pause_requested", "cancel_requested", "cancel_confirmed"):
            if key in patch:
                filtered[key] = patch[key]
        for key in (
            "manifest_sha256",
            "error",
            "lease_owner",
            "lease_token",
            "lease_expires_at",
            "heartbeat_at",
            "tentative_validation_best",
            "attempt_number",
        ):
            if key in patch:
                filtered[key] = patch[key]

        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Study job not found: {job_id}")
            current = dict(row)
            current.setdefault("lease_token", None)
            current.setdefault("attempt_number", 0)
            self._apply_filtered_patch(current, filtered)
            # Terminal states clear lease unless the patch explicitly sets lease fields.
            if str(current.get("state") or "") in _TERMINAL_STATES:
                if "lease_owner" not in patch:
                    current["lease_owner"] = None
                if "lease_token" not in patch:
                    current["lease_token"] = None
                if "lease_expires_at" not in patch:
                    current["lease_expires_at"] = None
            current["updated_at"] = _utc_now_iso()
            if fence is None:
                conn.execute(self._jobs_update_sql(fenced=False), current)
            else:
                worker_id, lease_token = fence
                current["_fence_owner"] = worker_id
                current["_fence_token"] = lease_token
                cur = conn.execute(self._jobs_update_sql(fenced=True), current)
                if cur.rowcount != 1:
                    raise LeaseLostError(
                        f"Lease lost for job {job_id}: fence owner/token mismatch"
                    )
            trials = conn.execute(
                """
                SELECT trial_key, phase, status, result_path, result_sha256,
                       error, weighted_score, created_at, updated_at
                FROM trials WHERE job_id = ? ORDER BY id ASC
                """,
                (job_id,),
            ).fetchall()
            return self._assemble_job(current, trials)

    @staticmethod
    def _jobs_update_sql(*, fenced: bool) -> str:
        where = "WHERE id = :id"
        if fenced:
            where = (
                "WHERE id = :id AND lease_owner = :_fence_owner "
                "AND lease_token = :_fence_token"
            )
        return f"""
                UPDATE jobs SET
                  state = :state,
                  config_json = :config_json,
                  config_sha256 = :config_sha256,
                  manifest_sha256 = :manifest_sha256,
                  progress_json = :progress_json,
                  tentative_validation_best_json = :tentative_validation_best_json,
                  run_ids_json = :run_ids_json,
                  failed_trials_json = :failed_trials_json,
                  error = :error,
                  pause_requested = :pause_requested,
                  cancel_requested = :cancel_requested,
                  cancel_confirmed = :cancel_confirmed,
                  lease_owner = :lease_owner,
                  lease_token = :lease_token,
                  lease_expires_at = :lease_expires_at,
                  heartbeat_at = :heartbeat_at,
                  attempt_number = :attempt_number,
                  worker_count = :worker_count,
                  updated_at = :updated_at
                {where}
                """

    @staticmethod
    def _apply_filtered_patch(current: dict[str, Any], filtered: dict[str, Any]) -> None:
        if "state" in filtered:
            current["state"] = str(filtered["state"])
        if "config" in filtered:
            if not isinstance(filtered["config"], dict):
                raise TypeError("config must be a dict")
            current["config_json"] = _dumps(filtered["config"])
        if "config_sha256" in filtered:
            current["config_sha256"] = str(filtered["config_sha256"])
        if "manifest_sha256" in filtered:
            current["manifest_sha256"] = filtered["manifest_sha256"]
        if "progress" in filtered:
            if not isinstance(filtered["progress"], dict):
                raise TypeError("progress must be a dict")
            current["progress_json"] = _dumps(filtered["progress"])
        if "tentative_validation_best" in filtered:
            tv = filtered["tentative_validation_best"]
            current["tentative_validation_best_json"] = _dumps(tv) if tv is not None else None
        if "run_ids" in filtered:
            if not isinstance(filtered["run_ids"], list):
                raise TypeError("run_ids must be a list")
            current["run_ids_json"] = _dumps(filtered["run_ids"])
        if "failed_trials" in filtered:
            if not isinstance(filtered["failed_trials"], list):
                raise TypeError("failed_trials must be a list")
            current["failed_trials_json"] = _dumps(filtered["failed_trials"])
        if "error" in filtered:
            current["error"] = filtered["error"]
        if "pause_requested" in filtered:
            current["pause_requested"] = 1 if _as_bool(filtered["pause_requested"]) else 0
        if "cancel_requested" in filtered:
            current["cancel_requested"] = 1 if _as_bool(filtered["cancel_requested"]) else 0
        if "cancel_confirmed" in filtered:
            current["cancel_confirmed"] = 1 if _as_bool(filtered["cancel_confirmed"]) else 0
        if "lease_owner" in filtered:
            current["lease_owner"] = filtered["lease_owner"]
        if "lease_token" in filtered:
            current["lease_token"] = filtered["lease_token"]
        if "lease_expires_at" in filtered:
            current["lease_expires_at"] = filtered["lease_expires_at"]
        if "heartbeat_at" in filtered:
            current["heartbeat_at"] = filtered["heartbeat_at"]
        if "attempt_number" in filtered:
            current["attempt_number"] = int(filtered["attempt_number"])
        if "worker_count" in filtered:
            current["worker_count"] = int(filtered["worker_count"])

    def list_for_study(self, study_id: str) -> list[dict[str, Any]]:
        with self.db.snapshot() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE study_id = ? ORDER BY created_at DESC",
                (study_id,),
            ).fetchall()
            return [self._assemble_job(row, []) for row in rows]

    def list_active(self) -> list[dict[str, Any]]:
        with self.db.snapshot() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE state IN ('QUEUED', 'RUNNING', 'PAUSING', 'PAUSED')"
            ).fetchall()
            return [self._assemble_job(row, []) for row in rows]

    def checkpoint_path(self, job_id: str, trial_key: str) -> Path:
        with self.db.snapshot() as conn:
            row = conn.execute(
                "SELECT result_path FROM trials WHERE job_id = ? AND trial_key = ?",
                (job_id, trial_key),
            ).fetchone()
        if row and row["result_path"]:
            return Path(row["result_path"])
        safe = hashlib.sha256(trial_key.encode("utf-8")).hexdigest()[:24]
        return self._artifacts_dir(job_id) / f"{safe}.json"

    def save_checkpoint(self, job_id: str, trial_key: str, payload: dict[str, Any]) -> None:
        """Unfenced trial write (legacy / migration). Prefer commit_trial_fenced for workers."""
        now = _utc_now_iso()
        record, digest, artifact_path, status, phase, error, weighted_score = self._prepare_trial_artifact(
            job_id, trial_key, payload, now=now
        )
        atomic_write_json(artifact_path, record)
        with self.db.transaction() as conn:
            self._insert_trial_row(
                conn,
                job_id=job_id,
                trial_key=trial_key,
                phase=phase,
                status=status,
                result_path=str(artifact_path),
                digest=digest,
                error=error,
                weighted_score=weighted_score,
                now=now,
            )

    def commit_trial_fenced(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        trial_key: str,
        payload: dict[str, Any],
    ) -> None:
        """Write trial checkpoint only while holding lease_owner + lease_token."""
        now = _utc_now_iso()
        record, digest, artifact_path, status, phase, error, weighted_score = self._prepare_trial_artifact(
            job_id, trial_key, payload, now=now
        )
        atomic_write_json(artifact_path, record)
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                SELECT 1 FROM jobs
                WHERE id = ? AND lease_owner = ? AND lease_token = ?
                """,
                (job_id, worker_id, lease_token),
            )
            if cur.fetchone() is None:
                exists = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if exists is None:
                    raise KeyError(f"Study job not found: {job_id}")
                raise LeaseLostError(
                    f"Lease lost for job {job_id}: cannot commit trial {trial_key}"
                )
            self._insert_trial_row(
                conn,
                job_id=job_id,
                trial_key=trial_key,
                phase=phase,
                status=status,
                result_path=str(artifact_path),
                digest=digest,
                error=error,
                weighted_score=weighted_score,
                now=now,
            )

    def _prepare_trial_artifact(
        self,
        job_id: str,
        trial_key: str,
        payload: dict[str, Any],
        *,
        now: str,
    ) -> tuple[dict[str, Any], str, Path, str, Any, Any, float | None]:
        record = {
            "trial_key": trial_key,
            "saved_at": now,
            **payload,
        }
        digest = sha256_json(record)
        artifact_path = self._artifacts_dir(job_id) / f"{digest}.json"
        status = str(payload.get("status") or "completed")
        phase = payload.get("phase")
        error = payload.get("error")
        weighted = payload.get("weighted_score")
        weighted_score = float(weighted) if weighted is not None else None
        return record, digest, artifact_path, status, phase, error, weighted_score

    @staticmethod
    def _insert_trial_row(
        conn: Any,
        *,
        job_id: str,
        trial_key: str,
        phase: Any,
        status: str,
        result_path: str,
        digest: str,
        error: Any,
        weighted_score: float | None,
        now: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO trials (
              job_id, trial_key, phase, status, result_path, result_sha256,
              error, weighted_score, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id, trial_key) DO UPDATE SET
              phase = excluded.phase,
              status = excluded.status,
              result_path = excluded.result_path,
              result_sha256 = excluded.result_sha256,
              error = excluded.error,
              weighted_score = excluded.weighted_score,
              updated_at = excluded.updated_at
            WHERE trials.status != 'completed'
            """,
            (
                job_id,
                trial_key,
                phase,
                status,
                result_path,
                digest,
                error,
                weighted_score,
                now,
                now,
            ),
        )

    def load_checkpoint(self, job_id: str, trial_key: str) -> dict[str, Any] | None:
        with self.db.snapshot() as conn:
            row = conn.execute(
                """
                SELECT result_path, result_sha256, status
                FROM trials WHERE job_id = ? AND trial_key = ?
                """,
                (job_id, trial_key),
            ).fetchone()
        if row is None or not row["result_path"]:
            return None
        path = Path(row["result_path"])
        if not path.exists():
            return None
        try:
            data = _loads(path.read_text(encoding="utf-8"), label=f"checkpoint:{trial_key}")
        except ValueError:
            raise
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt checkpoint payload for {trial_key}")
        if row["result_sha256"] and sha256_json(data) != row["result_sha256"]:
            raise ValueError(f"Checkpoint sha256 mismatch for {trial_key}")
        return data

    def list_checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        with self.db.snapshot() as conn:
            rows = conn.execute(
                """
                SELECT trial_key, result_path, status
                FROM trials WHERE job_id = ? ORDER BY id ASC
                """,
                (job_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            if not row["result_path"]:
                continue
            path = Path(row["result_path"])
            if not path.exists():
                continue
            data = _loads(path.read_text(encoding="utf-8"), label=f"checkpoint:{row['trial_key']}")
            if not isinstance(data, dict):
                raise ValueError(f"Corrupt checkpoint payload for {row['trial_key']}")
            out.append(data)
        return out

    def claim_job(self, worker_id: str, lease_seconds: int = 60) -> dict[str, Any] | None:
        now = _utc_now()
        now_iso = now.isoformat()
        expires = (now + timedelta(seconds=int(lease_seconds))).isoformat()
        lease_token = uuid.uuid4().hex
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE state = 'QUEUED'
                   OR (
                     state = 'RUNNING'
                     AND lease_expires_at IS NOT NULL
                     AND lease_expires_at < ?
                   )
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (now_iso,),
            ).fetchone()
            if row is None:
                return None
            job_id = row["id"]
            cur = conn.execute(
                """
                UPDATE jobs SET
                  state = 'RUNNING',
                  lease_owner = ?,
                  lease_token = ?,
                  attempt_number = COALESCE(attempt_number, 0) + 1,
                  lease_expires_at = ?,
                  heartbeat_at = ?,
                  updated_at = ?
                WHERE id = ?
                  AND (
                    state = 'QUEUED'
                    OR (
                      state = 'RUNNING'
                      AND lease_expires_at IS NOT NULL
                      AND lease_expires_at < ?
                    )
                  )
                """,
                (worker_id, lease_token, expires, now_iso, now_iso, job_id, now_iso),
            )
            if cur.rowcount != 1:
                return None
            refreshed = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if refreshed is None:
                return None
            trials = conn.execute(
                """
                SELECT trial_key, phase, status, result_path, result_sha256,
                       error, weighted_score, created_at, updated_at
                FROM trials WHERE job_id = ? ORDER BY id ASC
                """,
                (job_id,),
            ).fetchall()
            return self._assemble_job(refreshed, trials)

    def heartbeat(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        lease_seconds: int = 60,
    ) -> dict[str, Any]:
        now = _utc_now()
        now_iso = now.isoformat()
        expires = (now + timedelta(seconds=int(lease_seconds))).isoformat()
        with self.db.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Study job not found: {job_id}")
            cur = conn.execute(
                """
                UPDATE jobs SET
                  heartbeat_at = ?,
                  lease_expires_at = ?,
                  updated_at = ?
                WHERE id = ? AND lease_owner = ? AND lease_token = ?
                """,
                (now_iso, expires, now_iso, job_id, worker_id, lease_token),
            )
            if cur.rowcount != 1:
                raise LeaseLostError(
                    f"Lease lost for job {job_id}: heartbeat rejected for worker {worker_id}"
                )
            refreshed = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._assemble_job(refreshed, [])

    def release(self, job_id: str, worker_id: str, lease_token: str) -> dict[str, Any]:
        now_iso = _utc_now_iso()
        with self.db.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Study job not found: {job_id}")
            cur = conn.execute(
                """
                UPDATE jobs SET
                  lease_owner = NULL,
                  lease_token = NULL,
                  lease_expires_at = NULL,
                  updated_at = ?
                WHERE id = ? AND lease_owner = ? AND lease_token = ?
                """,
                (now_iso, job_id, worker_id, lease_token),
            )
            if cur.rowcount != 1:
                raise LeaseLostError(
                    f"Lease lost for job {job_id}: release rejected for worker {worker_id}"
                )
            refreshed = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._assemble_job(refreshed, [])

    def confirm_cancel(
        self,
        job_id: str,
        worker_id: str | None = None,
        lease_token: str | None = None,
    ) -> dict[str, Any]:
        now_iso = _utc_now_iso()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Study job not found: {job_id}")
            if worker_id is not None and lease_token is not None:
                cur = conn.execute(
                    """
                    UPDATE jobs SET
                      state = 'CANCELLED',
                      cancel_requested = 1,
                      cancel_confirmed = 1,
                      lease_owner = NULL,
                      lease_token = NULL,
                      lease_expires_at = NULL,
                      updated_at = ?
                    WHERE id = ? AND lease_owner = ? AND lease_token = ?
                    """,
                    (now_iso, job_id, worker_id, lease_token),
                )
                if cur.rowcount != 1:
                    raise LeaseLostError(
                        f"Lease lost for job {job_id}: confirm_cancel rejected"
                    )
            else:
                if worker_id is not None and row["lease_owner"] not in (None, worker_id):
                    raise PermissionError(f"Lease not owned by worker {worker_id}")
                conn.execute(
                    """
                    UPDATE jobs SET
                      state = 'CANCELLED',
                      cancel_requested = 1,
                      cancel_confirmed = 1,
                      lease_owner = NULL,
                      lease_token = NULL,
                      lease_expires_at = NULL,
                      updated_at = ?
                    WHERE id = ?
                    """,
                    (now_iso, job_id),
                )
            refreshed = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._assemble_job(refreshed, [])

    def _assemble_job(self, row: Any, trials: list[Any]) -> dict[str, Any]:
        data = dict(row) if not isinstance(row, dict) else row
        config = _loads(data["config_json"], label="config_json")
        progress = _loads(data["progress_json"], label="progress_json")
        run_ids = _loads(data["run_ids_json"], label="run_ids_json")
        failed_trials = _loads(data["failed_trials_json"], label="failed_trials_json")
        if not isinstance(config, dict):
            raise ValueError("config_json must decode to an object")
        if not isinstance(progress, dict):
            raise ValueError("progress_json must decode to an object")
        if not isinstance(run_ids, list):
            raise ValueError("run_ids_json must decode to an array")
        if not isinstance(failed_trials, list):
            raise ValueError("failed_trials_json must decode to an array")

        tentative_raw = data.get("tentative_validation_best_json")
        tentative = _loads(tentative_raw, label="tentative_validation_best_json") if tentative_raw else None

        completed_trials = [
            t["trial_key"] if not isinstance(t, dict) else t["trial_key"]
            for t in trials
            if (t["status"] if not isinstance(t, dict) else t["status"]) == "completed"
        ]
        trial_summaries = []
        for t in trials:
            td = dict(t)
            trial_summaries.append(
                {
                    "trial_key": td["trial_key"],
                    "phase": td.get("phase"),
                    "status": td["status"],
                    "result_path": td.get("result_path"),
                    "result_sha256": td.get("result_sha256"),
                    "error": td.get("error"),
                    "weighted_score": td.get("weighted_score"),
                    "created_at": td.get("created_at"),
                    "updated_at": td.get("updated_at"),
                }
            )

        return {
            "id": data["id"],
            "study_id": data["study_id"],
            "state": data["state"],
            "config": config,
            "config_sha256": data["config_sha256"],
            "manifest_sha256": data.get("manifest_sha256"),
            "progress": progress,
            "tentative_validation_best": tentative,
            "run_ids": run_ids,
            "failed_trials": failed_trials,
            "completed_trials": completed_trials,
            "trials": trial_summaries,
            "error": data.get("error"),
            "pause_requested": _as_bool(data.get("pause_requested")),
            "cancel_requested": _as_bool(data.get("cancel_requested")),
            "cancel_confirmed": _as_bool(data.get("cancel_confirmed")),
            "lease_owner": data.get("lease_owner"),
            "lease_token": data.get("lease_token"),
            "lease_expires_at": data.get("lease_expires_at"),
            "heartbeat_at": data.get("heartbeat_at"),
            "attempt_number": int(data.get("attempt_number") or 0),
            "worker_count": int(data.get("worker_count") or 1),
            "created_at": data["created_at"],
            "updated_at": data["updated_at"],
        }

    def assert_lease(self, job_id: str, worker_id: str, lease_token: str) -> None:
        with self.db.snapshot() as conn:
            row = conn.execute(
                """
                SELECT lease_owner, lease_token FROM jobs WHERE id = ?
                """,
                (job_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Study job not found: {job_id}")
        if row["lease_owner"] != worker_id or row["lease_token"] != lease_token:
            raise LeaseLostError(
                f"Lease lost for job {job_id}: owner/token mismatch"
            )

    @staticmethod
    def _publication_row_to_dict(row: Any) -> dict[str, Any]:
        data = dict(row)
        return {
            "publication_id": data["publication_id"],
            "job_id": data["job_id"],
            "run_key": data["run_key"],
            "run_id": data.get("run_id"),
            "study_id": data["study_id"],
            "study_version": int(data["study_version"]),
            "seed": int(data["seed"]),
            "run_kind": data["run_kind"],
            "manifest_sha256": data["manifest_sha256"],
            "payload_path": data["payload_path"],
            "payload_sha256": data["payload_sha256"],
            "state": data["state"],
            "lease_token": data.get("lease_token"),
            "created_at": data["created_at"],
            "published_at": data.get("published_at"),
        }

    def get_publication_by_run_key(self, run_key: str) -> dict[str, Any] | None:
        with self.db.snapshot() as conn:
            row = conn.execute(
                "SELECT * FROM publications WHERE run_key = ?",
                (run_key,),
            ).fetchone()
        if row is None:
            return None
        return self._publication_row_to_dict(row)

    def list_publications_for_job(
        self,
        job_id: str,
        *,
        state: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.db.snapshot() as conn:
            if state is None:
                rows = conn.execute(
                    "SELECT * FROM publications WHERE job_id = ? ORDER BY created_at ASC",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM publications
                    WHERE job_id = ? AND state = ?
                    ORDER BY created_at ASC
                    """,
                    (job_id, state),
                ).fetchall()
        return [self._publication_row_to_dict(r) for r in rows]

    def upsert_publication_prepared(
        self,
        *,
        publication_id: str,
        job_id: str,
        run_key: str,
        run_id: str,
        study_id: str,
        study_version: int,
        seed: int,
        run_kind: str,
        manifest_sha256: str,
        payload_path: str,
        payload_sha256: str,
        lease_token: str | None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO publications (
                  publication_id, job_id, run_key, run_id, study_id, study_version,
                  seed, run_kind, manifest_sha256, payload_path, payload_sha256,
                  state, lease_token, created_at, published_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PREPARED', ?, ?, NULL)
                ON CONFLICT(run_key) DO UPDATE SET
                  publication_id = excluded.publication_id,
                  job_id = excluded.job_id,
                  run_id = excluded.run_id,
                  study_id = excluded.study_id,
                  study_version = excluded.study_version,
                  seed = excluded.seed,
                  run_kind = excluded.run_kind,
                  manifest_sha256 = excluded.manifest_sha256,
                  payload_path = excluded.payload_path,
                  payload_sha256 = excluded.payload_sha256,
                  state = CASE
                    WHEN publications.state = 'PUBLISHED' THEN publications.state
                    ELSE 'PREPARED'
                  END,
                  lease_token = excluded.lease_token
                """,
                (
                    publication_id,
                    job_id,
                    run_key,
                    run_id,
                    study_id,
                    int(study_version),
                    int(seed),
                    run_kind,
                    manifest_sha256,
                    payload_path,
                    payload_sha256,
                    lease_token,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM publications WHERE run_key = ?",
                (run_key,),
            ).fetchone()
        return self._publication_row_to_dict(row)

    def mark_publication_published(
        self,
        run_key: str,
        *,
        worker_id: str,
        lease_token: str,
        job_id: str,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                SELECT 1 FROM jobs
                WHERE id = ? AND lease_owner = ? AND lease_token = ?
                """,
                (job_id, worker_id, lease_token),
            )
            if cur.fetchone() is None:
                exists = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if exists is None:
                    raise KeyError(f"Study job not found: {job_id}")
                raise LeaseLostError(
                    f"Lease lost for job {job_id}: cannot mark publication PUBLISHED"
                )
            if run_id is not None:
                conn.execute(
                    """
                    UPDATE publications SET
                      state = 'PUBLISHED',
                      published_at = ?,
                      run_id = ?
                    WHERE run_key = ?
                    """,
                    (now, run_id, run_key),
                )
            else:
                conn.execute(
                    """
                    UPDATE publications SET
                      state = 'PUBLISHED',
                      published_at = ?
                    WHERE run_key = ?
                    """,
                    (now, run_key),
                )
            row = conn.execute(
                "SELECT * FROM publications WHERE run_key = ?",
                (run_key,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Publication not found: {run_key}")
        return self._publication_row_to_dict(row)

    def _migrate_job_json_once(self) -> None:
        """Import legacy data/study_jobs/*/job.json into SQLite (skip existing ids)."""
        if not self.root.exists():
            return
        for path in sorted(self.root.glob("*/job.json")):
            try:
                raw = path.read_text(encoding="utf-8")
                data = json.loads(raw)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not data.get("id"):
                continue
            job_id = str(data["id"])
            with self.db.transaction() as conn:
                exists = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if exists is not None:
                    continue
                now = _utc_now_iso()
                config = data.get("config") if isinstance(data.get("config"), dict) else {}
                progress = data.get("progress") if isinstance(data.get("progress"), dict) else {}
                run_ids = data.get("run_ids") if isinstance(data.get("run_ids"), list) else []
                failed = data.get("failed_trials") if isinstance(data.get("failed_trials"), list) else []
                tentative = data.get("tentative_validation_best")
                conn.execute(
                    """
                    INSERT INTO jobs (
                      id, study_id, state, config_json, config_sha256, manifest_sha256,
                      progress_json, tentative_validation_best_json, run_ids_json,
                      failed_trials_json, error, pause_requested, cancel_requested,
                      cancel_confirmed, lease_owner, lease_token, lease_expires_at,
                      heartbeat_at, attempt_number, worker_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        str(data.get("study_id") or ""),
                        str(data.get("state") or "QUEUED"),
                        _dumps(config),
                        str(data.get("config_sha256") or sha256_json(config)),
                        data.get("manifest_sha256"),
                        _dumps(progress),
                        _dumps(tentative) if tentative is not None else None,
                        _dumps(run_ids),
                        _dumps(failed),
                        data.get("error"),
                        1 if _as_bool(data.get("pause_requested")) else 0,
                        1 if _as_bool(data.get("cancel_requested")) else 0,
                        1 if _as_bool(data.get("cancel_confirmed")) else 0,
                        data.get("lease_owner"),
                        data.get("lease_token"),
                        data.get("lease_expires_at"),
                        data.get("heartbeat_at"),
                        int(data.get("attempt_number") or 0),
                        int(data.get("worker_count") or 1),
                        str(data.get("created_at") or now),
                        str(data.get("updated_at") or now),
                    ),
                )
            cp_dir = path.parent / "checkpoints"
            if cp_dir.is_dir():
                for cp in cp_dir.glob("*.json"):
                    try:
                        payload = json.loads(cp.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if not isinstance(payload, dict) or not payload.get("trial_key"):
                        continue
                    try:
                        self.save_checkpoint(job_id, str(payload["trial_key"]), payload)
                    except Exception:
                        continue

