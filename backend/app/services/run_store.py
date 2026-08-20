"""Persistent Run storage: SQLite metadata + content-addressed JSON artifacts."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.services.atomic_io import (
    sha256_bytes,
    sha256_json,
    write_content_addressed_json,
)
from app.services.run_identity import deterministic_run_id, make_run_key


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "runs"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  run_key TEXT UNIQUE NOT NULL,
  study_id TEXT,
  job_id TEXT,
  seed INTEGER,
  run_kind TEXT,
  manifest_sha256 TEXT,
  payload_path TEXT NOT NULL,
  payload_sha256 TEXT NOT NULL,
  summary_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_study_id ON runs(study_id);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);
"""


class RunStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else _default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.root / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "runs.sqlite3"
        self._ensure_schema()
        self._migrate_legacy_json_once()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_RUNS_SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(payload)
        run_key = self._resolve_run_key(prepared)
        if run_key.startswith("legacy:") and not prepared.get("id"):
            prepared["id"] = run_key[len("legacy:") :]
        record, _created = self.create_if_absent(run_key=run_key, payload=prepared)
        return record

    def create_if_absent(
        self,
        run_key: str,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        run_key = str(run_key)
        if payload.get("id"):
            run_id = str(payload["id"])
        elif run_key.startswith("legacy:"):
            run_id = run_key[len("legacy:") :]
        else:
            run_id = deterministic_run_id(run_key)
        record = dict(payload)
        record["id"] = run_id
        record["run_key"] = run_key
        record["created_at"] = payload.get("created_at") or _utc_now_iso()

        manifest = record.get("manifest")
        if record.get("manifest_sha256") is None and isinstance(manifest, dict):
            record["manifest_sha256"] = sha256_json(manifest)

        path, digest = write_content_addressed_json(self.artifacts_dir, record)
        summary = self._summary(record)
        now = record["created_at"]

        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM runs WHERE run_key = ?",
                (run_key,),
            ).fetchone()
            if existing is not None:
                if existing["payload_sha256"] != digest:
                    raise ValueError(
                        f"run_key collision with different payload_sha256: {run_key}"
                    )
                return self.get(existing["id"]), False

            by_id = conn.execute(
                "SELECT * FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if by_id is not None:
                if by_id["payload_sha256"] != digest:
                    raise ValueError(
                        f"run id collision with different payload_sha256: {run_id}"
                    )
                return self.get(by_id["id"]), False

            conn.execute(
                """
                INSERT INTO runs (
                  id, run_key, study_id, job_id, seed, run_kind, manifest_sha256,
                  payload_path, payload_sha256, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    run_key,
                    record.get("study_id"),
                    record.get("job_id"),
                    record.get("seed"),
                    record.get("run_kind"),
                    record.get("manifest_sha256"),
                    str(path),
                    digest,
                    json.dumps(summary, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )
        return self.get(run_id), True

    def list(self, *, study_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if study_id:
                rows = conn.execute(
                    """
                    SELECT summary_json FROM runs
                    WHERE study_id = ?
                    ORDER BY created_at DESC
                    """,
                    (study_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT summary_json FROM runs ORDER BY created_at DESC"
                ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["summary_json"])
            if isinstance(data, dict):
                items.append(data)
        return items

    def get(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Run not found: {run_id}")
        path = Path(row["payload_path"])
        if not path.exists():
            raise KeyError(f"Run artifact missing: {run_id}")
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if digest != row["payload_sha256"]:
            raise ValueError(f"Run payload sha256 mismatch: {run_id}")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt run payload: {run_id}")
        return data

    def get_by_run_key(self, run_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM runs WHERE run_key = ?",
                (run_key,),
            ).fetchone()
        if row is None:
            return None
        return self.get(row["id"])

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data.get("id"),
            "study_id": data.get("study_id"),
            "created_at": data.get("created_at"),
            "status": data.get("status", "completed"),
            "seed": data.get("seed"),
            "selected_pipeline_label": data.get("selected_pipeline_label", ""),
            "record_count": len(data.get("raw_records") or []),
            "run_kind": data.get("run_kind"),
            "job_id": data.get("job_id"),
            "run_key": data.get("run_key"),
        }

    def _resolve_run_key(self, payload: dict[str, Any]) -> str:
        if payload.get("run_key"):
            return str(payload["run_key"])
        study_id = payload.get("study_id")
        job_id = payload.get("job_id")
        seed = payload.get("seed")
        run_kind = payload.get("run_kind")
        manifest_sha = payload.get("manifest_sha256")
        if manifest_sha is None and isinstance(payload.get("manifest"), dict):
            manifest_sha = sha256_json(payload["manifest"])
        if (
            study_id is not None
            and job_id is not None
            and seed is not None
            and run_kind is not None
            and manifest_sha is not None
        ):
            study_version = payload.get("study_version", 1)
            return make_run_key(
                study_id=str(study_id),
                study_version=int(study_version),
                job_id=str(job_id),
                seed=int(seed),
                run_kind=str(run_kind),
                manifest_sha256=str(manifest_sha),
            )
        run_id = str(payload.get("id") or uuid.uuid4())
        return f"legacy:{run_id}"

    def _migrate_legacy_json_once(self) -> None:
        if not self.root.exists():
            return
        for path in sorted(self.root.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not data.get("id"):
                continue
            run_id = str(data["id"])
            with self._connect() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM runs WHERE id = ?",
                    (run_id,),
                ).fetchone()
            if exists is not None:
                continue
            try:
                if "run_key" not in data:
                    data["run_key"] = f"legacy:{run_id}"
                self.create_if_absent(str(data["run_key"]), data)
            except Exception:
                continue
