"""Persistent Study storage: SQLite metadata with transactional meta updates."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.evaluation.domains import resolve_evaluation_domain
from app.core.study_lifecycle import (
    StudyLifecycleState,
    advance_lifecycle,
    normalize_lifecycle,
)


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "studies"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_STUDIES_SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
  id TEXT PRIMARY KEY,
  meta_json TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_studies_updated_at ON studies(updated_at);
"""


class StudyStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else _default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "studies.sqlite3"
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
            conn.executescript(_STUDIES_SCHEMA)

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

    def _write_meta(self, conn: sqlite3.Connection, study_id: str, data: dict[str, Any]) -> None:
        now = _utc_now_iso()
        meta = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
        conn.execute(
            """
            INSERT INTO studies (id, meta_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              meta_json = excluded.meta_json,
              updated_at = excluded.updated_at
            """,
            (study_id, meta, now),
        )

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        study_id = payload.get("id") or str(uuid.uuid4())
        record = dict(payload)
        record["id"] = study_id
        record["created_at"] = payload.get("created_at") or _utc_now_iso()
        record.setdefault("status", "draft")
        record.setdefault("lifecycle_state", StudyLifecycleState.DRAFT.value)
        record.setdefault("profile", "research_exact")
        record.setdefault("version", 1)
        record.setdefault("lock_test_results", False)
        record.setdefault("test_evaluated", False)
        record.setdefault("run_ids", [])
        record.setdefault("verification_run_ids", [])
        if not record.get("evaluation_domain"):
            record["evaluation_domain"] = resolve_evaluation_domain(record, record.get("goal_id"))
        eval_cfg = dict(record.get("evaluation_config") or {})
        if record.get("profile") == "research_exact":
            eval_cfg.setdefault("empty_ground_truth_policy", "exclude")
            eval_cfg.setdefault("detection_out_of_bounds_policy", "error")
        record["evaluation_config"] = eval_cfg
        if record.get("profile") == "research_exact" and "preview_max_side" not in payload:
            record["preview_max_side"] = None
        with self._transaction() as conn:
            self._write_meta(conn, study_id, record)
        return self.get(study_id)

    def update(self, study_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT meta_json FROM studies WHERE id = ?",
                (study_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Study not found: {study_id}")
            data = json.loads(row["meta_json"])
            data.update({k: v for k, v in patch.items() if v is not None})
            self._write_meta(conn, study_id, data)
            return data

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT meta_json FROM studies ORDER BY updated_at DESC"
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["meta_json"])
            if isinstance(data, dict):
                items.append(self._summary(data))
        return items

    def get(self, study_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT meta_json FROM studies WHERE id = ?",
                (study_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Study not found: {study_id}")
        data = json.loads(row["meta_json"])
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt study meta: {study_id}")
        return data

    def append_run_id(self, study_id: str, run_id: str) -> dict[str, Any]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT meta_json FROM studies WHERE id = ?",
                (study_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Study not found: {study_id}")
            data = json.loads(row["meta_json"])
            run_ids = list(data.get("run_ids") or [])
            if run_id not in run_ids:
                run_ids.append(run_id)
            data["run_ids"] = run_ids
            self._write_meta(conn, study_id, data)
            return data

    def append_verification_run(self, study_id: str, run_id: str) -> dict[str, Any]:
        """Append to run_ids and verification_run_ids without sealing or flipping primary."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT meta_json FROM studies WHERE id = ?",
                (study_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Study not found: {study_id}")
            data = json.loads(row["meta_json"])
            run_ids = list(data.get("run_ids") or [])
            if run_id not in run_ids:
                run_ids.append(run_id)
            data["run_ids"] = run_ids
            v_ids = list(data.get("verification_run_ids") or [])
            if run_id not in v_ids:
                v_ids.append(run_id)
            data["verification_run_ids"] = v_ids
            self._write_meta(conn, study_id, data)
            return data

    def seal_after_primary_publication(
        self,
        study_id: str,
        *,
        run_ids: list[str],
        evaluation_domain: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Advance lifecycle to SEALED after successful primary publication."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT meta_json FROM studies WHERE id = ?",
                (study_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Study not found: {study_id}")
            data = json.loads(row["meta_json"])
            merged = list(data.get("run_ids") or [])
            for rid in run_ids:
                if rid not in merged:
                    merged.append(rid)
            data["run_ids"] = merged
            if evaluation_domain is not None:
                data["evaluation_domain"] = evaluation_domain
            for key, value in extra.items():
                if value is not None:
                    data[key] = value
            order = [
                StudyLifecycleState.DRAFT,
                StudyLifecycleState.SEARCH_COMPLETED,
                StudyLifecycleState.VALIDATION_SELECTED,
                StudyLifecycleState.TEST_EVALUATED,
                StudyLifecycleState.SEALED,
            ]
            for target in (
                StudyLifecycleState.SEARCH_COMPLETED,
                StudyLifecycleState.VALIDATION_SELECTED,
                StudyLifecycleState.TEST_EVALUATED,
                StudyLifecycleState.SEALED,
            ):
                cur = normalize_lifecycle(
                    data.get("lifecycle_state") or data.get("status")
                )
                if order.index(cur) < order.index(target):
                    advance_lifecycle(data, target)
            data["lock_test_results"] = True
            data["test_evaluated"] = True
            self._write_meta(conn, study_id, data)
            return data

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data.get("id"),
            "name": data.get("name"),
            "dataset_id": data.get("dataset_id"),
            "goal_id": data.get("goal_id"),
            "strategy": data.get("strategy"),
            "created_at": data.get("created_at"),
            "status": data.get("status", "draft"),
            "lifecycle_state": data.get("lifecycle_state", StudyLifecycleState.DRAFT.value),
            "profile": data.get("profile", "research_exact"),
            "version": int(data.get("version", 1)),
            "tags": data.get("tags") or [],
            "notes": data.get("notes") or "",
            "run_count": len(data.get("run_ids") or []),
            "lock_test_results": bool(data.get("lock_test_results", False)),
            "test_evaluated": bool(data.get("test_evaluated", False)),
            "evaluation_domain": data.get("evaluation_domain"),
        }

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
            study_id = str(data["id"])
            with self._connect() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM studies WHERE id = ?",
                    (study_id,),
                ).fetchone()
            if exists is not None:
                continue
            try:
                with self._transaction() as conn:
                    self._write_meta(conn, study_id, data)
            except Exception:
                continue
