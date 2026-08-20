"""SQLite WAL persistence for Study Job metadata."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  study_id TEXT NOT NULL,
  state TEXT NOT NULL,
  config_json TEXT NOT NULL,
  config_sha256 TEXT NOT NULL,
  manifest_sha256 TEXT,
  progress_json TEXT NOT NULL DEFAULT '{}',
  tentative_validation_best_json TEXT,
  run_ids_json TEXT NOT NULL DEFAULT '[]',
  failed_trials_json TEXT NOT NULL DEFAULT '[]',
  error TEXT,
  pause_requested INTEGER NOT NULL DEFAULT 0,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  cancel_confirmed INTEGER NOT NULL DEFAULT 0,
  lease_owner TEXT,
  lease_token TEXT,
  lease_expires_at TEXT,
  heartbeat_at TEXT,
  attempt_number INTEGER NOT NULL DEFAULT 0,
  worker_count INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  trial_key TEXT NOT NULL,
  phase TEXT,
  status TEXT NOT NULL,
  result_path TEXT,
  result_sha256 TEXT,
  error TEXT,
  weighted_score REAL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(job_id, trial_key)
);

CREATE TABLE IF NOT EXISTS publications (
  publication_id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  run_key TEXT NOT NULL,
  run_id TEXT,
  study_id TEXT NOT NULL,
  study_version INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  run_kind TEXT NOT NULL,
  manifest_sha256 TEXT NOT NULL,
  payload_path TEXT NOT NULL,
  payload_sha256 TEXT NOT NULL,
  state TEXT NOT NULL,
  lease_token TEXT,
  created_at TEXT NOT NULL,
  published_at TEXT,
  UNIQUE(run_key)
);

CREATE INDEX IF NOT EXISTS idx_jobs_study_id ON jobs(study_id);
CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_trials_job_id ON trials(job_id);
CREATE INDEX IF NOT EXISTS idx_publications_job ON publications(job_id);
"""


def default_db_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "study_jobs.sqlite3"


class StudyJobDB:
    """Thin SQLite connection helper with WAL + busy timeout."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.path),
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
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_columns(conn)

    @staticmethod
    def _migrate_columns(conn: sqlite3.Connection) -> None:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "lease_token" not in cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN lease_token TEXT")
        if "attempt_number" not in cols:
            conn.execute(
                "ALTER TABLE jobs ADD COLUMN attempt_number INTEGER NOT NULL DEFAULT 0"
            )

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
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

    @contextmanager
    def snapshot(self) -> Iterator[sqlite3.Connection]:
        """Read-only consistent snapshot (shared lock)."""
        conn = self.connect()
        try:
            conn.execute("BEGIN")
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

