"""Deterministic run identity (run_key / run_id)."""

from __future__ import annotations

import hashlib


def make_run_key(
    *,
    study_id: str,
    study_version: int | str,
    job_id: str,
    seed: int | str,
    run_kind: str,
    manifest_sha256: str,
) -> str:
    """Stable sha256 hex over concatenated identity fields."""
    parts = (
        str(study_id),
        str(int(study_version)),
        str(job_id),
        str(int(seed)),
        str(run_kind),
        str(manifest_sha256),
    )
    raw = "\x1f".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def deterministic_run_id(run_key: str) -> str:
    """Full hex run_key is used as the Run id."""
    return run_key
