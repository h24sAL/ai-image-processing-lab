"""Measured determinism audit for core algorithms (may be slower)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.determinism_audit import AUDIT_TARGETS, audit_all_targets
from app.core.determinism_registry import (
    DEFAULT_AUDIT_PATH,
    load_determinism_registry,
    measured_deterministic_ids,
    measured_nondeterministic_ids,
    save_determinism_registry,
)

# Register builtins for PipelineEngine lookups.
import app.core.algorithms  # noqa: F401


@pytest.mark.slow
def test_determinism_audit_writes_registry_and_matches_measurement() -> None:
    # Fewer runs still catch instability; keep wall time reasonable in CI.
    payload = audit_all_targets(runs=10, seed=42)
    assert set(payload["targets"]) == set(AUDIT_TARGETS)
    assert set(payload["algorithms"]) == set(AUDIT_TARGETS)

    path = save_determinism_registry(payload, DEFAULT_AUDIT_PATH)
    assert path.is_file()

    loaded = load_determinism_registry(path)
    assert loaded is not None
    assert loaded["deterministic"] == payload["deterministic"]
    assert loaded["nondeterministic"] == payload["nondeterministic"]

    measured_det = measured_deterministic_ids(path)
    measured_nondet = measured_nondeterministic_ids(path)
    assert measured_det is not None and measured_nondet is not None
    assert measured_det | measured_nondet == set(AUDIT_TARGETS)
    assert measured_det.isdisjoint(measured_nondet)

    # Documented set must match this measurement (not a guessed list).
    for algorithm_id, info in payload["algorithms"].items():
        assert info["all_equal"] == (algorithm_id in measured_det)
        assert len(info["artifact_hashes"]) == 10
        if info["all_equal"]:
            assert len(info["unique_artifact_hashes"]) == 1
            assert info["reason"] is None
        else:
            assert len(info["unique_artifact_hashes"]) > 1
            assert info["reason"]

    # Write a concise companion summary next to the frozen JSON for humans.
    summary_path = Path(DEFAULT_AUDIT_PATH).with_name("determinism_audit_summary.txt")
    lines = [
        f"seed={payload['seed']} runs={payload['runs']}",
        "deterministic: " + (", ".join(payload["deterministic"]) or "(none)"),
        "nondeterministic: " + (", ".join(payload["nondeterministic"]) or "(none)"),
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
