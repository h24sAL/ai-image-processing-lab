"""Measured algorithm determinism audit (no guessed nondeterminism labels)."""

from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any

import cv2
import numpy as np

from app.core.algorithms.registry import get_registry
from app.core.pipeline import PipelineEngine, PipelineStep
from app.core.pipeline_mode import ExecutionMode

# Ensure builtins are registered before audit lookups.
import app.core.algorithms  # noqa: F401

AUDIT_TARGETS: tuple[str, ...] = (
    "gaussian",
    "median",
    "nlm_denoise",
    "frangi_vessel",
    "watershed_segmentation",
    "kmeans_segmentation",
    "canny",
    "clahe",
)


def fix_runtime_seeds(seed: int) -> None:
    """Pin common RNG / threading knobs for reproducible measurement runs."""
    seed_i = int(seed)
    random.seed(seed_i)
    np.random.seed(seed_i)
    cv2.setRNGSeed(seed_i)
    cv2.setNumThreads(1)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if key not in os.environ:
            os.environ[key] = "1"


def artifact_content_sha256(artifact: Any) -> str:
    """SHA-256 of typed artifact content (mirrors study hash semantics)."""
    h = hashlib.sha256()
    kind = getattr(artifact, "kind", None)
    kind_s = kind.value if hasattr(kind, "value") else str(kind)
    h.update(kind_s.encode())
    data = getattr(artifact, "data", None)
    if data is not None:
        arr = np.ascontiguousarray(data)
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    dets = getattr(artifact, "detections", None) or []
    for det in dets:
        h.update(json.dumps(det.to_dict(), sort_keys=True).encode())
    return h.hexdigest()


def metric_fingerprint(artifact: Any) -> str:
    """Compact numeric fingerprint of artifact arrays / detections (not a quality metric)."""
    payload: dict[str, Any] = {
        "kind": getattr(getattr(artifact, "kind", None), "value", str(getattr(artifact, "kind", ""))),
        "shape": list(getattr(artifact, "shape", ()) or ()),
    }
    data = getattr(artifact, "data", None)
    if data is not None:
        arr = np.asarray(data)
        if arr.size == 0:
            payload["empty"] = True
        elif np.issubdtype(arr.dtype, np.number):
            flat = arr.astype(np.float64, copy=False).ravel()
            finite = flat[np.isfinite(flat)]
            payload["mean"] = float(finite.mean()) if finite.size else None
            payload["std"] = float(finite.std()) if finite.size else None
            payload["min"] = float(finite.min()) if finite.size else None
            payload["max"] = float(finite.max()) if finite.size else None
            payload["sum"] = float(finite.sum()) if finite.size else None
        else:
            payload["nbytes"] = int(arr.nbytes)
    dets = getattr(artifact, "detections", None) or []
    if dets:
        payload["n_detections"] = len(dets)
        payload["scores_sum"] = float(sum(float(d.score) for d in dets))
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _default_params(algorithm_id: str) -> dict[str, Any]:
    algo = get_registry().get(algorithm_id)
    params = dict(algo.get_defaults())
    # Keep Frangi cheap for audit loops
    if algorithm_id == "frangi_vessel":
        params.update({"scale_min": 1.0, "scale_max": 2.0, "scale_step": 1.0})
    if algorithm_id == "nlm_denoise":
        params.update({"h": 6.0, "template_window_size": 5, "search_window_size": 15})
    return params


def _audit_image(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:28, 8:28] = (40, 180, 40)
    image[36:56, 30:55] = (200, 80, 40)
    noise = rng.integers(0, 25, size=image.shape, dtype=np.uint8)
    return cv2.add(image, noise)


def audit_algorithm(
    algorithm_id: str,
    params: dict[str, Any] | None = None,
    image: np.ndarray | None = None,
    *,
    runs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run an algorithm repeatedly and compare output artifact hashes.

    Determinism is reported only from measurement (identical sha256 across runs).
    """
    if algorithm_id not in get_registry().ids():
        raise KeyError(f"Unknown algorithm_id={algorithm_id!r}")
    use_params = dict(params) if params is not None else _default_params(algorithm_id)
    use_image = image if image is not None else _audit_image(seed)
    engine = PipelineEngine(execution_mode=ExecutionMode.RESEARCH_STRICT)
    steps = [PipelineStep(algorithm_id, use_params)]

    artifact_hashes: list[str] = []
    fingerprints: list[str] = []
    for _ in range(int(runs)):
        fix_runtime_seeds(seed)
        result = engine.execute(use_image, steps, keep_intermediates=False)
        artifact_hashes.append(artifact_content_sha256(result.output_artifact))
        fingerprints.append(metric_fingerprint(result.output_artifact))

    unique_hashes = sorted(set(artifact_hashes))
    all_equal = len(unique_hashes) == 1
    reason = None if all_equal else "artifact content hashes differed across runs under fixed seeds"
    return {
        "algorithm_id": algorithm_id,
        "params": use_params,
        "runs": int(runs),
        "seed": int(seed),
        "artifact_hashes": artifact_hashes,
        "unique_artifact_hashes": unique_hashes,
        "metric_fingerprints": fingerprints,
        "unique_metric_fingerprints": sorted(set(fingerprints)),
        "all_equal": all_equal,
        "reason": reason,
    }


def audit_all_targets(
    *,
    runs: int = 10,
    seed: int = 42,
    image: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit every AUDIT_TARGETS entry and return a registry-ready payload."""
    fix_runtime_seeds(seed)
    use_image = image if image is not None else _audit_image(seed)
    algorithms: dict[str, Any] = {}
    for algorithm_id in AUDIT_TARGETS:
        algorithms[algorithm_id] = audit_algorithm(
            algorithm_id,
            image=use_image,
            runs=runs,
            seed=seed,
        )
    deterministic = sorted(aid for aid, r in algorithms.items() if r["all_equal"])
    nondeterministic = sorted(aid for aid, r in algorithms.items() if not r["all_equal"])
    return {
        "schema_version": 1,
        "seed": int(seed),
        "runs": int(runs),
        "targets": list(AUDIT_TARGETS),
        "algorithms": algorithms,
        "deterministic": deterministic,
        "nondeterministic": nondeterministic,
        "notes": "Labels come only from measured artifact-hash equality under fix_runtime_seeds.",
    }
