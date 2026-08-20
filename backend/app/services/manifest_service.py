"""Capture reproducibility metadata for Stage 2 runs."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import skimage

from app.core.evaluation.registry import get_metric_registry


class ManifestService:
    def build_manifest(
        self,
        *,
        study: dict[str, Any],
        dataset: dict[str, Any],
        seed: int,
        selected_pipeline: list[dict[str, Any]],
        split_policy: dict[str, Any],
        timing_ms: dict[str, float],
        candidate_pool: list[dict[str, Any]] | None = None,
        selection_basis: dict[str, Any] | None = None,
        weights: dict[str, float] | None = None,
        active_weights: dict[str, float] | None = None,
        evaluation_config: dict[str, Any] | None = None,
        metrics: list[str] | None = None,
        assignments: dict[str, str] | None = None,
        profile: dict[str, Any] | None = None,
        optimizer_seed: int | None = None,
        split_seed: int | None = None,
        execution_mode: str | None = None,
        nondeterminism: dict[str, Any] | None = None,
        pareto_front: list[Any] | None = None,
        reproducibility_comparison: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metric_ids = list(metrics or study.get("metrics") or [])
        registry = get_metric_registry()
        metric_versions: dict[str, int] = {}
        for mid in metric_ids:
            try:
                metric_versions[registry.canonical_id(mid)] = registry.get(mid).implementation_version
            except KeyError:
                metric_versions[mid] = 0

        roi_hash = None
        if evaluation_config and evaluation_config.get("roi_fov_hash"):
            roi_hash = evaluation_config.get("roi_fov_hash")

        profile = profile or {}
        opt_seed = int(optimizer_seed if optimizer_seed is not None else seed)
        spl_seed = int(
            split_seed
            if split_seed is not None
            else (split_policy or {}).get("seed", seed)
        )

        return {
            "schema_version": 4,
            "git_commit": self._git_commit(),
            "git_dirty": self._git_dirty(),
            "dependency_lock_hash": self._dependency_lock_hash(),
            "dependencies": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "scikit_image": skimage.__version__,
                "scipy": self._package_version("scipy"),
                "pycocotools": self._package_version("pycocotools"),
            },
            "environment": {
                "os": platform.platform(),
                "cpu_count": os.cpu_count() or 1,
                "cpu_architecture": platform.machine(),
                "thread_count": int(getattr(os, "process_cpu_count", lambda: os.cpu_count() or 1)()),
                "opencv_threads": int(cv2.getNumThreads()) if hasattr(cv2, "getNumThreads") else None,
                "blas_threads": self._env_int("OMP_NUM_THREADS")
                or self._env_int("OPENBLAS_NUM_THREADS")
                or self._env_int("MKL_NUM_THREADS"),
            },
            "opencv_threads": int(cv2.getNumThreads()) if hasattr(cv2, "getNumThreads") else None,
            "blas_threads": self._env_int("OMP_NUM_THREADS")
            or self._env_int("OPENBLAS_NUM_THREADS")
            or self._env_int("MKL_NUM_THREADS"),
            "determinism_audit_scope": "same_machine_same_environment_only",
            "determinism_audit_note": (
                "Bit-identical outputs are not guaranteed across OS/CPU/OpenCV builds."
            ),
            "config_sha256": (
                __import__("hashlib")
                .sha256(
                    __import__("json")
                    .dumps(
                        {
                            "goal_id": study.get("goal_id"),
                            "metrics": metric_ids,
                            "weights": weights or study.get("weights") or {},
                            "split_policy": split_policy,
                            "profile": profile.get("id"),
                            "evaluation_config": evaluation_config or {},
                            "evaluation_domain": study.get("evaluation_domain"),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    .encode()
                )
                .hexdigest()
            ),
            "dataset_id": dataset["id"],
            "dataset_hash": dataset["dataset_hash"],
            "dataset_version": dataset.get("version", "1"),
            "annotation_version": dataset.get("annotation_version", "1"),
            "goal_id": study["goal_id"],
            "goal_schema_version": 2,
            "metric_schema_version": 3,
            "evaluation_domain": study.get("evaluation_domain"),
            "metrics": metric_ids,
            "metric_versions": metric_versions,
            "weights": dict(weights or study.get("weights") or {}),
            "active_weights": dict(active_weights or weights or {}),
            "evaluation_config": evaluation_config or {},
            "search_budget": {
                "max_candidates": int(study.get("max_candidates", 6)),
                "max_trials_per_template": int(study.get("max_trials_per_template", 3)),
                "strategy": study.get("strategy", "random"),
            },
            "preview_max_side": profile.get(
                "preview_max_side", study.get("preview_max_side", 512)
            ),
            "full_res_policy": {
                "full_res_refine": bool(
                    profile.get("full_res_refine", study.get("full_res_refine", True))
                ),
                "rule": (
                    "full_resolution_search_validation_test"
                    if profile.get("id") == "research_exact"
                    else "preview_search_then_optional_full_res_refine"
                ),
            },
            "profile_id": profile.get("id") or study.get("profile") or "research_exact",
            "execution_mode": execution_mode
            or profile.get("execution_mode")
            or "compatibility",
            "optimizer": {
                "strategy": study.get("strategy", "random"),
                "seed": opt_seed,
            },
            "optimizer_seed": opt_seed,
            "split_seed": spl_seed,
            "random_seed": opt_seed,
            "roi_fov_hash": roi_hash,
            "split_policy": split_policy,
            "assignments": assignments or {},
            "selected_pipeline": selected_pipeline,
            "candidate_pool": candidate_pool or [],
            "selection_basis": selection_basis or {},
            "pareto_front": pareto_front or [],
            "nondeterminism": nondeterminism or {},
            "reproducibility_comparison": reproducibility_comparison,
            "raw_metrics_primary": bool(profile.get("raw_metrics_primary", True)),
            "weighted_score_auxiliary": bool(profile.get("weighted_score_auxiliary", True)),
            "processing_speed_in_score": bool(profile.get("processing_speed_in_score", False)),
            "timing_ms": {
                "decode": float(timing_ms.get("decode", 0.0)),
                "process": float(timing_ms.get("process", 0.0)),
                "evaluate": float(timing_ms.get("evaluate", 0.0)),
                "encode": float(timing_ms.get("encode", 0.0)),
            },
        }

    @staticmethod
    def _env_int(name: str) -> int | None:
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    @staticmethod
    def _package_version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _git_commit() -> str | None:
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[3],
            )
            return out.stdout.strip() or None
        except Exception:
            return None

    @staticmethod
    def _git_dirty() -> bool:
        try:
            out = subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[3],
            )
            return bool(out.stdout.strip())
        except Exception:
            return False

    @staticmethod
    def _dependency_lock_hash() -> str | None:
        req = Path(__file__).resolve().parents[2] / "requirements.txt"
        if not req.exists():
            return None
        raw = req.read_bytes()
        return hashlib.sha256(raw).hexdigest()
