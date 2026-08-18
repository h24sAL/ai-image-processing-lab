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
    ) -> dict[str, Any]:
        return {
            "git_commit": self._git_commit(),
            "git_dirty": self._git_dirty(),
            "dependency_lock_hash": self._dependency_lock_hash(),
            "dependencies": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "scikit_image": skimage.__version__,
                "scipy": self._package_version("scipy"),
            },
            "environment": {
                "os": platform.platform(),
                "cpu_count": os.cpu_count() or 1,
                "thread_count": int(getattr(os, "process_cpu_count", lambda: os.cpu_count() or 1)()),
            },
            "random_seed": seed,
            "dataset_id": dataset["id"],
            "dataset_hash": dataset["dataset_hash"],
            "dataset_version": dataset.get("version", "1"),
            "annotation_version": dataset.get("annotation_version", "1"),
            "goal_id": study["goal_id"],
            "goal_schema_version": 2,
            "metric_schema_version": 2,
            "split_policy": split_policy,
            "selected_pipeline": selected_pipeline,
            "timing_ms": timing_ms,
        }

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
