"""evaluation_domain gating: COCOeval / detection_eval only for detection studies."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.core.artifacts.kinds import ArtifactKind
from app.core.evaluation.coco_dataset import SplitDetectionAccumulator
from app.core.evaluation.domains import (
    GOAL_DEFAULT_DOMAIN,
    ensure_pycocotools_for_research,
    is_detection_domain,
    requires_pycocotools,
    resolve_evaluation_domain,
)
from app.core.evaluation.errors import ResearchDependencyError
from app.core.image_io import image_to_base64_png
from app.core.optimization.engine import CandidateRecord, OptimizationEngine, OptimizationResult
from app.core.optimization.goals import get_goal, list_goals
from app.core.pipeline import PipelineStep
from app.services.asset_store import AssetStore
from app.services.dataset_detection_study import (
    build_detection_eval_payload,
    finalize_run_detection_metrics,
    pred_boxes_from_artifact,
)
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_execution_service import StudyExecutionService
from app.services.study_job_service import StudyJobService
from app.services.study_job_store import StudyJobStore
from app.services.study_store import StudyStore


def _png(v: int = 80) -> str:
    return image_to_base64_png(np.full((24, 24, 3), v, dtype=np.uint8))


def _fake_noise_result() -> OptimizationResult:
    steps = [
        PipelineStep(
            algorithm_id="gaussian",
            parameters={"kernel_size": 3, "sigma_x": 0.0, "sigma_y": 0.0},
        )
    ]
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    rec = CandidateRecord(
        name="c0",
        template=["gaussian"],
        steps=steps,
        output_image=img,
        total_elapsed_ms=1.0,
        metrics={"noise_estimate": 0.5, "edge_preservation": 0.8},
        objective_scores={"noise_reduction": 0.5},
        weighted_score=0.5,
    )
    return OptimizationResult(
        goal_id="noise_reduction",
        strategy="random",
        weights={"noise_reduction": 1.0},
        candidates=[rec],
        pareto_front=["c0"],
        best_by_weighted_score="c0",
        trials_evaluated=1,
        trials_failed=0,
        preview_max_side=64,
    )


def _stores(tmp_path: Path):
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")
    return assets, datasets, studies, runs


def test_goal_default_domain_covers_all_registered_goals() -> None:
    for goal in list_goals():
        assert goal.id in GOAL_DEFAULT_DOMAIN
        assert goal.evaluation_domain == GOAL_DEFAULT_DOMAIN[goal.id]
        assert "evaluation_domain" in goal.to_dict()


def test_noise_study_defaults_to_denoising_domain(tmp_path: Path) -> None:
    _, _, studies, _ = _stores(tmp_path)
    study = studies.create(
        {
            "name": "n",
            "dataset_id": "ds",
            "goal_id": "noise_reduction",
        }
    )
    assert study["evaluation_domain"] == "denoising"
    assert resolve_evaluation_domain(study) == "denoising"
    assert not is_detection_domain(study["evaluation_domain"])


def test_pred_boxes_never_mask_convert_without_opt_in() -> None:
    class _Art:
        kind = ArtifactKind.MASK_BINARY
        detections = None

    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:10, 4:10] = 255
    boxes, source = pred_boxes_from_artifact(_Art(), mask, allow_mask_to_detection=False)
    assert boxes == []
    assert source is None

    boxes2, source2 = pred_boxes_from_artifact(_Art(), mask, allow_mask_to_detection=True)
    assert len(boxes2) >= 1
    assert source2 == "mask_to_detection_explicit"


def test_build_detection_eval_payload_gated_by_domain() -> None:
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    assert (
        build_detection_eval_payload(
            image_id="i0",
            image=img,
            gt_boxes_raw=[],
            artifact=None,
            processed_image=img,
            evaluation_domain="denoising",
        )
        is None
    )
    assert (
        build_detection_eval_payload(
            image_id="i0",
            image=img,
            gt_boxes_raw=[],
            artifact=None,
            processed_image=img,
            evaluation_domain="segmentation",
        )
        is None
    )
    payload = build_detection_eval_payload(
        image_id="i0",
        image=img,
        gt_boxes_raw=[],
        artifact=None,
        processed_image=img,
        evaluation_domain="detection",
    )
    assert payload is not None
    assert payload["empty_gt"] is True
    assert payload["prediction_count"] == 0
    assert payload["false_positive_count"] == 0
    assert payload["image_width"] == 8
    assert payload["megapixels"] == pytest.approx(64 / 1_000_000.0)


def test_finalize_skips_cocoeval_without_detection_eval() -> None:
    called = {"n": 0}

    def boom(self):
        called["n"] += 1
        raise AssertionError("COCOeval must not run")

    with patch.object(SplitDetectionAccumulator, "evaluate", boom):
        aggregates = [{"split": "test", "n": 1}]
        out_aggs, dm = finalize_run_detection_metrics(
            raw_records=[{"image_id": "a", "split": "test"}],
            aggregates=aggregates,
            research_exact=True,
        )
    assert called["n"] == 0
    assert dm == {}
    assert out_aggs is aggregates


def test_noise_reduction_study_does_not_call_cocoeval(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {"id": f"i{i}", "image_base64": _png(30 + i * 10), "group_id": f"g{i}"}
                for i in range(5)
            ],
        }
    )
    study = studies.create(
        {
            "name": "noise",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [1],
            "preview_max_side": 64,
            "full_res_refine": False,
            "profile": "research_exact",
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "metrics": ["noise_estimate", "edge_preservation"],
            "weights": {"noise_reduction": 1.0},
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
        }
    )
    assert study["evaluation_domain"] == "denoising"
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_noise_result())

    def boom(self):
        raise AssertionError("SplitDetectionAccumulator.evaluate must not be called")

    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    with patch.object(SplitDetectionAccumulator, "evaluate", boom):
        runs_out = service.execute_study(study["id"])
    assert len(runs_out) == 1
    run = runs_out[0]
    for rec in run.get("raw_records") or []:
        assert "detection_eval" not in rec or rec.get("detection_eval") is None
    assert run.get("dataset_metrics") in ({}, None)
    assert run["manifest"].get("evaluation_domain") == "denoising"


def test_detection_research_exact_missing_pycocotools_fails_at_start(tmp_path: Path) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {"id": f"i{i}", "image_base64": _png(40 + i), "group_id": f"g{i}"}
                for i in range(5)
            ],
        }
    )
    study = studies.create(
        {
            "name": "det",
            "dataset_id": dataset["id"],
            "goal_id": "object_detection_preprocess",
            "evaluation_domain": "detection",
            "profile": "research_exact",
            "metrics": ["coco_ap50", "noise_estimate"],
            "seeds": [1],
            "preview_max_side": 64,
            "full_res_refine": False,
            "max_candidates": 1,
            "max_trials_per_template": 1,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
        }
    )
    assert requires_pycocotools("detection", "research_exact", ["coco_ap50"])

    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    with patch.dict(
        "sys.modules",
        {"pycocotools": None, "pycocotools.coco": None, "pycocotools.cocoeval": None},
    ):
        real_import = __import__

        def blocked(name, *args, **kwargs):
            if name.startswith("pycocotools"):
                raise ImportError("blocked")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=blocked):
            with pytest.raises(ResearchDependencyError):
                ensure_pycocotools_for_research(
                    domain="detection",
                    profile="research_exact",
                    metrics=["coco_ap50"],
                )
            with pytest.raises(ResearchDependencyError):
                service.execute_study(study["id"])

    jobs = StudyJobStore(tmp_path / "jobs", db_path=tmp_path / "jobs" / "study_jobs.sqlite3")
    job_service = StudyJobService(
        jobs=jobs, datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    with patch.dict(
        "sys.modules",
        {"pycocotools": None, "pycocotools.coco": None, "pycocotools.cocoeval": None},
    ):
        real_import = __import__

        def blocked2(name, *args, **kwargs):
            if name.startswith("pycocotools"):
                raise ImportError("blocked")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=blocked2):
            with pytest.raises(ResearchDependencyError):
                job_service.create_and_start(study["id"])


def test_segmentation_uses_mask_path_only_no_detection_eval(tmp_path: Path) -> None:
    img = np.zeros((12, 12, 3), dtype=np.uint8)
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[2:8, 2:8] = 255

    class _MaskArt:
        kind = ArtifactKind.MASK_BINARY
        detections = None
        data = mask

    payload = build_detection_eval_payload(
        image_id="seg",
        image=img,
        gt_boxes_raw=[],
        artifact=_MaskArt(),
        processed_image=mask,
        evaluation_domain="segmentation",
        allow_mask_to_detection=False,
    )
    assert payload is None
    boxes, source = pred_boxes_from_artifact(_MaskArt(), mask)
    assert boxes == []
    assert source is None


def test_durable_noise_job_completes_without_pycocotools_path(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    jobs = StudyJobStore(tmp_path / "jobs", db_path=tmp_path / "jobs" / "study_jobs.sqlite3")
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {"id": f"i{i}", "image_base64": _png(30 + i * 10), "group_id": f"g{i}"}
                for i in range(5)
            ],
        }
    )
    study = studies.create(
        {
            "name": "job-noise",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [1],
            "preview_max_side": 64,
            "full_res_refine": False,
            "profile": "research_exact",
            "max_candidates": 2,
            "max_trials_per_template": 1,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 1,
            },
        }
    )
    monkeypatch.setattr(OptimizationEngine, "optimize", lambda self, *a, **k: _fake_noise_result())
    service = StudyJobService(
        jobs=jobs, datasets=datasets, studies=studies, runs=runs, assets=assets
    )

    def boom(self):
        raise AssertionError("COCOeval must not run for noise jobs")

    job = service.create_and_start(study["id"])
    assert job["config"].get("evaluation_domain") == "denoising"
    with patch.object(SplitDetectionAccumulator, "evaluate", boom):
        claimed = jobs.claim_job("w1", lease_seconds=120)
        assert claimed is not None
        service.run_claimed_job(
            claimed["id"],
            "w1",
            lease_token=claimed["lease_token"],
            lease_seconds=120,
        )
    done = jobs.get(job["id"])
    assert done["state"] == "COMPLETED", done.get("error")
    run = runs.get(done["run_ids"][0])
    for rec in run.get("raw_records") or []:
        assert rec.get("detection_eval") is None
    assert run.get("dataset_metrics") in ({}, None)
