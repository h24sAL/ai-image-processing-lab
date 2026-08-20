"""Deterministic Study selection + SEAL lifecycle tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.core.image_io import image_to_base64_png
from app.core.pipeline import PipelineStep
from app.core.study_lifecycle import StudyLifecycleState
from app.main import app
from app.api.routes import studies as studies_routes
from app.services.asset_store import AssetStore
from app.services.dataset_store import DatasetStore
from app.services.run_store import RunStore
from app.services.study_execution_service import StudyExecutionService
from app.services.study_store import StudyStore


def _stores(tmp_path: Path):
    assets = AssetStore(tmp_path / "assets")
    datasets = DatasetStore(tmp_path / "datasets", assets=assets)
    studies = StudyStore(tmp_path / "studies")
    runs = RunStore(tmp_path / "runs")
    return assets, datasets, studies, runs


def _png(color: int = 80) -> str:
    return image_to_base64_png(np.full((24, 24, 3), color, dtype=np.uint8))


def test_validation_selects_b_not_search_winner(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    items = []
    for i, split_hint in enumerate(["s0", "s1", "v0", "v1", "t0"]):
        items.append(
            {
                "id": f"img-{split_hint}",
                "image_base64": _png(40 + 20 * i),
                "group_id": f"g{i}",
            }
        )
    dataset = datasets.create({"name": "ds", "items": items, "annotation_version": "1"})
    study = studies.create(
        {
            "name": "sel",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "strategy": "random",
            "metrics": ["noise_estimate"],
            "weights": {"noise_reduction": 1.0, "processing_speed": 0.0},
            "seeds": [7],
            "profile": "research_exact",
            "preview_max_side": 64,
            "full_res_refine": False,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 7,
            },
            "max_candidates": 2,
            "max_trials_per_template": 1,
        }
    )
    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )

    cand_a = {
        "signature": "A",
        "pipeline_label": "gaussian",
        "steps": [{"algorithm_id": "gaussian", "parameters": {"kernel_size": 3, "sigma_x": 0.0, "sigma_y": 0.0}, "enabled": True}],
        "search_probe_score": 0.99,
    }
    cand_b = {
        "signature": "B",
        "pipeline_label": "median",
        "steps": [{"algorithm_id": "median", "parameters": {"kernel_size": 3}, "enabled": True}],
        "search_probe_score": 0.10,
    }

    def fake_search(**kwargs):
        return [cand_a, cand_b]

    def fake_score(*, item, steps, **kwargs):
        sig = steps[0].algorithm_id
        # search probe: A wins (not used for selection)
        # validation: B wins on every validation image
        split_map = {}
        # Use image id encoding from split preview — look up via assignments later
        image_id = item["id"]
        if sig == "gaussian":
            score = 0.2
        else:
            score = 0.9
        # Make test-split scores inverted so test cannot change selection
        # (selection uses validation only; we still assert pipeline stays B)
        return {
            "image_id": image_id,
            "weighted_score": score,
            "scoring": {"active_weights": {"noise_reduction": 1.0}},
            "evaluation": {"metrics": {}},
            "final_score": score,
            "artifact": {},
            "artifact_content_hash": "x",
            "step_artifact_manifest": [],
            "raw_metrics": {},
            "normalized_metrics": {},
            "total_elapsed_ms": 1.0,
            "candidate_label": "Heuristic Candidate",
        }

    monkeypatch.setattr(service, "_generate_search_candidates", fake_search)
    monkeypatch.setattr(service, "_score_pipeline_on_item", fake_score)

    runs_out = service.execute_study(study["id"])
    assert len(runs_out) == 1
    run = runs_out[0]
    assert run["selection_basis"]["selected_signature"] == "B"
    assert run["manifest"]["selected_pipeline"][0]["algorithm_id"] == "median"
    # search winner A has higher search_probe_score
    assert cand_a["search_probe_score"] > cand_b["search_probe_score"]

    matrix = run["validation_matrix"]
    val_ids = {
        iid
        for iid, split in run["manifest"]["assignments"].items()
        if split == "validation"
    }
    sigs = {row["signature"] for row in matrix}
    assert sigs == {"A", "B"}
    assert len(matrix) == len(sigs) * len(val_ids)
    for sig in sigs:
        scored = [row for row in matrix if row["signature"] == sig]
        assert len(scored) == len(val_ids)

    sealed = studies.get(study["id"])
    assert sealed["lifecycle_state"] == StudyLifecycleState.SEALED.value
    assert sealed["lock_test_results"] is True
    assert sealed["test_evaluated"] is True


def test_incomplete_validation_scores_do_not_win(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [
                {"id": "a", "image_base64": _png(10), "group_id": "g1"},
                {"id": "b", "image_base64": _png(20), "group_id": "g2"},
                {"id": "c", "image_base64": _png(30), "group_id": "g3"},
                {"id": "d", "image_base64": _png(40), "group_id": "g4"},
                {"id": "e", "image_base64": _png(50), "group_id": "g5"},
            ],
        }
    )
    study = studies.create(
        {
            "name": "inc",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [3],
            "preview_max_side": 64,
            "full_res_refine": False,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 3,
            },
            "max_candidates": 2,
            "max_trials_per_template": 1,
        }
    )
    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    cand_fail = {
        "signature": "FAIL",
        "steps": [{"algorithm_id": "gaussian", "parameters": {"kernel_size": 3, "sigma_x": 0, "sigma_y": 0}, "enabled": True}],
        "search_probe_score": 1.0,
    }
    cand_ok = {
        "signature": "OK",
        "steps": [{"algorithm_id": "median", "parameters": {"kernel_size": 3}, "enabled": True}],
        "search_probe_score": 0.1,
    }
    monkeypatch.setattr(service, "_generate_search_candidates", lambda **k: [cand_fail, cand_ok])

    call_count = {"n": 0}

    def score(*, item, steps, **kwargs):
        call_count["n"] += 1
        # FAIL candidate returns None on first validation image only
        if steps[0].algorithm_id == "gaussian":
            # Always incomplete: None for every image
            return {
                "image_id": item["id"],
                "weighted_score": None,
                "scoring": {},
                "evaluation": {},
                "final_score": None,
                "artifact": {},
                "artifact_content_hash": "x",
                "step_artifact_manifest": [],
                "raw_metrics": {},
                "normalized_metrics": {},
                "total_elapsed_ms": 1.0,
                "candidate_label": "x",
            }
        return {
            "image_id": item["id"],
            "weighted_score": 0.5,
            "scoring": {"active_weights": {}},
            "evaluation": {},
            "final_score": 0.5,
            "artifact": {},
            "artifact_content_hash": "y",
            "step_artifact_manifest": [],
            "raw_metrics": {},
            "normalized_metrics": {},
            "total_elapsed_ms": 1.0,
            "candidate_label": "x",
        }

    monkeypatch.setattr(service, "_score_pipeline_on_item", score)
    run = service.execute_study(study["id"])[0]
    assert run["selection_basis"]["selected_signature"] == "OK"
    assert run["selection_basis"]["incomplete_candidates_excluded"] >= 1


def test_test_score_does_not_change_selection(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [{"id": f"i{i}", "image_base64": _png(i * 10), "group_id": f"g{i}"} for i in range(5)],
        }
    )
    study = studies.create(
        {
            "name": "testscore",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [11],
            "preview_max_side": 64,
            "full_res_refine": False,
            "split_policy": {
                "search_ratio": 0.4,
                "validation_ratio": 0.4,
                "test_ratio": 0.2,
                "seed": 11,
            },
            "max_candidates": 2,
            "max_trials_per_template": 1,
        }
    )
    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )
    a = {
        "signature": "A",
        "steps": [{"algorithm_id": "gaussian", "parameters": {"kernel_size": 3, "sigma_x": 0, "sigma_y": 0}, "enabled": True}],
        "search_probe_score": 0.9,
    }
    b = {
        "signature": "B",
        "steps": [{"algorithm_id": "median", "parameters": {"kernel_size": 3}, "enabled": True}],
        "search_probe_score": 0.1,
    }
    monkeypatch.setattr(service, "_generate_search_candidates", lambda **k: [a, b])

    def score(*, item, steps, study, **kwargs):
        # validation: B better; if we wrongly used test, A would win on test
        assignments = service.split_service.preview(
            datasets.get(study["dataset_id"]), study["split_policy"]
        )["assignments"]
        split = assignments.get(str(item["id"]))
        algo = steps[0].algorithm_id
        if split == "test":
            val = 0.99 if algo == "gaussian" else 0.01
        else:
            val = 0.2 if algo == "gaussian" else 0.8
        return {
            "image_id": item["id"],
            "weighted_score": val,
            "scoring": {"active_weights": {}},
            "evaluation": {},
            "final_score": val,
            "artifact": {},
            "artifact_content_hash": "z",
            "step_artifact_manifest": [],
            "raw_metrics": {},
            "normalized_metrics": {},
            "total_elapsed_ms": 1.0,
            "candidate_label": "x",
        }

    monkeypatch.setattr(service, "_score_pipeline_on_item", score)
    run = service.execute_study(study["id"])[0]
    assert run["selection_basis"]["selected_signature"] == "B"


def test_group_does_not_cross_splits(tmp_path: Path) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    items = []
    for g in range(4):
        for j in range(2):
            items.append(
                {
                    "id": f"g{g}-{j}",
                    "image_base64": _png(30 + g * 10 + j),
                    "group_id": f"group-{g}",
                }
            )
    dataset = datasets.create({"name": "grouped", "items": items})
    from app.services.split_service import SplitService

    preview = SplitService().preview(
        dataset,
        {
            "search_ratio": 0.5,
            "validation_ratio": 0.25,
            "test_ratio": 0.25,
            "seed": 99,
            "group_by": "group_id",
        },
    )
    assert preview["group_leakage"] is False
    by_group: dict[str, set[str]] = {}
    for item in items:
        split = preview["assignments"][item["id"]]
        by_group.setdefault(item["group_id"], set()).add(split)
    for splits in by_group.values():
        assert len(splits) == 1


def test_sealed_patch_returns_409(tmp_path: Path, monkeypatch) -> None:
    _, _, studies, _ = _stores(tmp_path)
    study = studies.create(
        {
            "name": "locked",
            "dataset_id": "x",
            "goal_id": "noise_reduction",
            "lock_test_results": True,
            "test_evaluated": True,
            "lifecycle_state": "SEALED",
            "status": "sealed",
        }
    )
    monkeypatch.setattr(studies_routes, "StudyStore", lambda: studies)
    client = TestClient(app)
    response = client.patch(
        f"/api/studies/{study['id']}",
        json={"weights": {"noise_reduction": 1.0}},
    )
    assert response.status_code in (400, 409)


def test_second_primary_run_blocked_after_seal(tmp_path: Path, monkeypatch) -> None:
    assets, datasets, studies, runs = _stores(tmp_path)
    dataset = datasets.create(
        {
            "name": "ds",
            "items": [{"id": f"i{i}", "image_base64": _png(50), "group_id": f"g{i}"} for i in range(5)],
        }
    )
    study = studies.create(
        {
            "name": "once",
            "dataset_id": dataset["id"],
            "goal_id": "noise_reduction",
            "seeds": [1],
            "preview_max_side": 64,
            "full_res_refine": False,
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
    service = StudyExecutionService(
        datasets=datasets, studies=studies, runs=runs, assets=assets
    )

    def fake_search(**kwargs):
        return [
            {
                "signature": "A",
                "steps": [
                    {
                        "algorithm_id": "gaussian",
                        "parameters": {"kernel_size": 3, "sigma_x": 0, "sigma_y": 0},
                        "enabled": True,
                    }
                ],
                "search_probe_score": 0.5,
            }
        ]

    def fake_score(**kwargs):
        return {
            "image_id": kwargs["item"]["id"],
            "weighted_score": 0.5,
            "scoring": {"active_weights": {}},
            "evaluation": {},
            "final_score": 0.5,
            "artifact": {},
            "artifact_content_hash": "h",
            "step_artifact_manifest": [],
            "raw_metrics": {},
            "normalized_metrics": {},
            "total_elapsed_ms": 1.0,
            "candidate_label": "x",
        }

    monkeypatch.setattr(service, "_generate_search_candidates", fake_search)
    monkeypatch.setattr(service, "_score_pipeline_on_item", fake_score)
    service.execute_study(study["id"])
    try:
        service.execute_study(study["id"])
        raised = False
    except ValueError as exc:
        raised = True
        assert "SEALED" in str(exc) or "TEST_EVALUATED" in str(exc)
    assert raised
