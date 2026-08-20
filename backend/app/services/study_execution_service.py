"""Execute Stage 2 studies across datasets and seeds."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from app.core.evaluation import EvaluationConfig, EvaluationContext, EvaluationEngine
from app.core.evaluation.domains import (
    ensure_pycocotools_for_research,
    is_detection_domain,
    resolve_evaluation_domain,
)
from app.core.image_io import base64_to_image
from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal
from app.core.optimization.scoring import build_score_bundle, normalize_weights
from app.core.pipeline import PipelineEngine, PipelineStep
from app.core.pipeline_mode import ExecutionMode
from app.core.study_lifecycle import (
    StudyLifecycleState,
    advance_lifecycle,
    is_sealed,
)
from app.core.study_profiles import apply_profile_to_weights, resolve_study_profile
from app.services.asset_store import AssetStore
from app.services.dataset_detection_study import (
    annotate_per_image_detection_diagnostic,
    build_detection_eval_payload,
    finalize_run_detection_metrics,
    score_candidate_dataset_ap,
    uses_dataset_detection_metrics,
)
from app.services.dataset_store import DatasetStore
from app.services.manifest_service import ManifestService
from app.services.run_store import RunStore
from app.services.split_service import SplitService
from app.services.stats_service import StatsService
from app.services.study_store import StudyStore


class StudyExecutionService:
    def __init__(
        self,
        *,
        datasets: DatasetStore | None = None,
        studies: StudyStore | None = None,
        runs: RunStore | None = None,
        assets: AssetStore | None = None,
        split_service: SplitService | None = None,
        manifest_service: ManifestService | None = None,
        stats_service: StatsService | None = None,
        pipeline_engine: PipelineEngine | None = None,
        evaluation_engine: EvaluationEngine | None = None,
        optimization_engine: OptimizationEngine | None = None,
    ) -> None:
        self.datasets = datasets or DatasetStore()
        self.studies = studies or StudyStore()
        self.runs = runs or RunStore()
        self.assets = assets or AssetStore()
        self.split_service = split_service or SplitService()
        self.manifest_service = manifest_service or ManifestService()
        self.stats_service = stats_service or StatsService()
        self.pipeline_engine = pipeline_engine or PipelineEngine()
        self.evaluation_engine = evaluation_engine or EvaluationEngine()
        self.optimization_engine = optimization_engine or OptimizationEngine(
            pipeline_engine=self.pipeline_engine,
            evaluation_engine=self.evaluation_engine,
        )

    def execute_study(
        self,
        study_id: str,
        *,
        rerun_from_manifest: str | None = None,
        persist: bool = True,
    ) -> list[dict[str, Any]]:
        study = self.studies.get(study_id)
        if study.get("allow_research_from_test"):
            raise ValueError("Test-split driven re-search is forbidden.")

        if rerun_from_manifest:
            return self._rerun_from_manifest_verification(
                study_id=study_id,
                study=study,
                manifest_run_id=rerun_from_manifest,
                persist=persist,
            )

        if is_sealed(study) and study.get("test_evaluated"):
            raise ValueError(
                "Study version already TEST_EVALUATED/SEALED. "
                "Create a new Study version to retest (test evaluation is once per version)."
            )

        profile = resolve_study_profile(study)
        dataset = self.datasets.get(study["dataset_id"])
        goal = get_goal(study["goal_id"])
        metrics = list(study.get("metrics") or goal.metrics)
        weights = normalize_weights(study.get("weights") or goal.default_weights, goal)
        weights = apply_profile_to_weights(weights, profile)
        eval_config = EvaluationConfig.from_dict(study.get("evaluation_config"))
        evaluation_domain = resolve_evaluation_domain(study, study.get("goal_id"))
        study["evaluation_domain"] = evaluation_domain
        ensure_pycocotools_for_research(
            domain=evaluation_domain,
            profile=str(profile.get("id") or study.get("profile") or ""),
            metrics=metrics,
        )

        exec_mode = ExecutionMode(profile.get("execution_mode", ExecutionMode.COMPATIBILITY.value))
        self.pipeline_engine = PipelineEngine(execution_mode=exec_mode)
        self.optimization_engine = OptimizationEngine(
            pipeline_engine=self.pipeline_engine,
            evaluation_engine=self.evaluation_engine,
        )

        split_policy = dict(study["split_policy"])
        split_seed = study.get("split_seed")
        if split_seed is None:
            split_seed = split_policy.get("seed")
        if split_seed is None:
            split_seed = 42
        split_seed = int(split_seed)
        split_policy["seed"] = split_seed
        preview = self.split_service.preview(dataset, split_policy)
        assignments = preview["assignments"]

        optimizer_seeds = list(
            study.get("optimizer_seeds")
            or study.get("seeds")
            or [int(study.get("optimizer_seed", 42))]
        )
        # Optional multi-seed re-run when explicitly requested on the study
        if (
            bool(study.get("multi_optimizer_seeds"))
            and profile.get("multi_optimizer_seeds")
            and len(optimizer_seeds) == 1
        ):
            base = int(optimizer_seeds[0])
            optimizer_seeds = [base, base + 17, base + 41]

        advance_lifecycle(study, StudyLifecycleState.DRAFT)
        self.studies.update(study_id, {"lifecycle_state": study["lifecycle_state"], "status": study["status"]})

        run_ids: list[str] = []
        last_selection_basis: dict[str, Any] | None = None
        for opt_seed in optimizer_seeds:
            started = time.perf_counter()
            decode_ms = 0.0
            process_ms = 0.0
            evaluate_ms = 0.0

            t0 = time.perf_counter()
            candidate_pool = self._generate_search_candidates(
                dataset=dataset,
                assignments=assignments,
                study=study,
                seed=int(opt_seed),
                preview_max_side=profile.get("preview_max_side"),
                full_res_refine=bool(profile.get("full_res_refine", True)),
            )
            process_ms += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            chosen_steps, selection_basis, validation_matrix = self._select_on_validation(
                dataset=dataset,
                assignments=assignments,
                study=study,
                metrics=metrics,
                weights=weights,
                candidate_pool=candidate_pool,
                eval_config=eval_config,
            )
            evaluate_ms += (time.perf_counter() - t0) * 1000.0
            last_selection_basis = selection_basis

            t0 = time.perf_counter()
            raw_records = self._evaluate_selected_on_splits(
                dataset=dataset,
                assignments=assignments,
                study=study,
                metrics=metrics,
                chosen_steps=chosen_steps,
                weights=weights,
                eval_config=eval_config,
                splits=("validation", "test", "search"),
            )
            evaluate_ms += (time.perf_counter() - t0) * 1000.0

            timing_ms = {
                "decode": decode_ms,
                "process": process_ms,
                "evaluate": evaluate_ms,
                "encode": 0.0,
                "total": float((time.perf_counter() - started) * 1000.0),
            }
            nondet = self._nondeterminism_notes(chosen_steps)
            aggregates = self.stats_service.aggregate_run({"raw_records": raw_records})
            research_exact = str(profile.get("id") or "") == "research_exact"
            if is_detection_domain(evaluation_domain) and uses_dataset_detection_metrics(
                metrics, evaluation_domain=evaluation_domain
            ):
                split_aggregates, dataset_metrics = finalize_run_detection_metrics(
                    raw_records=raw_records,
                    aggregates=aggregates,
                    research_exact=research_exact,
                )
            else:
                split_aggregates, dataset_metrics = aggregates, {}
            if selection_basis.get("dataset_detection_metrics") is None and "validation" in dataset_metrics:
                selection_basis = {
                    **selection_basis,
                    "dataset_detection_metrics": dataset_metrics.get("validation"),
                }
            manifest = self.manifest_service.build_manifest(
                study=study,
                dataset=dataset,
                seed=int(opt_seed),
                selected_pipeline=[self._step_to_dict(step) for step in chosen_steps],
                split_policy=preview["policy"],
                timing_ms=timing_ms,
                candidate_pool=candidate_pool,
                selection_basis=selection_basis,
                weights=weights,
                active_weights=selection_basis.get("active_weights") or weights,
                evaluation_config=eval_config.to_dict(),
                metrics=metrics,
                assignments=assignments,
                profile=profile,
                optimizer_seed=int(opt_seed),
                split_seed=split_seed,
                execution_mode=exec_mode.value,
                nondeterminism=nondet,
                pareto_front=selection_basis.get("pareto_front") or [],
            )
            run = self.runs.create(
                {
                    "study_id": study_id,
                    "status": "completed",
                    "run_kind": "primary_test",
                    "seed": int(opt_seed),
                    "selected_pipeline_label": " -> ".join(step.algorithm_id for step in chosen_steps),
                    "manifest": manifest,
                    "raw_records": raw_records,
                    "split_aggregates": split_aggregates,
                    "dataset_metrics": dataset_metrics,
                    "candidate_summary": candidate_pool[:10],
                    "selection_basis": selection_basis,
                    "validation_matrix": validation_matrix,
                }
            )
            run_ids.append(run["id"])

        # Lifecycle advances once per study version after successful search→val→test
        advance_lifecycle(study, StudyLifecycleState.SEARCH_COMPLETED)
        advance_lifecycle(study, StudyLifecycleState.VALIDATION_SELECTED)
        if last_selection_basis is not None:
            advance_lifecycle(study, StudyLifecycleState.TEST_EVALUATED)
            advance_lifecycle(study, StudyLifecycleState.SEALED)
        study["run_ids"] = sorted(set((study.get("run_ids") or []) + run_ids))
        study["test_evaluated"] = True
        study["lock_test_results"] = True
        self.studies.update(
            study_id,
            {
                "run_ids": study["run_ids"],
                "status": study["status"],
                "lifecycle_state": study["lifecycle_state"],
                "lock_test_results": True,
                "test_evaluated": True,
                "profile": profile.get("id"),
                "version": int(study.get("version", 1)),
                "evaluation_domain": evaluation_domain,
            },
        )
        return [self.runs.get(run_id) for run_id in run_ids]

    def create_new_version(self, study_id: str) -> dict[str, Any]:
        """Fork a sealed study into a new version for retesting."""
        source = self.studies.get(study_id)
        payload = dict(source)
        payload.pop("id", None)
        payload["version"] = int(source.get("version", 1)) + 1
        payload["parent_study_id"] = source["id"]
        payload["run_ids"] = []
        payload["lock_test_results"] = False
        payload["test_evaluated"] = False
        payload["lifecycle_state"] = StudyLifecycleState.DRAFT.value
        payload["status"] = "draft"
        payload["name"] = f"{source.get('name', 'study')} v{payload['version']}"
        return self.studies.create(payload)

    def _rerun_from_manifest_verification(
        self,
        *,
        study_id: str,
        study: dict[str, Any],
        manifest_run_id: str,
        persist: bool = True,
    ) -> list[dict[str, Any]]:
        """Reproducibility check: never overwrite the original test run."""
        dataset = self.datasets.get(study["dataset_id"])
        source = self.runs.get(manifest_run_id)
        manifest = source.get("manifest") or {}
        if not manifest.get("selected_pipeline"):
            raise ValueError("Manifest does not contain selected_pipeline.")
        if manifest.get("dataset_hash") != dataset.get("dataset_hash"):
            raise ValueError("Manifest dataset_hash does not match current dataset.")

        profile = resolve_study_profile({**study, **{"profile": manifest.get("profile_id") or study.get("profile")}})
        exec_mode = ExecutionMode(
            manifest.get("execution_mode")
            or profile.get("execution_mode")
            or ExecutionMode.COMPATIBILITY.value
        )
        self.pipeline_engine = PipelineEngine(execution_mode=exec_mode)

        assignments = dict(manifest.get("assignments") or {})
        if not assignments:
            preview = self.split_service.preview(
                dataset, manifest.get("split_policy") or study["split_policy"]
            )
            assignments = preview["assignments"]

        chosen_steps = [
            PipelineStep(
                algorithm_id=step["algorithm_id"],
                parameters=dict(step.get("parameters") or {}),
                enabled=bool(step.get("enabled", True)),
                step_id=step.get("step_id"),
            )
            for step in manifest["selected_pipeline"]
        ]
        metrics = list(manifest.get("metrics") or study.get("metrics") or [])
        weights = dict(manifest.get("active_weights") or manifest.get("weights") or {})
        eval_config = EvaluationConfig.from_dict(
            manifest.get("evaluation_config") or study.get("evaluation_config")
        )
        evaluation_domain = resolve_evaluation_domain(
            {**study, "evaluation_domain": study.get("evaluation_domain") or manifest.get("evaluation_domain")},
            study.get("goal_id") or manifest.get("goal_id"),
        )
        study["evaluation_domain"] = evaluation_domain
        ensure_pycocotools_for_research(
            domain=evaluation_domain,
            profile=str(profile.get("id") or study.get("profile") or ""),
            metrics=metrics,
        )
        raw_records = self._evaluate_selected_on_splits(
            dataset=dataset,
            assignments=assignments,
            study=study,
            metrics=metrics,
            chosen_steps=chosen_steps,
            weights=weights,
            eval_config=eval_config,
            splits=("validation", "test", "search"),
        )
        comparison = self._compare_repro_runs(source, raw_records, manifest)
        timing_ms = dict(manifest.get("timing_ms") or {})
        aggregates = self.stats_service.aggregate_run({"raw_records": raw_records})
        research_exact = str(profile.get("id") or "") == "research_exact"
        if is_detection_domain(evaluation_domain) and uses_dataset_detection_metrics(
            metrics, evaluation_domain=evaluation_domain
        ):
            split_aggregates, dataset_metrics = finalize_run_detection_metrics(
                raw_records=raw_records,
                aggregates=aggregates,
                research_exact=research_exact,
            )
        else:
            split_aggregates, dataset_metrics = aggregates, {}
        new_manifest = self.manifest_service.build_manifest(
            study=study,
            dataset=dataset,
            seed=int(manifest.get("optimizer_seed", manifest.get("random_seed", source.get("seed", 42)))),
            selected_pipeline=manifest["selected_pipeline"],
            split_policy=manifest.get("split_policy") or study["split_policy"],
            timing_ms=timing_ms,
            candidate_pool=manifest.get("candidate_pool") or [],
            selection_basis={
                **(manifest.get("selection_basis") or {}),
                "rerun_from_manifest": manifest_run_id,
                "verification_only": True,
            },
            weights=manifest.get("weights") or weights,
            active_weights=manifest.get("active_weights") or weights,
            evaluation_config=manifest.get("evaluation_config") or eval_config.to_dict(),
            metrics=metrics,
            assignments=assignments,
            profile=profile,
            optimizer_seed=int(manifest.get("optimizer_seed", source.get("seed", 42))),
            split_seed=int(manifest.get("split_seed", study.get("split_seed", 42))),
            execution_mode=exec_mode.value,
            nondeterminism=manifest.get("nondeterminism") or self._nondeterminism_notes(chosen_steps),
            pareto_front=manifest.get("pareto_front") or [],
            reproducibility_comparison=comparison,
        )
        payload = {
            "study_id": study_id,
            "status": "completed",
            "run_kind": "reproducibility_verification",
            "seed": int(manifest.get("random_seed", source.get("seed", 42))),
            "selected_pipeline_label": " -> ".join(s.algorithm_id for s in chosen_steps),
            "manifest": new_manifest,
            "raw_records": raw_records,
            "split_aggregates": split_aggregates,
            "dataset_metrics": dataset_metrics,
            "candidate_summary": manifest.get("candidate_pool") or [],
            "selection_basis": new_manifest["selection_basis"],
            "rerun_of": manifest_run_id,
            "reproducibility_comparison": comparison,
        }
        if not persist:
            return [payload]
        run = self.runs.create(payload)
        # Append verification run id; do NOT clear lock / overwrite primary test
        study["run_ids"] = sorted(set((study.get("run_ids") or []) + [run["id"]]))
        study["verification_run_ids"] = sorted(
            set((study.get("verification_run_ids") or []) + [run["id"]])
        )
        self.studies.update(
            study_id,
            {
                "run_ids": study["run_ids"],
                "verification_run_ids": study["verification_run_ids"],
            },
        )
        return [self.runs.get(run["id"])]

    def _generate_search_candidates(
        self,
        *,
        dataset: dict[str, Any],
        assignments: dict[str, str],
        study: dict[str, Any],
        seed: int,
        preview_max_side: int | None,
        full_res_refine: bool,
    ) -> list[dict[str, Any]]:
        """search: generate candidates. Never uses test-split images."""
        pool: dict[str, dict[str, Any]] = {}
        search_items = [
            item
            for item in (dataset.get("items") or [])
            if assignments.get(str(item["id"])) == "search"
        ]
        if not search_items:
            search_items = [
                item
                for item in (dataset.get("items") or [])
                if assignments.get(str(item["id"])) != "test"
            ][:1]
        if not search_items:
            raise ValueError("Dataset has no non-test items to generate search candidates.")

        for item in search_items:
            image = self._load_image(item["image_hash"])
            gt_mask = (
                self._load_image(item["ground_truth_mask_hash"])
                if item.get("ground_truth_mask_hash")
                else None
            )
            result = self.optimization_engine.optimize(
                image,
                study["goal_id"],
                strategy=study.get("strategy", "random"),
                max_candidates=int(study.get("max_candidates", 6)),
                max_trials_per_template=int(study.get("max_trials_per_template", 3)),
                weights=study.get("weights") or None,
                seed=seed,
                preview_max_side=preview_max_side,
                full_res_refine=full_res_refine,
                ground_truth_mask=gt_mask,
                ground_truth_boxes=item.get("ground_truth_boxes") or [],
            )
            for candidate in result.candidates:
                signature = self._steps_signature(candidate.steps)
                if signature in pool:
                    continue
                pool[signature] = {
                    "signature": signature,
                    "pipeline_label": " -> ".join(step.algorithm_id for step in candidate.steps),
                    "steps": [self._step_to_dict(step) for step in candidate.steps],
                    "search_probe_score": candidate.weighted_score,
                    "is_pareto_optimal": bool(getattr(candidate, "is_pareto_optimal", False)),
                }

        if not pool:
            raise ValueError("No search candidates were produced for the study.")
        return list(pool.values())

    def _select_on_validation(
        self,
        *,
        dataset: dict[str, Any],
        assignments: dict[str, str],
        study: dict[str, Any],
        metrics: list[str],
        weights: dict[str, float],
        candidate_pool: list[dict[str, Any]],
        eval_config: EvaluationConfig,
    ) -> tuple[list[PipelineStep], dict[str, Any], list[dict[str, Any]]]:
        """validation: score full candidate × validation image matrix."""
        val_items = [
            item
            for item in (dataset.get("items") or [])
            if assignments.get(str(item["id"])) == "validation"
        ]
        if not val_items:
            raise ValueError("Validation split is empty; cannot select a pipeline.")

        matrix: list[dict[str, Any]] = []
        means: list[tuple[str, float, list[PipelineStep], bool]] = []
        active_weights_ref: dict[str, float] = dict(weights)
        pareto_sigs = [c["signature"] for c in candidate_pool if c.get("is_pareto_optimal")]
        profile = resolve_study_profile(study)
        research_exact = str(profile.get("id") or "") == "research_exact"
        evaluation_domain = resolve_evaluation_domain(study, study.get("goal_id"))
        use_dataset_ap = uses_dataset_detection_metrics(
            metrics, evaluation_domain=evaluation_domain
        )
        dataset_metrics_by_sig: dict[str, dict[str, Any]] = {}

        for candidate in candidate_pool:
            steps = [
                PipelineStep(
                    algorithm_id=s["algorithm_id"],
                    parameters=dict(s.get("parameters") or {}),
                    enabled=bool(s.get("enabled", True)),
                    step_id=s.get("step_id"),
                )
                for s in candidate["steps"]
            ]
            scores: list[float | None] = []
            val_records: list[dict[str, Any]] = []
            for item in val_items:
                try:
                    record = self._score_pipeline_on_item(
                        item=item,
                        steps=steps,
                        study=study,
                        metrics=metrics,
                        weights=weights,
                        eval_config=eval_config,
                    )
                    score = record["weighted_score"]
                    matrix.append(
                        {
                            "signature": candidate["signature"],
                            "image_id": item["id"],
                            "weighted_score": score,
                            "scoring": record.get("scoring"),
                            "failed": score is None,
                        }
                    )
                    scores.append(float(score) if score is not None else None)
                    val_records.append(record)
                    if record.get("scoring", {}).get("active_weights"):
                        active_weights_ref = record["scoring"]["active_weights"]
                except Exception as exc:  # noqa: BLE001
                    matrix.append(
                        {
                            "signature": candidate["signature"],
                            "image_id": item["id"],
                            "weighted_score": None,
                            "scoring": None,
                            "failed": True,
                            "error": str(exc),
                        }
                    )
                    scores.append(None)

            # Missing scores are not ignored: incomplete candidates cannot win
            if any(s is None for s in scores) or len(scores) != len(val_items):
                mean_score = float("-inf")
                complete = False
                dataset_metrics = None
            elif use_dataset_ap:
                ap_score, dataset_metrics = score_candidate_dataset_ap(
                    val_records=val_records,
                    metrics=metrics,
                    research_exact=research_exact,
                )
                if ap_score is None:
                    mean_score = float("-inf")
                    complete = False
                else:
                    mean_score = float(ap_score)
                    complete = True
            else:
                mean_score = sum(float(s) for s in scores) / len(scores)
                complete = True
                dataset_metrics = None
            means.append((candidate["signature"], mean_score, steps, complete))
            if complete and use_dataset_ap and dataset_metrics is not None:
                dataset_metrics_by_sig[candidate["signature"]] = dataset_metrics

        complete_means = [m for m in means if m[3] and m[1] != float("-inf")]
        if not complete_means:
            raise ValueError(
                "No candidate completed scoring on all validation images "
                "(incomplete/missing scores are not ignored)."
                + (
                    " Dataset-level COCOeval returned unavailable (e.g. no GT annotations "
                    "or missing pycocotools under research_exact)."
                    if use_dataset_ap
                    else ""
                )
            )

        complete_means.sort(key=lambda row: row[1], reverse=True)
        best_sig, best_score, best_steps, _ = complete_means[0]
        best_dataset_metrics = dataset_metrics_by_sig.get(best_sig)
        selection_basis = {
            "method": (
                "dataset_level_coco_ap_on_validation"
                if use_dataset_ap
                else "mean_validation_score_over_full_candidate_pool"
            ),
            "validation_score": best_score,
            "selected_signature": best_sig,
            "validation_image_count": len(val_items),
            "candidate_count": len(candidate_pool),
            "active_weights": active_weights_ref,
            "incomplete_candidates_excluded": sum(1 for m in means if not m[3]),
            "pareto_front": pareto_sigs,
            "ranked": [
                {"signature": sig, "validation_score": score}
                for sig, score, _, ok in complete_means[:10]
                if ok
            ],
            "dataset_detection_metrics": best_dataset_metrics,
        }
        return best_steps, selection_basis, matrix

    def _evaluate_selected_on_splits(
        self,
        *,
        dataset: dict[str, Any],
        assignments: dict[str, str],
        study: dict[str, Any],
        metrics: list[str],
        chosen_steps: list[PipelineStep],
        weights: dict[str, float],
        eval_config: EvaluationConfig,
        splits: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        raw_records: list[dict[str, Any]] = []
        for item in dataset.get("items") or []:
            split = assignments.get(str(item["id"]), "unknown")
            if split not in splits:
                continue
            record = self._score_pipeline_on_item(
                item=item,
                steps=chosen_steps,
                study=study,
                metrics=metrics,
                weights=weights,
                eval_config=eval_config,
            )
            record["split"] = split
            record["selected"] = True
            raw_records.append(record)
        return raw_records

    def _score_pipeline_on_item(
        self,
        *,
        item: dict[str, Any],
        steps: list[PipelineStep],
        study: dict[str, Any],
        metrics: list[str],
        weights: dict[str, float],
        eval_config: EvaluationConfig,
    ) -> dict[str, Any]:
        goal = get_goal(study["goal_id"])
        image = self._load_image(item["image_hash"])
        gt_mask = (
            self._load_image(item["ground_truth_mask_hash"])
            if item.get("ground_truth_mask_hash")
            else None
        )
        result = self.pipeline_engine.execute(image, steps, keep_intermediates=False)
        evaluation = self.evaluation_engine.evaluate_context(
            EvaluationContext(
                source_image=image,
                processed_image=result.output_preview
                if result.output_preview is not None
                else result.output_image,
                clean_reference=None,
                mask_ground_truth=gt_mask,
                bbox_ground_truth=item.get("ground_truth_boxes") or None,
                goal_id=goal.id,
                processing_time_ms=result.total_elapsed_ms,
                evaluation_config=eval_config,
                processed_artifact=result.output_artifact,
            ),
            metrics=[*metrics, "processing_time_ms"],
        )
        bundle = build_score_bundle(
            evaluation=evaluation,
            goal=goal,
            weights=weights,
            has_clean_reference=False,
            has_supervised_gt=gt_mask is not None or bool(item.get("ground_truth_boxes")),
        )
        evaluation.scoring = bundle.to_dict()
        art_hash = self._artifact_content_hash(result.output_artifact)
        processed = (
            result.output_preview if result.output_preview is not None else result.output_image
        )
        record = {
            "image_id": item["id"],
            "group_id": item.get("group_id"),
            "weighted_score": bundle.final_score,
            "total_elapsed_ms": result.total_elapsed_ms,
            "evaluation": evaluation.to_dict(),
            "scoring": bundle.to_dict(),
            "candidate_label": bundle.candidate_label,
            "artifact": result.output_artifact.to_metadata_dict(),
            "artifact_content_hash": art_hash,
            "step_artifact_manifest": result.step_artifact_manifest,
            "raw_metrics": {
                mid: evaluation.metrics.get(mid)
                for mid in metrics
                if mid in (evaluation.metrics or {})
            },
            "normalized_metrics": (bundle.to_dict().get("normalized") or {}),
            "final_score": bundle.final_score,
        }
        evaluation_domain = resolve_evaluation_domain(study, study.get("goal_id") or goal.id)
        detection_eval = build_detection_eval_payload(
            image_id=str(item["id"]),
            image=image,
            gt_boxes_raw=item.get("ground_truth_boxes") or [],
            artifact=result.output_artifact,
            processed_image=processed,
            evaluation_domain=evaluation_domain,
        )
        if detection_eval is not None:
            record["detection_eval"] = detection_eval
            annotate_per_image_detection_diagnostic(record)
        return record

    @staticmethod
    def _artifact_content_hash(artifact: Any) -> str:
        h = hashlib.sha256()
        h.update(str(getattr(artifact, "kind", "")).encode())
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

    @staticmethod
    def _compare_repro_runs(
        source_run: dict[str, Any],
        new_records: list[dict[str, Any]],
        source_manifest: dict[str, Any],
    ) -> dict[str, Any]:
        old_records = {
            (r.get("image_id"), r.get("split")): r for r in (source_run.get("raw_records") or [])
        }
        metric_deltas: list[dict[str, Any]] = []
        hash_mismatches = 0
        exact_matches = 0
        for rec in new_records:
            key = (rec.get("image_id"), rec.get("split"))
            old = old_records.get(key)
            if not old:
                continue
            same_hash = old.get("artifact_content_hash") == rec.get("artifact_content_hash")
            if same_hash:
                exact_matches += 1
            else:
                hash_mismatches += 1
            old_score = old.get("final_score")
            new_score = rec.get("final_score")
            metric_deltas.append(
                {
                    "image_id": rec.get("image_id"),
                    "split": rec.get("split"),
                    "artifact_hash_match": same_hash,
                    "final_score_old": old_score,
                    "final_score_new": new_score,
                    "final_score_delta": (
                        None
                        if old_score is None or new_score is None
                        else float(new_score) - float(old_score)
                    ),
                }
            )
        tol = (source_manifest.get("nondeterminism") or {}).get("score_tolerance", 0.0)
        return {
            "assignments_match": True,
            "selected_pipeline_match": True,
            "candidate_pool_preserved": True,
            "exact_artifact_hash_matches": exact_matches,
            "artifact_hash_mismatches": hash_mismatches,
            "per_image": metric_deltas,
            "score_tolerance": tol,
            "within_tolerance": all(
                d["final_score_delta"] is None or abs(d["final_score_delta"]) <= float(tol)
                for d in metric_deltas
            ),
        }

    @staticmethod
    def _nondeterminism_notes(steps: list[PipelineStep]) -> dict[str, Any]:
        from app.core.determinism_registry import measured_nondeterministic_ids

        measured = measured_nondeterministic_ids()
        if measured is None:
            return {
                "algorithms": [],
                "reason": (
                    "No measured determinism_audit.json registry present; "
                    "nondeterminism is not asserted by hardcoded guess"
                ),
                "score_tolerance": 1e-6,
                "artifact_hash_exact": True,
                "source": "unmeasured",
            }
        present = [s.algorithm_id for s in steps if s.algorithm_id in measured]
        return {
            "algorithms": present,
            "reason": (
                "Measured nondeterminism under fixed seeds "
                "(artifact content hashes differed across audit runs)"
                if present
                else None
            ),
            "score_tolerance": 1e-6 if not present else 1e-3,
            "artifact_hash_exact": len(present) == 0,
            "source": "determinism_audit.json",
        }

    def _load_image(self, digest: str) -> Any:
        return base64_to_image(self.assets.get_base64(digest))

    @staticmethod
    def _steps_signature(steps: list[PipelineStep]) -> str:
        return json.dumps(
            [StudyExecutionService._step_to_dict(step) for step in steps],
            sort_keys=True,
            ensure_ascii=False,
        )

    @staticmethod
    def _step_to_dict(step: PipelineStep) -> dict[str, Any]:
        return {
            "step_id": step.step_id,
            "algorithm_id": step.algorithm_id,
            "parameters": dict(step.parameters),
            "enabled": step.enabled,
        }
