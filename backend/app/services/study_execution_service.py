"""Execute Stage 2 studies across datasets and seeds."""

from __future__ import annotations

import json
import time
from typing import Any

from app.core.evaluation import EvaluationContext, EvaluationEngine
from app.core.image_io import base64_to_image
from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal
from app.core.optimization.scoring import normalize_weights, objective_scores, weighted_score
from app.core.pipeline import PipelineEngine, PipelineStep
from app.services.asset_store import AssetStore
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

    def execute_study(self, study_id: str, *, rerun_from_manifest: str | None = None) -> list[dict[str, Any]]:
        study = self.studies.get(study_id)
        dataset = self.datasets.get(study["dataset_id"])
        preview = self.split_service.preview(dataset, study["split_policy"])
        assignments = preview["assignments"]
        goal = get_goal(study["goal_id"])
        metrics = list(study.get("metrics") or goal.metrics)
        weights = normalize_weights(study.get("weights") or goal.default_weights, goal)

        run_ids: list[str] = []
        for seed in study.get("seeds") or [42]:
            started = time.perf_counter()
            chosen_steps, candidate_summary = self._select_pipeline_for_seed(
                dataset=dataset,
                assignments=assignments,
                study=study,
                seed=int(seed),
            )
            raw_records = self._replay_pipeline(
                dataset=dataset,
                assignments=assignments,
                study=study,
                metrics=metrics,
                chosen_steps=chosen_steps,
                weights=weights,
            )
            timing_ms = {
                "process": float((time.perf_counter() - started) * 1000.0),
                "decode": 0.0,
                "encode": 0.0,
            }
            manifest = self.manifest_service.build_manifest(
                study=study,
                dataset=dataset,
                seed=int(seed),
                selected_pipeline=[self._step_to_dict(step) for step in chosen_steps],
                split_policy=preview["policy"],
                timing_ms=timing_ms,
            )
            run = self.runs.create(
                {
                    "study_id": study_id,
                    "status": "completed",
                    "seed": int(seed),
                    "selected_pipeline_label": " -> ".join(step.algorithm_id for step in chosen_steps),
                    "manifest": manifest,
                    "raw_records": raw_records,
                    "split_aggregates": self.stats_service.aggregate_run({"raw_records": raw_records}),
                    "candidate_summary": candidate_summary,
                }
            )
            run_ids.append(run["id"])

        study["run_ids"] = sorted(set((study.get("run_ids") or []) + run_ids))
        study["status"] = "completed"
        self.studies.update(study_id, {"run_ids": study["run_ids"], "status": "completed"})
        return [self.runs.get(run_id) for run_id in run_ids]

    def _select_pipeline_for_seed(
        self,
        *,
        dataset: dict[str, Any],
        assignments: dict[str, str],
        study: dict[str, Any],
        seed: int,
    ) -> tuple[list[PipelineStep], list[dict[str, Any]]]:
        score_by_signature: dict[str, list[float]] = {}
        steps_by_signature: dict[str, list[PipelineStep]] = {}

        for item in dataset.get("items") or []:
            if assignments.get(str(item["id"])) != "search":
                continue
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
                preview_max_side=study.get("preview_max_side", 512),
                full_res_refine=bool(study.get("full_res_refine", True)),
                ground_truth_mask=gt_mask,
                ground_truth_boxes=item.get("ground_truth_boxes") or [],
            )
            for candidate in result.candidates:
                signature = self._steps_signature(candidate.steps)
                score_by_signature.setdefault(signature, []).append(candidate.weighted_score)
                steps_by_signature[signature] = candidate.steps

        if not score_by_signature:
            raise ValueError("No search candidates were produced for the study.")

        ranked = sorted(
            (
                {
                    "signature": signature,
                    "mean_score": sum(scores) / len(scores),
                    "support": len(scores),
                    "pipeline_label": " -> ".join(step.algorithm_id for step in steps_by_signature[signature]),
                }
                for signature, scores in score_by_signature.items()
            ),
            key=lambda item: (item["mean_score"], item["support"]),
            reverse=True,
        )
        best_signature = ranked[0]["signature"]
        return steps_by_signature[best_signature], ranked[:10]

    def _replay_pipeline(
        self,
        *,
        dataset: dict[str, Any],
        assignments: dict[str, str],
        study: dict[str, Any],
        metrics: list[str],
        chosen_steps: list[PipelineStep],
        weights: dict[str, float],
    ) -> list[dict[str, Any]]:
        goal = get_goal(study["goal_id"])
        raw_records: list[dict[str, Any]] = []
        for item in dataset.get("items") or []:
            split = assignments.get(str(item["id"]), "unknown")
            image = self._load_image(item["image_hash"])
            gt_mask = (
                self._load_image(item["ground_truth_mask_hash"])
                if item.get("ground_truth_mask_hash")
                else None
            )
            result = self.pipeline_engine.execute(image, chosen_steps, keep_intermediates=False)
            evaluation = self.evaluation_engine.evaluate_context(
                EvaluationContext(
                    source_image=image,
                    processed_image=result.output_image,
                    clean_reference=None,
                    mask_ground_truth=gt_mask,
                    bbox_ground_truth=item.get("ground_truth_boxes") or None,
                    goal_id=goal.id,
                    processing_time_ms=result.total_elapsed_ms,
                ),
                metrics=[*metrics, "processing_time_ms"],
            )
            scores = objective_scores(evaluation.metrics, goal)
            total = weighted_score(scores, weights) if scores else None
            raw_records.append(
                {
                    "image_id": item["id"],
                    "split": split,
                    "weighted_score": total,
                    "total_elapsed_ms": result.total_elapsed_ms,
                    "evaluation": evaluation.to_dict(),
                    "selected": True,
                }
            )
        return raw_records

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
