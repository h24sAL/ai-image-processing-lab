"""Optimization orchestration: generate → search → evaluate → Pareto."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.core.evaluation import EvaluationContext, EvaluationEngine
from app.core.evaluation.supervised import (
    BBox,
    detection_metrics,
    extract_boxes_from_mask,
    mask_metrics,
)
from app.core.optimization.goals import GoalDefinition, get_goal
from app.core.optimization.pareto import pareto_front_indices
from app.core.optimization.progress import ProgressCallback, ProgressEvent
from app.core.optimization.scoring import (
    build_score_bundle,
    maximize_mask,
    normalize_weights,
    objective_scores,
    objective_vector,
    weighted_score,
)
from app.core.optimization.search import STRATEGIES, generate_pipeline_variants
from app.core.optimization.skopt_search import propose_bayesian_pipelines, skopt_available
from app.core.pipeline import PipelineEngine, PipelineStep


@dataclass
class CandidateRecord:
    name: str
    template: list[str]
    steps: list[PipelineStep]
    output_image: np.ndarray
    total_elapsed_ms: float
    metrics: dict[str, float]
    objective_scores: dict[str, float]
    weighted_score: float
    evaluation_result: dict[str, Any] = field(default_factory=dict)
    is_pareto_optimal: bool = False
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    searched_at_preview: bool = False
    refined_full_res: bool = False
    candidate_label: str = "Heuristic Candidate"
    scoring: dict[str, Any] = field(default_factory=dict)
    output_artifact_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    goal_id: str
    strategy: str
    weights: dict[str, float]
    candidates: list[CandidateRecord]
    pareto_front: list[str]
    best_by_weighted_score: str | None
    trials_evaluated: int
    trials_failed: int
    preview_max_side: int | None = None
    full_res_refined: bool = False
    budget_history: list[dict[str, Any]] = field(default_factory=list)
    search_backend: str = "precomputed"
    total_budget: int = 0
    elapsed_ms: float = 0.0
    selection_mode: str = "heuristic"


class OptimizationEngine:
    """Run purpose-driven pipeline/parameter search with quantitative scoring."""

    def __init__(
        self,
        *,
        pipeline_engine: PipelineEngine | None = None,
        evaluation_engine: EvaluationEngine | None = None,
    ) -> None:
        self.pipeline_engine = pipeline_engine or PipelineEngine()
        self.evaluation_engine = evaluation_engine or EvaluationEngine()

    def optimize(
        self,
        image: np.ndarray,
        goal_id: str,
        *,
        strategy: str = "random",
        max_candidates: int = 12,
        max_trials_per_template: int = 6,
        weights: dict[str, float] | None = None,
        seed: int = 42,
        preview_max_side: int | None = 512,
        full_res_refine: bool = True,
        ground_truth_mask: np.ndarray | None = None,
        ground_truth_boxes: list[dict[str, Any]] | None = None,
        supervised_blend: float = 0.45,
        progress_callback: ProgressCallback | None = None,
    ) -> OptimizationResult:
        if strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Expected one of {sorted(STRATEGIES)}"
            )
        if max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if max_trials_per_template < 1:
            raise ValueError("max_trials_per_template must be >= 1")

        goal = get_goal(goal_id)
        resolved_weights = normalize_weights(weights or goal.default_weights, goal)
        rng = random.Random(seed)
        started = time.perf_counter()
        budget_history: list[dict[str, Any]] = []

        search_image, used_preview = self._maybe_downscale(image, preview_max_side)
        gt_mask_search = None
        if ground_truth_mask is not None:
            gt_mask_search = ground_truth_mask
            if used_preview and gt_mask_search.shape[:2] != search_image.shape[:2]:
                gt_mask_search = cv2.resize(
                    gt_mask_search,
                    (search_image.shape[1], search_image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

        gt_boxes = [BBox.from_dict(b) for b in (ground_truth_boxes or [])]
        gt_boxes_search = (
            gt_boxes
            if not used_preview
            else self._scale_boxes(
                gt_boxes, src_shape=image.shape[:2], dst_shape=search_image.shape[:2]
            )
        )
        metric_names = list(goal.metrics)

        def emit(event: ProgressEvent) -> None:
            if progress_callback is not None:
                progress_callback(event)

        # Precompute trial list for non-sequential strategies; bayesian may be sequential.
        search_backend = "precomputed"
        trial_pipelines: list[tuple[tuple[str, ...], list[PipelineStep]]] = []

        if strategy == "bayesian":
            search_backend = "skopt" if skopt_available() else "heuristic_bayesian"
            for template in goal.pipeline_templates:
                # Placeholder entries; filled during sequential eval below.
                for _ in range(max_trials_per_template):
                    trial_pipelines.append((template, []))
        else:
            trial_pipelines = self._build_trials(
                goal,
                strategy=strategy,
                max_trials_per_template=max_trials_per_template,
                rng=rng,
            )

        total_trials = len(trial_pipelines)
        emit(
            ProgressEvent(
                event="started",
                trial=0,
                total_trials=total_trials,
                elapsed_ms=0.0,
                message=f"strategy={strategy} backend={search_backend}",
            )
        )

        records: list[CandidateRecord] = []
        failed = 0
        best_score: float | None = None
        best_name: str | None = None
        trial_counter = 0

        if strategy == "bayesian":
            for template in goal.pipeline_templates:
                def _eval_steps(steps: list[PipelineStep], tmpl=template) -> float:
                    nonlocal trial_counter, failed, best_score, best_name
                    trial_counter += 1
                    name = f"Candidate {trial_counter}"
                    try:
                        record = self._evaluate_pipeline(
                            search_image,
                            name=name,
                            template=tmpl,
                            steps=steps,
                            metric_names=metric_names,
                            goal=goal,
                            weights=resolved_weights,
                            ground_truth_mask=gt_mask_search,
                            ground_truth_boxes=gt_boxes_search,
                            supervised_blend=supervised_blend,
                        )
                        record.searched_at_preview = used_preview
                        records.append(record)
                        score = record.weighted_score
                    except Exception as exc:  # noqa: BLE001
                        failed += 1
                        records.append(
                            CandidateRecord(
                                name=name,
                                template=list(tmpl),
                                steps=steps,
                                output_image=search_image.copy(),
                                total_elapsed_ms=0.0,
                                metrics={},
                                objective_scores={obj.id: 0.0 for obj in goal.objectives},
                                weighted_score=-1.0,
                                evaluation_result={},
                                notes=[],
                                error=str(exc),
                                searched_at_preview=used_preview,
                            )
                        )
                        score = -1.0

                    elapsed = (time.perf_counter() - started) * 1000.0
                    if score >= 0 and (best_score is None or score > best_score):
                        best_score = score
                        best_name = name
                    point = {
                        "trial": trial_counter,
                        "score": score,
                        "best_score": best_score,
                        "elapsed_ms": elapsed,
                        "name": name,
                        "template": list(tmpl),
                    }
                    budget_history.append(point)
                    emit(
                        ProgressEvent(
                            event="trial",
                            trial=trial_counter,
                            total_trials=total_trials,
                            elapsed_ms=elapsed,
                            best_score=best_score,
                            best_name=best_name,
                            current_name=name,
                            current_score=score,
                            current_template=list(tmpl),
                            failed=failed,
                            budget_history=list(budget_history),
                        )
                    )
                    return score

                propose_bayesian_pipelines(
                    template,
                    goal.search_grids,
                    max_trials=max_trials_per_template,
                    rng=rng,
                    evaluate=_eval_steps,
                )
                # backend name already decided; scores recorded via callback
        else:
            for template, steps in trial_pipelines:
                trial_counter += 1
                name = f"Candidate {trial_counter}"
                try:
                    record = self._evaluate_pipeline(
                        search_image,
                        name=name,
                        template=template,
                        steps=steps,
                        metric_names=metric_names,
                        goal=goal,
                        weights=resolved_weights,
                        ground_truth_mask=gt_mask_search,
                        ground_truth_boxes=gt_boxes_search,
                        supervised_blend=supervised_blend,
                    )
                    record.searched_at_preview = used_preview
                    records.append(record)
                    score = record.weighted_score
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    score = -1.0
                    records.append(
                        CandidateRecord(
                            name=name,
                            template=list(template),
                            steps=steps,
                            output_image=search_image.copy(),
                            total_elapsed_ms=0.0,
                            metrics={},
                            objective_scores={obj.id: 0.0 for obj in goal.objectives},
                            weighted_score=-1.0,
                            evaluation_result={},
                            notes=[],
                            error=str(exc),
                            searched_at_preview=used_preview,
                        )
                    )

                elapsed = (time.perf_counter() - started) * 1000.0
                if score >= 0 and (best_score is None or score > best_score):
                    best_score = score
                    best_name = name
                budget_history.append(
                    {
                        "trial": trial_counter,
                        "score": score,
                        "best_score": best_score,
                        "elapsed_ms": elapsed,
                        "name": name,
                        "template": list(template),
                    }
                )
                emit(
                    ProgressEvent(
                        event="trial",
                        trial=trial_counter,
                        total_trials=total_trials,
                        elapsed_ms=elapsed,
                        best_score=best_score,
                        best_name=best_name,
                        current_name=name,
                        current_score=score,
                        current_template=list(template),
                        failed=failed,
                        budget_history=list(budget_history),
                    )
                )

        successful = [r for r in records if r.error is None]
        successful.sort(key=lambda r: r.weighted_score, reverse=True)
        selected = successful[:max_candidates]

        refined = False
        if full_res_refine and used_preview and selected:
            refine_n = min(3, len(selected))
            for i in range(refine_n):
                preview_record = selected[i]
                emit(
                    ProgressEvent(
                        event="refine",
                        trial=i + 1,
                        total_trials=refine_n,
                        elapsed_ms=(time.perf_counter() - started) * 1000.0,
                        best_score=best_score,
                        best_name=best_name,
                        current_name=preview_record.name,
                        message="Full-resolution refine",
                        budget_history=list(budget_history),
                    )
                )
                try:
                    full_record = self._evaluate_pipeline(
                        image,
                        name=preview_record.name,
                        template=tuple(preview_record.template),
                        steps=preview_record.steps,
                        metric_names=metric_names,
                        goal=goal,
                        weights=resolved_weights,
                        ground_truth_mask=ground_truth_mask,
                        ground_truth_boxes=gt_boxes,
                        supervised_blend=supervised_blend,
                    )
                    full_record.searched_at_preview = True
                    full_record.refined_full_res = True
                    selected[i] = full_record
                    if best_score is None or full_record.weighted_score > best_score:
                        best_score = full_record.weighted_score
                        best_name = full_record.name
                    refined = True
                except Exception as exc:  # noqa: BLE001
                    preview_record.notes.append(f"Full-res refine failed: {exc}")

        self._mark_pareto(selected, goal)
        selected.sort(key=lambda r: r.weighted_score, reverse=True)

        selected_names = {r.name for r in selected}
        for record in successful:
            if record.is_pareto_optimal and record.name not in selected_names:
                selected.append(record)
                selected_names.add(record.name)
        selected.sort(key=lambda r: r.weighted_score, reverse=True)
        pareto_names = [r.name for r in selected if r.is_pareto_optimal]
        best = selected[0].name if selected else None
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        result = OptimizationResult(
            goal_id=goal.id,
            strategy=strategy,
            weights=resolved_weights,
            candidates=selected,
            pareto_front=pareto_names,
            best_by_weighted_score=best,
            trials_evaluated=len(successful),
            trials_failed=failed,
            preview_max_side=preview_max_side if used_preview else None,
            full_res_refined=refined,
            budget_history=budget_history,
            search_backend=search_backend,
            total_budget=total_trials,
            elapsed_ms=elapsed_ms,
        )
        emit(
            ProgressEvent(
                event="completed",
                trial=total_trials,
                total_trials=total_trials,
                elapsed_ms=elapsed_ms,
                best_score=selected[0].weighted_score if selected else None,
                best_name=best,
                failed=failed,
                budget_history=budget_history,
                message="Optimization completed",
            )
        )
        return result

    def _evaluate_pipeline(
        self,
        image: np.ndarray,
        *,
        name: str,
        template: tuple[str, ...] | list[str],
        steps: list[PipelineStep],
        metric_names: list[str],
        goal: GoalDefinition,
        weights: dict[str, float],
        ground_truth_mask: np.ndarray | None,
        ground_truth_boxes: list[BBox],
        supervised_blend: float,
    ) -> CandidateRecord:
        result = self.pipeline_engine.execute(image, steps, keep_intermediates=False)
        evaluation = self.evaluation_engine.evaluate_context(
            EvaluationContext(
                source_image=image,
                processed_image=result.output_image,
                clean_reference=None,
                mask_ground_truth=ground_truth_mask,
                bbox_ground_truth=ground_truth_boxes or None,
                goal_id=goal.id,
                processing_time_ms=result.total_elapsed_ms,
                processed_artifact=result.output_artifact,
            ),
            metrics=[*metric_names, "processing_time_ms"],
        )
        notes = list(evaluation.notes)
        metrics = dict(evaluation.metrics)

        supervised_score = None
        if ground_truth_mask is not None:
            sm = mask_metrics(result.output_image, ground_truth_mask)
            metrics.update(
                {
                    f"gt_{k}": v
                    for k, v in sm.items()
                    if k in {"precision", "recall", "f1", "iou", "dice"}
                }
            )
            metrics.update(sm)
            supervised_score = sm["f1"]
            notes.append("Supervised mask metrics enabled (precision/recall/f1/iou/dice).")
        elif ground_truth_boxes:
            from app.core.artifacts.kinds import ArtifactKind

            if (
                result.output_artifact.kind == ArtifactKind.DETECTIONS
                and result.output_artifact.detections
            ):
                pred_boxes = [
                    BBox(
                        x=d.x,
                        y=d.y,
                        w=d.w,
                        h=d.h,
                        label=d.class_id,
                        confidence=d.score,
                    )
                    for d in result.output_artifact.detections
                ]
            else:
                pred_boxes = extract_boxes_from_mask(result.output_image)
            dm = detection_metrics(pred_boxes, ground_truth_boxes, class_aware_matching=True)
            metrics.update(
                {
                    f"gt_{k}": v
                    for k, v in dm.items()
                    if k in {"precision", "recall", "f1", "ap50", "ap75", "coco_map", "mean_iou"}
                    and isinstance(v, (int, float))
                }
            )
            for key in ("precision", "recall", "f1", "ap50", "ap75", "coco_map", "mean_iou", "map"):
                if key in dm and isinstance(dm[key], (int, float)):
                    metrics[key] = float(dm[key])
            supervised_score = float(dm["f1"])
            notes.append("Supervised bbox metrics enabled (class-aware AP@0.5/0.75/COCO).")

        # Rebuild evaluation metrics dict for scoring (include supervised keys)
        evaluation.metrics.update(
            {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        )
        bundle = build_score_bundle(
            evaluation=evaluation,
            goal=goal,
            weights=weights,
            has_clean_reference=False,
            has_supervised_gt=supervised_score is not None,
        )
        scores = dict(bundle.normalized_scores)
        base = bundle.final_score if bundle.final_score is not None else 0.0
        if supervised_score is not None:
            blend = min(max(supervised_blend, 0.0), 1.0)
            score = (1.0 - blend) * base + blend * (supervised_score * 100.0)
            scores["supervised_f1"] = float(supervised_score * 100.0)
        else:
            score = base

        evaluation.scoring = bundle.to_dict()
        return CandidateRecord(
            name=name,
            template=list(template),
            steps=[
                PipelineStep(
                    algorithm_id=s.algorithm_id,
                    parameters=dict(s.parameters),
                    enabled=s.enabled,
                    step_id=s.step_id,
                )
                for s in steps
            ],
            output_image=result.output_image,
            total_elapsed_ms=result.total_elapsed_ms,
            metrics=metrics,
            objective_scores=scores,
            weighted_score=float(score),
            evaluation_result=evaluation.to_dict(),
            notes=notes,
            candidate_label=bundle.candidate_label,
            scoring=bundle.to_dict(),
            output_artifact_meta=result.output_artifact.to_metadata_dict(),
        )

    def _build_trials(
        self,
        goal: GoalDefinition,
        *,
        strategy: str,
        max_trials_per_template: int,
        rng: random.Random,
    ) -> list[tuple[tuple[str, ...], list[PipelineStep]]]:
        trials: list[tuple[tuple[str, ...], list[PipelineStep]]] = []
        for template in goal.pipeline_templates:
            variants = generate_pipeline_variants(
                template,
                goal.search_grids,
                strategy,
                max_trials=max_trials_per_template,
                rng=rng,
            )
            for steps in variants:
                trials.append((template, steps))
        rng.shuffle(trials)
        return trials

    @staticmethod
    def _mark_pareto(records: list[CandidateRecord], goal: GoalDefinition) -> None:
        if not records:
            return
        vectors = [objective_vector(r.objective_scores, goal) for r in records]
        mask = maximize_mask(goal)
        front = set(pareto_front_indices(vectors, maximize=mask))
        for i, record in enumerate(records):
            record.is_pareto_optimal = i in front

    @staticmethod
    def _maybe_downscale(
        image: np.ndarray, preview_max_side: int | None
    ) -> tuple[np.ndarray, bool]:
        if not preview_max_side or preview_max_side <= 0:
            return image, False
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= preview_max_side:
            return image, False
        scale = preview_max_side / float(longest)
        resized = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return resized, True

    @staticmethod
    def _scale_boxes(
        boxes: list[BBox],
        *,
        src_shape: tuple[int, int],
        dst_shape: tuple[int, int],
    ) -> list[BBox]:
        src_h, src_w = src_shape
        dst_h, dst_w = dst_shape
        sx = dst_w / max(src_w, 1)
        sy = dst_h / max(src_h, 1)
        return [
            BBox(
                x=b.x * sx,
                y=b.y * sy,
                w=b.w * sx,
                h=b.h * sy,
                label=b.label,
                confidence=b.confidence,
            )
            for b in boxes
        ]
