"""Quantitative evaluation metrics with Stage 1 registry/context support."""

from __future__ import annotations

import numpy as np
from app.core.evaluation.context import EvaluationContext, EvaluationMetadata
from app.core.evaluation.registry import get_metric_registry
from app.core.evaluation.types import EvaluationResult


class EvaluationEngine:
    """Compute quantitative metrics from an explicit evaluation context."""

    PHASE1_METRICS = ("mse", "psnr", "ssim", "edge_density", "processing_time_ms")
    PHASE2_METRICS = (
        "sharpness",
        "contrast",
        "edge_continuity",
        "edge_preservation",
        "noise_estimate",
    )
    PHASE4_METRICS = (
        "region_count",
        "detection_density",
        "text_region_density",
    )
    ALL_METRICS = PHASE1_METRICS + PHASE2_METRICS + PHASE4_METRICS

    def __init__(self) -> None:
        self.registry = get_metric_registry()

    def evaluate_context(
        self,
        context: EvaluationContext,
        *,
        metrics: list[str] | None = None,
    ) -> EvaluationResult:
        selected_ids = list(metrics or self.PHASE1_METRICS)
        if context.processing_time_ms is not None and "processing_time_ms" not in selected_ids:
            selected_ids.append("processing_time_ms")
        result = EvaluationResult(context_metadata=context.metadata.to_dict())

        for definition in self.registry.resolve_many(selected_ids):
            missing = [
                ref_name
                for ref_name in definition.required_references
                if (
                    (value := getattr(context, ref_name, None)) is None
                    or (
                        # Empty bbox list is a valid empty-GT case; policy decides scoring.
                        # Only treat None as missing for bbox_ground_truth.
                        isinstance(value, list)
                        and len(value) == 0
                        and ref_name != "bbox_ground_truth"
                    )
                )
            ]
            if missing:
                result.add_metric(
                    definition.unavailable(
                        f"Unavailable: requires {', '.join(missing)} for {definition.label}."
                    )
                )
                continue
            try:
                result.add_metric(definition.ok(definition.evaluator(context)))
            except ValueError as exc:
                result.add_metric(definition.unavailable(str(exc)))
                result.notes.append(f"{definition.id}: {exc}")
            except Exception as exc:  # noqa: BLE001 - keep evaluation resilient
                result.add_metric(definition.error(str(exc)))
                result.notes.append(f"Metric '{definition.id}' failed: {exc}")

        return result

    def evaluate(
        self,
        reference: np.ndarray,
        processed: np.ndarray,
        *,
        processing_time_ms: float | None = None,
        metrics: list[str] | None = None,
    ) -> EvaluationResult:
        return self.evaluate_context(
            EvaluationContext(
                source_image=reference,
                processed_image=processed,
                clean_reference=None,
                metadata=EvaluationMetadata(
                    extras={"legacy_reference_behavior": "reference_mapped_to_source_image"}
                ),
                processing_time_ms=processing_time_ms,
            ),
            metrics=metrics,
        )

    def compare_candidates(
        self,
        reference: np.ndarray,
        candidates: dict[str, np.ndarray],
        *,
        times_ms: dict[str, float] | None = None,
        metrics: list[str] | None = None,
    ) -> dict[str, EvaluationResult]:
        times_ms = times_ms or {}
        return {
            name: self.evaluate(
                reference,
                image,
                processing_time_ms=times_ms.get(name),
                metrics=metrics,
            )
            for name, image in candidates.items()
        }
