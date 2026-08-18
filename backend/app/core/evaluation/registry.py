"""Metric registry for Stage 1 evaluation validity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.core.evaluation.context import EvaluationContext
from app.core.evaluation.supervised import detection_metrics, mask_metrics
from app.core.evaluation.types import MetricDirection, MetricKind, MetricValue
from app.core.image_utils import ensure_grayscale

MetricEvaluator = Callable[[EvaluationContext], float]


@dataclass(frozen=True)
class MetricDefinition:
    id: str
    label: str
    kind: MetricKind
    direction: MetricDirection
    evaluator: MetricEvaluator
    unit: str = ""
    nominal_range: tuple[float | None, float | None] = (None, None)
    required_references: tuple[str, ...] = ()
    valid_goals: tuple[str, ...] = ()
    implementation_version: int = 1
    note: str = ""
    legacy_aliases: tuple[str, ...] = field(default_factory=tuple)

    def unavailable(self, note: str = "") -> MetricValue:
        return MetricValue(
            id=self.id,
            label=self.label,
            kind=self.kind,
            direction=self.direction,
            value=None,
            status="unavailable",
            unit=self.unit,
            nominal_range=self.nominal_range,
            required_references=self.required_references,
            valid_goals=self.valid_goals,
            implementation_version=self.implementation_version,
            note=note or self.note,
            legacy_aliases=self.legacy_aliases,
        )

    def ok(self, value: float) -> MetricValue:
        return MetricValue(
            id=self.id,
            label=self.label,
            kind=self.kind,
            direction=self.direction,
            value=float(value),
            status="ok",
            unit=self.unit,
            nominal_range=self.nominal_range,
            required_references=self.required_references,
            valid_goals=self.valid_goals,
            implementation_version=self.implementation_version,
            note=self.note,
            legacy_aliases=self.legacy_aliases,
        )

    def error(self, note: str) -> MetricValue:
        return MetricValue(
            id=self.id,
            label=self.label,
            kind=self.kind,
            direction=self.direction,
            value=None,
            status="error",
            unit=self.unit,
            nominal_range=self.nominal_range,
            required_references=self.required_references,
            valid_goals=self.valid_goals,
            implementation_version=self.implementation_version,
            note=note,
            legacy_aliases=self.legacy_aliases,
        )


class MetricRegistry:
    def __init__(self) -> None:
        self._defs: dict[str, MetricDefinition] = {}
        self._aliases: dict[str, str] = {}

    def register(self, definition: MetricDefinition) -> None:
        self._defs[definition.id] = definition
        for alias in definition.legacy_aliases:
            self._aliases[alias] = definition.id

    def canonical_id(self, metric_id: str) -> str:
        return self._aliases.get(metric_id, metric_id)

    def get(self, metric_id: str) -> MetricDefinition:
        canonical = self.canonical_id(metric_id)
        return self._defs[canonical]

    def resolve_many(self, metric_ids: list[str] | tuple[str, ...]) -> list[MetricDefinition]:
        seen: set[str] = set()
        resolved: list[MetricDefinition] = []
        for metric_id in metric_ids:
            canonical = self.canonical_id(metric_id)
            if canonical in seen:
                continue
            seen.add(canonical)
            resolved.append(self._defs[canonical])
        return resolved

    def all(self) -> list[MetricDefinition]:
        return list(self._defs.values())


def _grays(ctx: EvaluationContext) -> tuple[np.ndarray, np.ndarray]:
    src = ensure_grayscale(ctx.source_image)
    proc = ensure_grayscale(ctx.processed_image)
    if src.shape != proc.shape:
        proc = cv2.resize(proc, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
    return src, proc


def _clean_and_proc(ctx: EvaluationContext) -> tuple[np.ndarray, np.ndarray]:
    if ctx.clean_reference is None:
        raise ValueError("clean_reference is required")
    clean = ensure_grayscale(ctx.clean_reference)
    proc = ensure_grayscale(ctx.processed_image)
    if clean.shape != proc.shape:
        proc = cv2.resize(proc, (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_AREA)
    return clean, proc


def _mse(ctx: EvaluationContext) -> float:
    ref, proc = _clean_and_proc(ctx)
    diff = ref.astype(np.float64) - proc.astype(np.float64)
    return float(np.mean(diff**2))


def _psnr(ctx: EvaluationContext) -> float:
    ref, proc = _clean_and_proc(ctx)
    mse = _mse(ctx)
    if mse == 0:
        return float("inf")
    return float(peak_signal_noise_ratio(ref, proc, data_range=255))


def _ssim(ctx: EvaluationContext) -> float:
    ref, proc = _clean_and_proc(ctx)
    return float(structural_similarity(ref, proc, data_range=255))


def _edge_density(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    edges = cv2.Canny(proc, 50, 150)
    return float(np.count_nonzero(edges) / edges.size)


def _sharpness(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    return float(cv2.Laplacian(proc, cv2.CV_64F).var())


def _contrast(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    return float(np.std(proc.astype(np.float64)))


def _edge_continuity(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    edges = cv2.Canny(proc, 50, 150)
    edge_count = int(np.count_nonzero(edges))
    if edge_count == 0:
        return 0.0
    num_labels, _ = cv2.connectedComponents(edges)
    components = max(num_labels - 1, 1)
    return float(edge_count / components / edges.size * 10.0)


def _edge_preservation(ctx: EvaluationContext) -> float:
    src, proc = _grays(ctx)
    ref_edges = cv2.Canny(src, 50, 150).astype(np.float64)
    proc_edges = cv2.Canny(proc, 50, 150).astype(np.float64)
    ref_flat = ref_edges.ravel()
    proc_flat = proc_edges.ravel()
    if ref_flat.std() < 1e-9 or proc_flat.std() < 1e-9:
        return 0.0
    corr = np.corrcoef(ref_flat, proc_flat)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(max(0.0, min(1.0, corr)))


def _noise_estimate(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    blurred = cv2.GaussianBlur(proc, (5, 5), 0)
    residual = proc.astype(np.float64) - blurred.astype(np.float64)
    return float(np.std(residual))


def _region_count(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    q = (proc // 32).astype(np.uint8)
    return float(len(np.unique(q)))


def _detection_coverage(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    edges = cv2.Canny(proc, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) >= 50]
    return float(min(1.0, sum(areas) / max(proc.size, 1)))


def _text_region_density(ctx: EvaluationContext) -> float:
    _, proc = _grays(ctx)
    mser = cv2.MSER_create()
    regions, _ = mser.detectRegions(proc)
    if not regions:
        return 0.0
    covered = np.zeros(proc.shape[:2], dtype=np.uint8)
    for pts in regions[:300]:
        x, y, w, h = cv2.boundingRect(pts)
        area = w * h
        if area < 40 or area > 12000:
            continue
        covered[y : y + h, x : x + w] = 1
    return float(np.count_nonzero(covered) / covered.size)


def _processing_time(ctx: EvaluationContext) -> float:
    if ctx.processing_time_ms is None:
        raise ValueError("processing_time_ms is required")
    return float(ctx.processing_time_ms)


def _mask_metric(name: str) -> MetricEvaluator:
    def _inner(ctx: EvaluationContext) -> float:
        if ctx.mask_ground_truth is None:
            raise ValueError("mask_ground_truth is required")
        return float(mask_metrics(ctx.processed_image, ctx.mask_ground_truth)[name])

    return _inner


def _bbox_metric(name: str) -> MetricEvaluator:
    from app.core.evaluation.supervised import extract_boxes_from_mask

    def _inner(ctx: EvaluationContext) -> float:
        if not ctx.bbox_ground_truth:
            raise ValueError("bbox_ground_truth is required")
        pred_boxes = extract_boxes_from_mask(ctx.processed_image)
        raw = detection_metrics(pred_boxes, ctx.bbox_ground_truth)
        if name == "ap50":
            return float(raw["map"])
        return float(raw[name])

    return _inner


_DEFAULT_REGISTRY: MetricRegistry | None = None


def get_metric_registry() -> MetricRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is not None:
        return _DEFAULT_REGISTRY

    registry = MetricRegistry()
    registry.register(
        MetricDefinition(
            id="mse",
            label="MSE",
            kind="full_reference",
            direction="minimize",
            evaluator=_mse,
            unit="pixel^2",
            nominal_range=(0.0, 5000.0),
            required_references=("clean_reference",),
            implementation_version=2,
            note="Unavailable unless an explicit clean reference is provided.",
        )
    )
    registry.register(
        MetricDefinition(
            id="psnr",
            label="PSNR",
            kind="full_reference",
            direction="maximize",
            evaluator=_psnr,
            unit="dB",
            nominal_range=(0.0, 50.0),
            required_references=("clean_reference",),
            implementation_version=2,
            note="Unavailable unless an explicit clean reference is provided.",
        )
    )
    registry.register(
        MetricDefinition(
            id="ssim",
            label="SSIM",
            kind="full_reference",
            direction="maximize",
            evaluator=_ssim,
            unit="ratio",
            nominal_range=(0.0, 1.0),
            required_references=("clean_reference",),
            implementation_version=2,
            note="Unavailable unless an explicit clean reference is provided.",
        )
    )
    registry.register(
        MetricDefinition(
            id="edge_density",
            label="Edge Density",
            kind="diagnostic",
            direction="maximize",
            evaluator=_edge_density,
            nominal_range=(0.0, 1.0),
            implementation_version=2,
            note="Diagnostic edge coverage; not edge accuracy.",
        )
    )
    registry.register(
        MetricDefinition(
            id="sharpness",
            label="Sharpness",
            kind="no_reference",
            direction="maximize",
            evaluator=_sharpness,
            nominal_range=(0.0, 800.0),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="contrast",
            label="Contrast",
            kind="no_reference",
            direction="maximize",
            evaluator=_contrast,
            nominal_range=(0.0, 120.0),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="edge_continuity",
            label="Edge Continuity",
            kind="no_reference",
            direction="maximize",
            evaluator=_edge_continuity,
            nominal_range=(0.0, 1.0),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="edge_preservation",
            label="Edge Preservation",
            kind="no_reference",
            direction="maximize",
            evaluator=_edge_preservation,
            nominal_range=(0.0, 1.0),
            implementation_version=2,
            note="Correlation with source-image edges; proxy for structure retention.",
        )
    )
    registry.register(
        MetricDefinition(
            id="noise_estimate",
            label="Noise Estimate",
            kind="no_reference",
            direction="minimize",
            evaluator=_noise_estimate,
            nominal_range=(0.0, 50.0),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="region_count",
            label="Region Count",
            kind="diagnostic",
            direction="target",
            evaluator=_region_count,
            nominal_range=(0.0, 10.0),
            implementation_version=2,
            note="Diagnostic region complexity; not segmentation quality.",
        )
    )
    registry.register(
        MetricDefinition(
            id="diagnostic_detection_coverage",
            label="Diagnostic Detection Coverage",
            kind="diagnostic",
            direction="maximize",
            evaluator=_detection_coverage,
            nominal_range=(0.0, 1.0),
            implementation_version=2,
            note="Diagnostic contour/edge coverage; not detection accuracy.",
            legacy_aliases=("detection_density",),
        )
    )
    registry.register(
        MetricDefinition(
            id="text_region_density",
            label="Text Region Coverage",
            kind="diagnostic",
            direction="maximize",
            evaluator=_text_region_density,
            nominal_range=(0.0, 1.0),
            implementation_version=2,
            note="Diagnostic text-like coverage; not OCR accuracy.",
        )
    )
    registry.register(
        MetricDefinition(
            id="precision",
            label="Precision",
            kind="supervised",
            direction="maximize",
            evaluator=_mask_metric("precision"),
            nominal_range=(0.0, 1.0),
            required_references=("mask_ground_truth",),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="recall",
            label="Recall",
            kind="supervised",
            direction="maximize",
            evaluator=_mask_metric("recall"),
            nominal_range=(0.0, 1.0),
            required_references=("mask_ground_truth",),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="f1",
            label="F1",
            kind="supervised",
            direction="maximize",
            evaluator=_mask_metric("f1"),
            nominal_range=(0.0, 1.0),
            required_references=("mask_ground_truth",),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="iou",
            label="IoU",
            kind="supervised",
            direction="maximize",
            evaluator=_mask_metric("iou"),
            nominal_range=(0.0, 1.0),
            required_references=("mask_ground_truth",),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="dice",
            label="Dice",
            kind="supervised",
            direction="maximize",
            evaluator=_mask_metric("dice"),
            nominal_range=(0.0, 1.0),
            required_references=("mask_ground_truth",),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="ap50",
            label="AP@0.5",
            kind="supervised",
            direction="maximize",
            evaluator=_bbox_metric("ap50"),
            nominal_range=(0.0, 1.0),
            required_references=("bbox_ground_truth",),
            implementation_version=2,
            legacy_aliases=("map",),
        )
    )
    registry.register(
        MetricDefinition(
            id="mean_iou",
            label="Mean IoU",
            kind="supervised",
            direction="maximize",
            evaluator=_bbox_metric("mean_iou"),
            nominal_range=(0.0, 1.0),
            required_references=("bbox_ground_truth",),
            implementation_version=2,
        )
    )
    registry.register(
        MetricDefinition(
            id="processing_time_ms",
            label="Processing Time (ms)",
            kind="performance",
            direction="minimize",
            evaluator=_processing_time,
            unit="ms",
            nominal_range=(0.0, 1000.0),
            implementation_version=2,
        )
    )
    _DEFAULT_REGISTRY = registry
    return registry
