"""Typed evaluation results with metric metadata and availability."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


MetricKind = Literal[
    "full_reference",
    "no_reference",
    "supervised",
    "diagnostic",
    "performance",
]
MetricDirection = Literal["maximize", "minimize", "target"]
MetricStatus = Literal["ok", "unavailable", "error"]


@dataclass(frozen=True)
class MetricValue:
    id: str
    label: str
    kind: MetricKind
    direction: MetricDirection
    value: float | None
    status: MetricStatus
    unit: str = ""
    nominal_range: tuple[float | None, float | None] = (None, None)
    required_references: tuple[str, ...] = ()
    valid_goals: tuple[str, ...] = ()
    implementation_version: int = 1
    note: str = ""
    legacy_aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "direction": self.direction,
            "value": self.value,
            "status": self.status,
            "unit": self.unit,
            "nominal_range": [self.nominal_range[0], self.nominal_range[1]],
            "required_references": list(self.required_references),
            "valid_goals": list(self.valid_goals),
            "implementation_version": self.implementation_version,
            "note": self.note,
            "legacy_aliases": list(self.legacy_aliases),
        }


@dataclass
class EvaluationResult:
    metrics: dict[str, float] = field(default_factory=dict)
    metric_details: dict[str, MetricValue] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    schema_version: int = 3
    context_metadata: dict[str, Any] = field(default_factory=dict)
    scoring: dict[str, Any] = field(default_factory=dict)

    def add_metric(self, metric: MetricValue) -> None:
        self.metric_details[metric.id] = metric
        if metric.status == "ok" and metric.value is not None:
            self.metrics[metric.id] = float(metric.value)
            for alias in metric.legacy_aliases:
                self.metrics[alias] = float(metric.value)
                # Keep alias details for v2 clients
                if alias not in self.metric_details:
                    self.metric_details[alias] = metric

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "metric_details": {
                key: value.to_dict() for key, value in self.metric_details.items()
            },
            "notes": self.notes,
            "schema_version": self.schema_version,
            "context_metadata": self.context_metadata,
            "scoring": self.scoring,
        }
