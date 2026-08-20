from __future__ import annotations

from app.core.evaluation import get_metric_registry


def test_registry_exposes_metadata_and_aliases() -> None:
    registry = get_metric_registry()

    definition = registry.get("diagnostic_detection_coverage")
    assert definition.id == "proxy_diagnostic_detection_coverage"
    assert definition.kind == "diagnostic"
    assert definition.direction == "maximize"
    assert definition.implementation_version == 3

    alias = registry.get("detection_density")
    assert alias.id == "proxy_diagnostic_detection_coverage"

    ap50 = registry.get("map")
    assert ap50.id == "ap50"
    assert "AP@0.5" in ap50.label

