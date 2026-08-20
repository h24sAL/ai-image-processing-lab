"""Group-aware bootstrap CI unit tests."""

from __future__ import annotations

import pytest

from app.services.stats_service import StatsService


def test_bootstrap_ci_grouped_samples_group_ids_not_images() -> None:
    """Group A all 0s (many images), group B all 1s (few) — means only whole-group mixtures."""
    values_by_group = {
        "patient_A": [0.0] * 10,
        "patient_B": [1.0] * 2,
    }
    means, sampled_units = StatsService._bootstrap_group_resamples(
        values_by_group, repeats=200, seed=7
    )
    assert means
    assert len(means) == len(sampled_units) == 200

    allowed_group_ids = {"patient_A", "patient_B"}
    # With 2 groups resampled w/ replacement, sample means are only:
    # (A,A)->0, (B,B)->1, (A,B) or (B,A)-> 2/(10+2)=1/6
    allowed_means = {0.0, 1.0, 2.0 / 12.0}
    for mean, units in zip(means, sampled_units, strict=True):
        assert len(units) == 2
        assert set(units) <= allowed_group_ids
        assert mean == pytest.approx(min(allowed_means, key=lambda m: abs(m - mean)), abs=1e-12)
        # Never a mixed within-group ratio like k/12 for k not in {0,2,12}
        assert round(mean, 12) in {round(m, 12) for m in allowed_means}

    ci_low, ci_high = StatsService._bootstrap_ci_grouped(values_by_group, repeats=200, seed=7)
    assert ci_low is not None and ci_high is not None
    assert ci_low <= ci_high


def test_aggregate_run_uses_group_ci_unit() -> None:
    records = []
    # Patient A: three images valued 0
    for i in range(3):
        records.append(
            {
                "split": "test",
                "image_id": f"a{i}",
                "group_id": "patient_A",
                "evaluation": {
                    "metrics": {"ap50": 0.0},
                    "metric_details": {"ap50": {"status": "ok", "value": 0.0}},
                },
            }
        )
    # Patient B: one image valued 1
    records.append(
        {
            "split": "test",
            "image_id": "b0",
            "group_id": "patient_B",
            "evaluation": {
                "metrics": {"ap50": 1.0},
                "metric_details": {"ap50": {"status": "ok", "value": 1.0}},
            },
        }
    )
    aggs = StatsService().aggregate_run({"raw_records": records})
    by_split = {row["split"]: row for row in aggs}
    test_row = by_split["test"]
    assert test_row["ci_unit"] == "group"
    assert "group" in test_row["ci_note"].lower()
    assert "image" not in test_row["ci_note"].lower() or "within" in test_row["ci_note"].lower()
    assert test_row["metrics"]["ap50"]["ci_unit"] == "group"


def test_aggregate_run_image_ci_without_group_id() -> None:
    records = [
        {
            "split": "test",
            "image_id": f"i{i}",
            "evaluation": {
                "metrics": {"dice": float(i)},
                "metric_details": {"dice": {"status": "ok", "value": float(i)}},
            },
        }
        for i in range(4)
    ]
    aggs = StatsService().aggregate_run({"raw_records": records})
    test_row = next(r for r in aggs if r["split"] == "test")
    assert test_row["ci_unit"] == "image"
    assert "groups" not in test_row["ci_note"].lower() or "not pixels or groups" in test_row["ci_note"].lower()
    assert test_row["metrics"]["dice"]["ci_unit"] == "image"


def test_empty_gt_fp_includes_zero_pred_in_denominator() -> None:
    run = {
        "raw_records": [
            {
                "split": "test",
                "image_id": "empty_fp",
                "detection_eval": {
                    "empty_gt": True,
                    "false_positive_count": 2,
                    "prediction_count": 2,
                    "megapixels": 1.0,
                    "image_width": 1000,
                    "image_height": 1000,
                },
                "evaluation": {"metrics": {}, "metric_details": {}},
            },
            {
                "split": "test",
                "image_id": "empty_zero_pred",
                "detection_eval": {
                    "empty_gt": True,
                    "false_positive_count": 0,
                    "prediction_count": 0,
                    "megapixels": 1.0,
                    "image_width": 1000,
                    "image_height": 1000,
                },
                "evaluation": {"metrics": {}, "metric_details": {}},
            },
            {
                "split": "test",
                "image_id": "with_gt",
                "detection_eval": {
                    "empty_gt": False,
                    "false_positive_count": None,
                    "prediction_count": 3,
                    "megapixels": 1.0,
                },
                "evaluation": {"metrics": {}, "metric_details": {}},
            },
        ]
    }
    aggs = StatsService().aggregate_run(run)
    test_row = next(r for r in aggs if r["split"] == "test")
    empty = test_row["false_positive_rates"]["empty_gt"]
    assert empty["n_empty_gt_images"] == 2  # includes zero-pred empty-GT
    assert empty["fp_per_empty_gt_image"] == pytest.approx(1.0)  # 2 FP / 2 images
    assert empty["fraction_empty_gt_images_with_fp"] == pytest.approx(0.5)
    assert empty["fp_per_megapixel_on_empty_gt"] == pytest.approx(1.0)  # 2 / 2.0
