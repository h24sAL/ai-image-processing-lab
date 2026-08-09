"""Morphology, histogram equalization, and vessel extraction."""

from __future__ import annotations

import numpy as np

from app.core.algorithms import get_registry
from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal, list_goals


MORPH_IDS = {
    "morphology",
    "morph_erode",
    "morph_dilate",
    "morph_open",
    "morph_close",
    "morph_tophat",
    "morph_blackhat",
    "morph_gradient",
}


def test_morphology_and_hist_eq_registered() -> None:
    ids = set(get_registry().ids())
    assert MORPH_IDS.issubset(ids)
    assert "histogram_equalization" in ids
    assert "frangi_vessel" in ids
    assert "vessel_enhance" in ids


def test_morphology_ops_preserve_shape(sample_bgr: np.ndarray) -> None:
    for algo_id in sorted(MORPH_IDS):
        algo = get_registry().get(algo_id)
        params = algo.get_defaults()
        if algo_id == "morphology":
            params["operation"] = "tophat"
        out = algo.apply(sample_bgr, params)
        assert out.dtype == np.uint8
        assert out.shape == sample_bgr.shape


def test_histogram_equalization(sample_bgr: np.ndarray) -> None:
    algo = get_registry().get("histogram_equalization")
    out = algo.apply(sample_bgr, algo.get_defaults())
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8


def test_frangi_and_vessel_enhance(sample_bgr: np.ndarray) -> None:
    frangi = get_registry().get("frangi_vessel")
    params = frangi.get_defaults()
    params["scale_max"] = 2.0
    params["scale_step"] = 1.0
    out = frangi.apply(sample_bgr, params)
    assert out.shape == sample_bgr.shape

    enhance = get_registry().get("vessel_enhance")
    out2 = enhance.apply(sample_bgr, enhance.get_defaults())
    assert out2.shape == sample_bgr.shape


def test_vessel_extraction_goal_registered() -> None:
    ids = {g.id for g in list_goals()}
    assert "vessel_extraction" in ids
    goal = get_goal("vessel_extraction")
    assert any("frangi_vessel" in t for t in goal.pipeline_templates)
    assert any("morph_tophat" in t for t in goal.pipeline_templates)


def test_vessel_optimization_smoke(sample_bgr: np.ndarray) -> None:
    engine = OptimizationEngine()
    result = engine.optimize(
        sample_bgr,
        "vessel_extraction",
        strategy="random",
        max_candidates=3,
        max_trials_per_template=1,
        seed=11,
        preview_max_side=64,
        full_res_refine=False,
    )
    assert result.trials_evaluated >= 1
    assert result.candidates
