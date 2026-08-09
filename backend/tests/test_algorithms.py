from __future__ import annotations

import numpy as np
import pytest

from app.core.algorithms import get_registry


PHASE1_IDS = {
    "grayscale",
    "gaussian",
    "median",
    "bilateral",
    "sobel",
    "canny",
    "otsu",
    "clahe",
}


def test_phase1_algorithms_registered() -> None:
    registry = get_registry()
    assert PHASE1_IDS.issubset(set(registry.ids()))


@pytest.mark.parametrize("algorithm_id", sorted(PHASE1_IDS))
def test_algorithm_applies_and_returns_uint8(algorithm_id: str, sample_bgr: np.ndarray) -> None:
    algo = get_registry().get(algorithm_id)
    params = algo.get_defaults()
    output = algo.apply(sample_bgr, params)
    assert output.dtype == np.uint8
    assert output.ndim == 3
    assert output.shape[2] == 3
    assert output.shape[:2] == sample_bgr.shape[:2]


def test_gaussian_rejects_unknown_params(sample_bgr: np.ndarray) -> None:
    algo = get_registry().get("gaussian")
    with pytest.raises(ValueError, match="Unknown parameters"):
        algo.validate_params({"kernel_size": 5, "sigma_x": 1.0, "sigma_y": 1.0, "foo": 1})


def test_canny_threshold_validation() -> None:
    algo = get_registry().get("canny")
    with pytest.raises(ValueError, match="threshold_low"):
        algo.validate_params(
            {"threshold_low": 200, "threshold_high": 50, "aperture_size": 3}
        )
