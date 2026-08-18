from __future__ import annotations

import cv2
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


def test_green_channel_extracts_middle_channel() -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :, 1] = 180
    image[:, :, 0] = 20
    image[:, :, 2] = 40
    output = get_registry().get("green_channel").apply(image, {})
    assert np.all(output[:, :, 0] == 180)
    assert np.all(output[:, :, 1] == 180)
    assert np.all(output[:, :, 2] == 180)


def test_small_region_removal_removes_tiny_components() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[2:4, 2:4] = 255
    image[10:22, 10:22] = 255
    output = get_registry().get("small_region_removal").apply(
        image,
        {"min_area": 20, "threshold": 127, "invert": False},
    )
    assert output[3, 3, 0] == 0
    assert output[15, 15, 0] == 255


def test_fixed_threshold_binarizes_at_configured_value() -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:4, :] = 40
    image[4:, :] = 200
    output = get_registry().get("threshold").apply(image, {"threshold": 127, "invert": False})
    assert np.all(output[:4, :, 0] == 0)
    assert np.all(output[4:, :, 0] == 255)


def test_fixed_threshold_invert_swaps_polarity() -> None:
    image = np.full((4, 4, 3), 40, dtype=np.uint8)
    normal = get_registry().get("threshold").apply(image, {"threshold": 127, "invert": False})
    inverted = get_registry().get("threshold").apply(image, {"threshold": 127, "invert": True})
    assert np.all(normal[:, :, 0] == 0)
    assert np.all(inverted[:, :, 0] == 255)


def test_shape_filter_keeps_round_region_and_rejects_thin_line() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.circle(image, (18, 18), 8, (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (40, 10), (44, 54), (255, 255, 255), thickness=-1)
    output = get_registry().get("shape_filter").apply(
        image,
        {
            "threshold": 127,
            "invert": False,
            "min_area": 20,
            "max_area": 2000,
            "min_aspect_ratio": 0.5,
            "max_aspect_ratio": 1.8,
            "min_circularity": 0.3,
            "min_solidity": 0.8,
        },
    )
    assert output[18, 18, 0] == 255
    assert output[30, 42, 0] == 0
