from __future__ import annotations

import cv2
import numpy as np

from app.core.algorithms import get_registry
from app.core.algorithms.segmentation import LAST_SHAPE_FILTER_DEBUG, _bbox_aspect_ratio


PASSTHROUGH = {
    "threshold": 0,
    "invert": False,
    "min_area": 0,
    "max_area": 5000000,
    "min_aspect_ratio": 0.0,
    "max_aspect_ratio": 100.0,
    "min_circularity": 0.0,
    "min_solidity": 0.0,
    "debug": True,
}


def _to_bgr(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return mask


def _fg(image: np.ndarray) -> np.ndarray:
    return image[:, :, 0] > 0


def _apply(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    algo = get_registry().get("shape_filter")
    return algo.apply(image, dict(PASSTHROUGH if params is None else params))


def test_passthrough_keeps_thin_binary_vessels() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.line(mask, (4, 32), (60, 32), 255, 1)
    cv2.line(mask, (32, 8), (48, 48), 255, 1)
    output = _apply(_to_bgr(mask))
    assert np.array_equal(_fg(output), mask > 0)
    assert LAST_SHAPE_FILTER_DEBUG["components_removed"] == 0
    assert LAST_SHAPE_FILTER_DEBUG["foreground_pixels_before"] == LAST_SHAPE_FILTER_DEBUG["foreground_pixels_after"]


def test_min_area_removes_only_isolated_speckle() -> None:
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[2, 2] = 255
    mask[10:22, 10:22] = 255
    params = dict(PASSTHROUGH)
    params["min_area"] = 8
    output = _apply(_to_bgr(mask), params)
    assert output[2, 2, 0] == 0
    assert output[16, 16, 0] == 255
    assert LAST_SHAPE_FILTER_DEBUG["removed_by_min_area"] == 1
    decisions = LAST_SHAPE_FILTER_DEBUG["components"]
    assert any(item["reason"] == "min_area" and not item["kept"] for item in decisions)
    assert any(item["reason"] == "kept" and item["kept"] for item in decisions)


def test_debug_records_per_component_rejection_reason() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    cv2.line(mask, (4, 16), (28, 16), 255, 1)
    params = dict(PASSTHROUGH)
    params["max_aspect_ratio"] = 2.0
    _apply(_to_bgr(mask), params)
    decisions = LAST_SHAPE_FILTER_DEBUG["components"]
    assert len(decisions) == 1
    assert decisions[0]["reason"] == "max_aspect_ratio"
    assert decisions[0]["kept"] is False
    assert "bbox" in decisions[0]
    assert "aspect_ratio" in decisions[0]


def test_aspect_ratio_is_orientation_independent() -> None:
    assert _bbox_aspect_ratio(4, 40) == _bbox_aspect_ratio(40, 4)
    assert _bbox_aspect_ratio(4, 40) == 10.0

    vertical = np.zeros((64, 64, 3), dtype=np.uint8)
    horizontal = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.line(vertical, (32, 8), (32, 56), (255, 255, 255), 1)
    cv2.line(horizontal, (8, 32), (56, 32), (255, 255, 255), 1)

    keep = dict(PASSTHROUGH)
    keep["max_aspect_ratio"] = 100.0
    v_keep = _apply(vertical, keep)
    h_keep = _apply(horizontal, keep)
    assert np.count_nonzero(_fg(v_keep)) == np.count_nonzero(_fg(vertical))
    assert np.count_nonzero(_fg(h_keep)) == np.count_nonzero(_fg(horizontal))

    reject = dict(PASSTHROUGH)
    reject["max_aspect_ratio"] = 5.0
    v_reject = _apply(vertical, reject)
    h_reject = _apply(horizontal, reject)
    assert np.count_nonzero(_fg(v_reject)) == 0
    assert np.count_nonzero(_fg(h_reject)) == 0


def test_branched_vessel_component_is_not_dropped_when_bounds_disabled() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.line(mask, (8, 40), (72, 40), 255, 1)
    cv2.line(mask, (40, 40), (58, 12), 255, 1)
    cv2.line(mask, (40, 40), (62, 68), 255, 1)
    output = _apply(_to_bgr(mask))
    assert np.array_equal(_fg(output), mask > 0)
    assert LAST_SHAPE_FILTER_DEBUG["components_detected"] == 1
    assert LAST_SHAPE_FILTER_DEBUG["components_kept"] == 1


def test_binary_01_and_0255_inputs_match() -> None:
    mask_255 = np.zeros((32, 32), dtype=np.uint8)
    cv2.line(mask_255, (2, 16), (29, 16), 255, 1)
    cv2.circle(mask_255, (16, 8), 4, 255, thickness=-1)
    mask_01 = (mask_255 > 0).astype(np.uint8)
    out_255 = _apply(_to_bgr(mask_255))
    out_01 = _apply(_to_bgr(mask_01))
    assert np.array_equal(_fg(out_255), _fg(out_01))


def test_invert_selects_dark_foreground() -> None:
    image = np.full((24, 24, 3), 255, dtype=np.uint8)
    image[8:16, 8:16] = 0
    params = dict(PASSTHROUGH)
    params["invert"] = True
    params["min_area"] = 1
    output = _apply(image, params)
    assert output[12, 12, 0] == 255
    assert output[0, 0, 0] == 0
