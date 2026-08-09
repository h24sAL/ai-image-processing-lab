from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sample_bgr() -> np.ndarray:
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    # Add salt-and-pepper noise for median filter scenarios
    coords = rng.integers(0, 64, size=(40, 2))
    for y, x in coords:
        image[y, x] = 255 if rng.random() > 0.5 else 0
    return image


@pytest.fixture
def sample_gray() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
