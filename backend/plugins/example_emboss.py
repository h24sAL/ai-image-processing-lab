"""Example plugin algorithm.

Drop additional *.py files into this directory and call POST /api/plugins/reload
(or restart the server) to register them.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm


@register_algorithm
class EmbossFilter(BaseAlgorithm):
    id = "plugin_emboss"
    name = "Emboss (Plugin)"
    category = "Plugin"
    description = "Example user plugin: emboss convolution."
    phase = 4
    source = "plugin"
    tags = ["plugin", "example"]
    parameters = [
        ParameterDefinition(
            name="strength",
            label="Strength",
            type=ParameterType.FLOAT,
            default=1.0,
            min=0.1,
            max=3.0,
            step=0.1,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        strength = float(params["strength"])
        kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32) * strength
        out = cv2.filter2D(image, -1, kernel)
        return np.clip(out, 0, 255).astype(np.uint8)
