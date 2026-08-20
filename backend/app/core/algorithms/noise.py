"""Noise reduction algorithms (Phase 1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind


@register_algorithm
class GaussianFilter(BaseAlgorithm):
    id = "gaussian"
    name = "Gaussian Filter"
    category = "Noise Reduction"
    description = "Smooth image using a Gaussian kernel."
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="kernel_size",
            label="Kernel Size",
            type=ParameterType.SELECT,
            default=5,
            options=[3, 5, 7, 9],
            description="Odd kernel size",
        ),
        ParameterDefinition(
            name="sigma_x",
            label="Sigma X",
            type=ParameterType.FLOAT,
            default=0.0,
            min=0.0,
            max=10.0,
            step=0.1,
            description="0 means computed from kernel size",
        ),
        ParameterDefinition(
            name="sigma_y",
            label="Sigma Y",
            type=ParameterType.FLOAT,
            default=0.0,
            min=0.0,
            max=10.0,
            step=0.1,
            description="0 means equal to Sigma X",
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        k = int(params["kernel_size"])
        return cv2.GaussianBlur(
            image,
            (k, k),
            float(params["sigma_x"]),
            sigmaY=float(params["sigma_y"]),
        )


@register_algorithm
class MedianFilter(BaseAlgorithm):
    id = "median"
    name = "Median Filter"
    category = "Noise Reduction"
    description = "Remove salt-and-pepper noise with a median filter."
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="kernel_size",
            label="Kernel Size",
            type=ParameterType.SELECT,
            default=5,
            options=[3, 5, 7, 9],
            description="Odd kernel size",
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return cv2.medianBlur(image, int(params["kernel_size"]))


@register_algorithm
class BilateralFilter(BaseAlgorithm):
    id = "bilateral"
    name = "Bilateral Filter"
    category = "Noise Reduction"
    description = "Edge-preserving noise reduction."
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="diameter",
            label="Diameter",
            type=ParameterType.INT,
            default=9,
            min=1,
            max=25,
            step=1,
        ),
        ParameterDefinition(
            name="sigma_color",
            label="Sigma Color",
            type=ParameterType.FLOAT,
            default=75.0,
            min=1.0,
            max=250.0,
            step=1.0,
        ),
        ParameterDefinition(
            name="sigma_space",
            label="Sigma Space",
            type=ParameterType.FLOAT,
            default=75.0,
            min=1.0,
            max=250.0,
            step=1.0,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return cv2.bilateralFilter(
            image,
            int(params["diameter"]),
            float(params["sigma_color"]),
            float(params["sigma_space"]),
        )
