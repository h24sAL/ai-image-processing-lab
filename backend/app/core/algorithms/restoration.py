"""Phase 4 restoration: AI-style denoising and super-resolution (classical + optional)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.image_utils import ensure_grayscale, ensure_uint8, to_bgr


@register_algorithm
class NonLocalMeansDenoise(BaseAlgorithm):
    id = "nlm_denoise"
    name = "Non-Local Means Denoise"
    category = "AI Restoration"
    description = "Edge-preserving denoising (OpenCV NLM). Phase 4 AI Denoising baseline."
    phase = 4
    tags = ["denoise", "ai", "restoration"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="h",
            label="Filter Strength (h)",
            type=ParameterType.FLOAT,
            default=10.0,
            min=1.0,
            max=30.0,
            step=0.5,
        ),
        ParameterDefinition(
            name="template_window_size",
            label="Template Window",
            type=ParameterType.SELECT,
            default=7,
            options=[5, 7, 9],
        ),
        ParameterDefinition(
            name="search_window_size",
            label="Search Window",
            type=ParameterType.SELECT,
            default=21,
            options=[15, 21, 31],
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        h = float(params["h"])
        template = int(params["template_window_size"])
        search = int(params["search_window_size"])
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            gray = ensure_grayscale(image)
            out = cv2.fastNlMeansDenoising(gray, None, h, template, search)
            return to_bgr(out)
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, template, search)


@register_algorithm
class SuperResolutionUpscale(BaseAlgorithm):
    id = "super_resolution"
    name = "Super Resolution (Classical)"
    category = "AI Restoration"
    description = (
        "Upscale with high-quality interpolation + optional sharpening. "
        "Replace via plugin/ONNX for deep SR models."
    )
    phase = 4
    tags = ["super-resolution", "ai", "upscale"]
    input_types = (ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="scale",
            label="Scale",
            type=ParameterType.SELECT,
            default=2,
            options=[2, 3, 4],
        ),
        ParameterDefinition(
            name="method",
            label="Method",
            type=ParameterType.SELECT,
            default="lanczos",
            options=["lanczos", "cubic", "area"],
        ),
        ParameterDefinition(
            name="sharpen",
            label="Sharpen",
            type=ParameterType.BOOL,
            default=True,
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        scale = int(params["scale"])
        method = str(params["method"])
        interp = {
            "lanczos": cv2.INTER_LANCZOS4,
            "cubic": cv2.INTER_CUBIC,
            "area": cv2.INTER_AREA,
        }.get(method, cv2.INTER_LANCZOS4)

        h, w = image.shape[:2]
        out = cv2.resize(image, (w * scale, h * scale), interpolation=interp)
        if bool(params["sharpen"]):
            blur = cv2.GaussianBlur(out, (0, 0), 1.0)
            out = cv2.addWeighted(out, 1.4, blur, -0.4, 0)
        return ensure_uint8(out)
