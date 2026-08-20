"""Morphological operations as first-class pipeline steps."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.artifacts.kinds import ArtifactKind
from app.core.image_utils import ensure_grayscale, ensure_uint8, to_bgr

_OPS = {
    "erode": cv2.MORPH_ERODE,
    "dilate": cv2.MORPH_DILATE,
    "open": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
    "tophat": cv2.MORPH_TOPHAT,
    "blackhat": cv2.MORPH_BLACKHAT,
    "gradient": cv2.MORPH_GRADIENT,
}

_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def _kernel(shape: str, ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(_SHAPES.get(shape, cv2.MORPH_ELLIPSE), (k, k))


def apply_morphology(
    image: np.ndarray,
    *,
    operation: str,
    kernel_size: int,
    shape: str,
    iterations: int,
    grayscale: bool,
) -> np.ndarray:
    op = _OPS.get(operation)
    if op is None:
        raise ValueError(f"Unknown morphology operation: {operation}")
    iters = max(1, int(iterations))
    kernel = _kernel(shape, kernel_size)

    if grayscale or operation in {"tophat", "blackhat"}:
        src = ensure_grayscale(image)
        out = cv2.morphologyEx(src, op, kernel, iterations=iters)
        return to_bgr(ensure_uint8(out))

    channels = cv2.split(to_bgr(image))
    processed = [cv2.morphologyEx(ch, op, kernel, iterations=iters) for ch in channels]
    return cv2.merge(processed)


_COMMON_PARAMS = [
    ParameterDefinition(
        name="kernel_size",
        label="Kernel Size",
        type=ParameterType.INT,
        default=5,
        min=1,
        max=31,
        step=2,
        odd_only=True,
        description="Structuring element size (odd).",
    ),
    ParameterDefinition(
        name="shape",
        label="Shape",
        type=ParameterType.SELECT,
        default="ellipse",
        options=["rect", "ellipse", "cross"],
    ),
    ParameterDefinition(
        name="iterations",
        label="Iterations",
        type=ParameterType.INT,
        default=1,
        min=1,
        max=10,
        step=1,
    ),
    ParameterDefinition(
        name="grayscale",
        label="Force Grayscale",
        type=ParameterType.BOOL,
        default=True,
    ),
]


class _FixedMorphBase(BaseAlgorithm):
    """Shared apply path for fixed morphology ops."""

    operation: str = "open"
    input_types = (
        ArtifactKind.IMAGE_COLOR,
        ArtifactKind.IMAGE_GRAY,
        ArtifactKind.MASK_BINARY,
    )
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = list(_COMMON_PARAMS)

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return apply_morphology(
            image,
            operation=self.operation,
            kernel_size=int(params["kernel_size"]),
            shape=str(params["shape"]),
            iterations=int(params["iterations"]),
            grayscale=bool(params["grayscale"]),
        )


@register_algorithm
class Morphology(BaseAlgorithm):
    id = "morphology"
    name = "Morphology"
    category = "Morphology"
    description = (
        "Morphological ops: erode / dilate / open / close / tophat / blackhat / gradient."
    )
    phase = 4
    tags = ["morphology", "structure"]
    input_types = (
        ArtifactKind.IMAGE_COLOR,
        ArtifactKind.IMAGE_GRAY,
        ArtifactKind.MASK_BINARY,
    )
    output_type = ArtifactKind.IMAGE_COLOR
    types_declared = True
    parameters = [
        ParameterDefinition(
            name="operation",
            label="Operation",
            type=ParameterType.SELECT,
            default="open",
            options=list(_OPS.keys()),
        ),
        *_COMMON_PARAMS,
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return apply_morphology(
            image,
            operation=str(params["operation"]),
            kernel_size=int(params["kernel_size"]),
            shape=str(params["shape"]),
            iterations=int(params["iterations"]),
            grayscale=bool(params["grayscale"]),
        )


@register_algorithm
class MorphErode(_FixedMorphBase):
    id = "morph_erode"
    name = "Erode"
    category = "Morphology"
    description = "Erosion: shrink bright regions / remove small protrusions."
    phase = 4
    tags = ["morphology", "erode"]
    operation = "erode"


@register_algorithm
class MorphDilate(_FixedMorphBase):
    id = "morph_dilate"
    name = "Dilate"
    category = "Morphology"
    description = "Dilation: expand bright regions / fill small gaps."
    phase = 4
    tags = ["morphology", "dilate"]
    operation = "dilate"


@register_algorithm
class MorphOpen(_FixedMorphBase):
    id = "morph_open"
    name = "Opening"
    category = "Morphology"
    description = "Opening (erode→dilate): remove small bright noise."
    phase = 4
    tags = ["morphology", "open"]
    operation = "open"


@register_algorithm
class MorphClose(_FixedMorphBase):
    id = "morph_close"
    name = "Closing"
    category = "Morphology"
    description = "Closing (dilate→erode): fill small dark holes / connect gaps."
    phase = 4
    tags = ["morphology", "close"]
    operation = "close"


@register_algorithm
class MorphTophat(_FixedMorphBase):
    id = "morph_tophat"
    name = "Top-hat"
    category = "Morphology"
    description = "White top-hat: extract small bright structures (useful for vessels/defects)."
    phase = 4
    tags = ["morphology", "tophat"]
    operation = "tophat"


@register_algorithm
class MorphBlackhat(_FixedMorphBase):
    id = "morph_blackhat"
    name = "Black-hat"
    category = "Morphology"
    description = "Black-hat: extract small dark structures on a bright background."
    phase = 4
    tags = ["morphology", "blackhat"]
    operation = "blackhat"


@register_algorithm
class MorphGradient(_FixedMorphBase):
    id = "morph_gradient"
    name = "Morphological Gradient"
    category = "Morphology"
    description = "Morphological gradient: outline-like difference of dilate and erode."
    phase = 4
    tags = ["morphology", "gradient"]
    operation = "gradient"
