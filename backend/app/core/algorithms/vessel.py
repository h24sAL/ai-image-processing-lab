"""Vessel / tubular structure enhancement (Frangi + helpers)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import register_algorithm
from app.core.image_utils import ensure_grayscale, ensure_uint8, to_bgr


@register_algorithm
class FrangiVessel(BaseAlgorithm):
    """Frangi vesselness filter for tubular structure enhancement."""

    id = "frangi_vessel"
    name = "Frangi Vesselness"
    category = "Vessel / Medical"
    description = (
        "Enhance vessel-like (tubular) structures with the Frangi filter "
        "(scikit-image). Typical use: retinal / angiography preprocessing."
    )
    phase = 4
    tags = ["vessel", "frangi", "medical"]
    parameters = [
        ParameterDefinition(
            name="scale_min",
            label="Scale Min",
            type=ParameterType.FLOAT,
            default=1.0,
            min=0.5,
            max=8.0,
            step=0.5,
            description="Smallest Gaussian scale (vessel thickness).",
        ),
        ParameterDefinition(
            name="scale_max",
            label="Scale Max",
            type=ParameterType.FLOAT,
            default=4.0,
            min=1.0,
            max=16.0,
            step=0.5,
            description="Largest Gaussian scale.",
        ),
        ParameterDefinition(
            name="scale_step",
            label="Scale Step",
            type=ParameterType.FLOAT,
            default=1.0,
            min=0.5,
            max=4.0,
            step=0.5,
        ),
        ParameterDefinition(
            name="beta",
            label="Beta",
            type=ParameterType.FLOAT,
            default=0.5,
            min=0.1,
            max=2.0,
            step=0.1,
            description="Blobness sensitivity.",
        ),
        ParameterDefinition(
            name="gamma",
            label="Gamma",
            type=ParameterType.FLOAT,
            default=15.0,
            min=1.0,
            max=50.0,
            step=1.0,
            description="Structureness sensitivity.",
        ),
        ParameterDefinition(
            name="invert",
            label="Invert (dark vessels)",
            type=ParameterType.BOOL,
            default=True,
            description="True when vessels are darker than background (common in fundus).",
        ),
        ParameterDefinition(
            name="channel",
            label="Channel",
            type=ParameterType.SELECT,
            default="green",
            options=["gray", "green", "red", "blue"],
            description="Fundus vessels are often clearest in the green channel.",
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        from skimage.filters import frangi

        scale_min = float(params["scale_min"])
        scale_max = float(params["scale_max"])
        scale_step = float(params["scale_step"])
        if scale_max < scale_min:
            scale_min, scale_max = scale_max, scale_min
        sigmas = np.arange(scale_min, scale_max + 1e-6, scale_step)
        if len(sigmas) == 0:
            sigmas = np.array([scale_min])

        gray = self._select_channel(image, str(params["channel"]))
        if bool(params["invert"]):
            gray = cv2.bitwise_not(gray)

        # Frangi expects float image; black=background after invert for dark vessels.
        img = gray.astype(np.float64) / 255.0
        vessel = frangi(
            img,
            sigmas=sigmas,
            beta=float(params["beta"]),
            gamma=float(params["gamma"]),
            black_ridges=False,
        )
        vessel = vessel.astype(np.float64)
        vmax = float(vessel.max()) if vessel.size else 0.0
        if vmax > 1e-12:
            vessel = vessel / vmax
        out = ensure_uint8(vessel)
        return to_bgr(out)

    @staticmethod
    def _select_channel(image: np.ndarray, channel: str) -> np.ndarray:
        if channel == "gray" or image.ndim == 2:
            return ensure_grayscale(image)
        bgr = to_bgr(image)
        b, g, r = cv2.split(bgr)
        if channel == "green":
            return g
        if channel == "red":
            return r
        if channel == "blue":
            return b
        return ensure_grayscale(bgr)


@register_algorithm
class VesselEnhance(BaseAlgorithm):
    """Classical vessel enhance: CLAHE-like prep is external; here Top-hat path helper."""

    id = "vessel_enhance"
    name = "Vessel Enhance (Top-hat)"
    category = "Vessel / Medical"
    description = (
        "Lightweight vessel enhance: optional invert + morphological top-hat + normalize. "
        "Pair with CLAHE before and Otsu/Canny after."
    )
    phase = 4
    tags = ["vessel", "tophat", "medical"]
    parameters = [
        ParameterDefinition(
            name="kernel_size",
            label="Kernel Size",
            type=ParameterType.INT,
            default=15,
            min=3,
            max=51,
            step=2,
            odd_only=True,
        ),
        ParameterDefinition(
            name="shape",
            label="Shape",
            type=ParameterType.SELECT,
            default="ellipse",
            options=["rect", "ellipse", "cross"],
        ),
        ParameterDefinition(
            name="invert",
            label="Invert (dark vessels)",
            type=ParameterType.BOOL,
            default=True,
        ),
        ParameterDefinition(
            name="channel",
            label="Channel",
            type=ParameterType.SELECT,
            default="green",
            options=["gray", "green", "red", "blue"],
        ),
    ]

    def apply(self, image: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        channel = str(params["channel"])
        if channel == "green" and image.ndim == 3 and image.shape[2] >= 3:
            gray = to_bgr(image)[:, :, 1]
        elif channel == "red" and image.ndim == 3 and image.shape[2] >= 3:
            gray = to_bgr(image)[:, :, 2]
        elif channel == "blue" and image.ndim == 3 and image.shape[2] >= 3:
            gray = to_bgr(image)[:, :, 0]
        else:
            gray = ensure_grayscale(image)

        if bool(params["invert"]):
            gray = cv2.bitwise_not(gray)

        k = int(params["kernel_size"])
        if k % 2 == 0:
            k += 1
        shape_map = {
            "rect": cv2.MORPH_RECT,
            "ellipse": cv2.MORPH_ELLIPSE,
            "cross": cv2.MORPH_CROSS,
        }
        kernel = cv2.getStructuringElement(
            shape_map.get(str(params["shape"]), cv2.MORPH_ELLIPSE), (k, k)
        )
        enhanced = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        if enhanced.max() > 0:
            enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        return to_bgr(ensure_uint8(enhanced))
