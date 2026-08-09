"""Extract quantitative image features for analysis / recommendation context."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from app.core.image_utils import ensure_grayscale


Level = str  # "Low" | "Medium" | "High"


@dataclass
class ImageFeatures:
    width: int
    height: int
    channels: int
    resolution_mp: float
    brightness: float
    contrast: float
    sharpness: float
    noise_estimate: float
    edge_density: float
    saturation: float
    texture_energy: float
    histogram_entropy: float
    brightness_level: Level
    contrast_level: Level
    sharpness_level: Level
    noise_level: Level
    edge_density_level: Level

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def levels_summary(self) -> dict[str, Level]:
        return {
            "noise": self.noise_level,
            "contrast": self.contrast_level,
            "sharpness": self.sharpness_level,
            "edge_density": self.edge_density_level,
            "brightness": self.brightness_level,
        }


class ImageFeatureAnalyzer:
    """Compute no-reference quantitative descriptors from an image."""

    def analyze(self, image: np.ndarray) -> ImageFeatures:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")

        gray = ensure_grayscale(image)
        height, width = gray.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]

        brightness = float(np.mean(gray))
        contrast = float(np.std(gray.astype(np.float64)))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        noise_estimate = self._noise_estimate(gray)
        edge_density = self._edge_density(gray)
        saturation = self._saturation(image)
        texture_energy = self._texture_energy(gray)
        histogram_entropy = self._histogram_entropy(gray)

        return ImageFeatures(
            width=int(width),
            height=int(height),
            channels=int(channels),
            resolution_mp=float(width * height / 1_000_000.0),
            brightness=brightness,
            contrast=contrast,
            sharpness=sharpness,
            noise_estimate=noise_estimate,
            edge_density=edge_density,
            saturation=saturation,
            texture_energy=texture_energy,
            histogram_entropy=histogram_entropy,
            brightness_level=self._level(brightness, 60, 160),
            contrast_level=self._level(contrast, 25, 55),
            sharpness_level=self._level(sharpness, 50, 250),
            noise_level=self._level(noise_estimate, 8, 20),
            edge_density_level=self._level(edge_density, 0.03, 0.12),
        )

    @staticmethod
    def _noise_estimate(gray: np.ndarray) -> float:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        residual = gray.astype(np.float64) - blurred.astype(np.float64)
        return float(np.std(residual))

    @staticmethod
    def _edge_density(gray: np.ndarray) -> float:
        edges = cv2.Canny(gray, 50, 150)
        return float(np.count_nonzero(edges) / edges.size)

    @staticmethod
    def _saturation(image: np.ndarray) -> float:
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            return 0.0
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 1]))

    @staticmethod
    def _texture_energy(gray: np.ndarray) -> float:
        # Simple gradient magnitude energy as texture proxy.
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return float(np.mean(mag))

    @staticmethod
    def _histogram_entropy(gray: np.ndarray) -> float:
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        prob = hist / max(hist.sum(), 1.0)
        prob = prob[prob > 0]
        return float(-np.sum(prob * np.log2(prob)))

    @staticmethod
    def _level(value: float, low: float, high: float) -> Level:
        if value < low:
            return "Low"
        if value > high:
            return "High"
        return "Medium"
