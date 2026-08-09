"""Image encode/decode and metadata extraction."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


SUPPORTED_EXTENSIONS = {".png", ".jpeg", ".jpg", ".bmp", ".webp"}


@dataclass
class ImageInfo:
    width: int
    height: int
    channels: int
    color_space: str
    file_size: int
    bit_depth: int

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "color_space": self.color_space,
            "file_size": self.file_size,
            "bit_depth": self.bit_depth,
        }


def decode_image_bytes(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError("Empty image data")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Failed to decode image. Supported: PNG, JPEG, JPG, BMP, WebP")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def encode_image_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    return buf.tobytes()


def image_to_base64_png(image: np.ndarray) -> str:
    return base64.b64encode(encode_image_png(image)).decode("ascii")


def base64_to_image(data: str) -> np.ndarray:
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return decode_image_bytes(raw)


def extract_image_info(data: bytes, image: np.ndarray | None = None) -> ImageInfo:
    image = image if image is not None else decode_image_bytes(data)
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]

    with Image.open(io.BytesIO(data)) as pil:
        mode = pil.mode
        bit_depth = 8
        if pil.mode in {"I;16", "I;16B", "I;16L"}:
            bit_depth = 16
        elif hasattr(pil, "bits") and pil.bits:
            bit_depth = int(pil.bits)

    color_space = {
        1: "Grayscale",
        3: "BGR",
        4: "BGRA",
    }.get(channels, mode)

    return ImageInfo(
        width=int(width),
        height=int(height),
        channels=int(channels),
        color_space=color_space,
        file_size=len(data),
        bit_depth=bit_depth,
    )
