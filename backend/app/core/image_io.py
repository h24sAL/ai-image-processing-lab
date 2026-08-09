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


def encode_image_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    """Encode BGR/gray image as JPEG. Alpha channels are flattened onto white."""
    to_encode = image
    if image.ndim == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        to_encode = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    ok, buf = cv2.imencode(
        ".jpg",
        to_encode,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 40, 95))],
    )
    if not ok:
        raise ValueError("Failed to encode image as JPEG")
    return buf.tobytes()


def image_to_base64_png(image: np.ndarray) -> str:
    return base64.b64encode(encode_image_png(image)).decode("ascii")


# Cap used for API preview / interactive response payloads (keeps JSON small).
DEFAULT_PREVIEW_MAX_SIDE = 1280
DEFAULT_PREVIEW_JPEG_QUALITY = 85
# Slightly tighter for multi-image pipeline JSON (intermediates + step frames).
DEFAULT_RESPONSE_MAX_SIDE = 1024
DEFAULT_RESPONSE_JPEG_QUALITY = 82


def downscale_image(image: np.ndarray, max_side: int = DEFAULT_PREVIEW_MAX_SIDE) -> np.ndarray:
    """Return image scaled so the longest side is at most ``max_side`` (no-op if smaller)."""
    if max_side <= 0:
        return image
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def image_to_preview_base64(
    image: np.ndarray,
    max_side: int = DEFAULT_PREVIEW_MAX_SIDE,
    jpeg_quality: int = DEFAULT_PREVIEW_JPEG_QUALITY,
) -> str:
    """Downscaled JPEG base64 for UI / interactive lab work (keeps payloads small)."""
    preview = downscale_image(image, max_side=max_side)
    return base64.b64encode(encode_image_jpeg(preview, quality=jpeg_quality)).decode("ascii")


def image_to_response_base64(
    image: np.ndarray,
    max_side: int = DEFAULT_RESPONSE_MAX_SIDE,
    jpeg_quality: int = DEFAULT_RESPONSE_JPEG_QUALITY,
) -> str:
    """JPEG base64 for pipeline/compare API responses.

    Full-resolution PNG intermediates previously produced multi-MB JSON and
    triggered connection resets (WinError 10054 / Vite ECONNRESET) on Windows.
    Evaluation still runs on in-memory full-res arrays before encoding.
    """
    return image_to_preview_base64(image, max_side=max_side, jpeg_quality=jpeg_quality)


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
