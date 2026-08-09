"""Content-addressed image asset storage (hash -> PNG file)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from app.core.image_io import base64_to_image, encode_image_png, image_to_base64_png


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "assets"


class AssetStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or _default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    def put_base64(self, image_base64: str) -> str:
        image = base64_to_image(image_base64)
        raw = encode_image_png(image)
        digest = hashlib.sha256(raw).hexdigest()
        path = self.root / f"{digest}.png"
        if not path.exists():
            path.write_bytes(raw)
        return digest

    def put_bytes(self, raw: bytes) -> str:
        digest = hashlib.sha256(raw).hexdigest()
        path = self.root / f"{digest}.png"
        if not path.exists():
            path.write_bytes(raw)
        return digest

    def get_base64(self, digest: str) -> str:
        path = self._path(digest)
        if not path.exists():
            raise KeyError(f"Asset not found: {digest}")
        # Re-encode to keep API format stable
        from app.core.image_io import decode_image_bytes

        image = decode_image_bytes(path.read_bytes())
        return image_to_base64_png(image)

    def exists(self, digest: str) -> bool:
        return self._path(digest).exists()

    def path_for(self, digest: str) -> Path:
        return self._path(digest)

    def _path(self, digest: str) -> Path:
        safe = digest.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.png"
