"""Image upload and metadata endpoints."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.image_io import (
    SUPPORTED_EXTENSIONS,
    decode_image_bytes,
    extract_image_info,
    image_to_preview_base64,
)
from app.schemas.models import ImageInfoSchema, ImageUploadResponse

router = APIRouter(prefix="/images", tags=["images"])

# In-memory store for Phase 1 MVP (replace with persistence in later phases).
_IMAGE_STORE: dict[str, bytes] = {}


@router.post("/upload", response_model=ImageUploadResponse)
async def upload_image(file: UploadFile = File(...)) -> ImageUploadResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        image = decode_image_bytes(data)
        info = extract_image_info(data, image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    image_id = str(uuid.uuid4())
    _IMAGE_STORE[image_id] = data

    # Preview is intentionally downscaled; ``info`` still reflects the original pixels.
    # Full bytes remain in ``_IMAGE_STORE`` for later phases.
    return ImageUploadResponse(
        image_id=image_id,
        info=ImageInfoSchema(**info.to_dict()),
        preview_base64=image_to_preview_base64(image),
    )


@router.get("/{image_id}")
def get_image(image_id: str) -> dict:
    data = _IMAGE_STORE.get(image_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Image not found")
    image = decode_image_bytes(data)
    info = extract_image_info(data, image)
    return {
        "image_id": image_id,
        "info": info.to_dict(),
        "preview_base64": image_to_preview_base64(image),
    }
