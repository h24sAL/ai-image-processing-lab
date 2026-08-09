"""Model pack bootstrap endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.services.model_pack import ModelPackService

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/status")
def model_status() -> dict:
    return ModelPackService().status()


@router.post("/bootstrap")
def bootstrap_models() -> dict:
    return ModelPackService().bootstrap()
