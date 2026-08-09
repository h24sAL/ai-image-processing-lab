"""Algorithm discovery endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.algorithms import get_registry
from app.schemas.models import AlgorithmSchema

router = APIRouter(prefix="/algorithms", tags=["algorithms"])


@router.get("", response_model=list[AlgorithmSchema])
def list_algorithms() -> list[AlgorithmSchema]:
    registry = get_registry()
    return [AlgorithmSchema(**algo.to_metadata()) for algo in registry.list_all()]


@router.get("/grouped")
def list_algorithms_grouped() -> dict[str, list[dict]]:
    registry = get_registry()
    grouped = registry.list_by_category()
    return {
        category: [algo.to_metadata() for algo in algos]
        for category, algos in grouped.items()
    }
