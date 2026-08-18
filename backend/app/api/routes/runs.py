"""Run retrieval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.models import RunDetailSchema, RunSummarySchema
from app.services.run_store import RunStore

router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("", response_model=list[RunSummarySchema])
def list_runs(study_id: str | None = None) -> list[RunSummarySchema]:
    return [RunSummarySchema(**item) for item in RunStore().list(study_id=study_id)]


@router.get("/{run_id}", response_model=RunDetailSchema)
def get_run(run_id: str) -> RunDetailSchema:
    try:
        saved = RunStore().get(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return RunDetailSchema(**saved)
