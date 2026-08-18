"""Study CRUD and execution endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.models import (
    RunDetailSchema,
    StudyCreateRequest,
    StudyDetailSchema,
    StudyPatchRequest,
    StudyRunRequestSchema,
    StudySummarySchema,
)
from app.services.study_execution_service import StudyExecutionService
from app.services.study_store import StudyStore

router = APIRouter(prefix="/studies", tags=["studies"])


@router.get("", response_model=list[StudySummarySchema])
def list_studies() -> list[StudySummarySchema]:
    return [StudySummarySchema(**item) for item in StudyStore().list()]


@router.post("", response_model=StudyDetailSchema)
def create_study(request: StudyCreateRequest) -> StudyDetailSchema:
    saved = StudyStore().create({**request.model_dump(), "run_ids": []})
    return StudyDetailSchema(**saved)


@router.get("/{study_id}", response_model=StudyDetailSchema)
def get_study(study_id: str) -> StudyDetailSchema:
    try:
        saved = StudyStore().get(study_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StudyDetailSchema(**saved)


@router.patch("/{study_id}", response_model=StudyDetailSchema)
def patch_study(study_id: str, request: StudyPatchRequest) -> StudyDetailSchema:
    try:
        saved = StudyStore().update(study_id, request.model_dump(exclude_unset=True))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StudyDetailSchema(**saved)


@router.post("/{study_id}/run", response_model=list[RunDetailSchema])
def execute_study(study_id: str, request: StudyRunRequestSchema) -> list[RunDetailSchema]:
    try:
        runs = StudyExecutionService().execute_study(
            study_id,
            rerun_from_manifest=request.rerun_from_manifest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return [RunDetailSchema(**run) for run in runs]
