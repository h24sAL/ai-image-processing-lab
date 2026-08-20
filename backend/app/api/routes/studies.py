"""Study CRUD and execution endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.evaluation.errors import ResearchDependencyError
from app.core.study_lifecycle import SEALED_IMMUTABLE_FIELDS, assert_config_mutable, is_sealed
from app.core.study_profiles import resolve_study_profile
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
        existing = StudyStore().get(study_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    payload = request.model_dump(exclude_unset=True)
    if is_sealed(existing):
        try:
            assert_config_mutable(existing, payload.keys())
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        forbidden = SEALED_IMMUTABLE_FIELDS.intersection(payload.keys())
        if forbidden:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Study is SEALED: cannot change "
                    f"{sorted(forbidden)}. Create a new Study version to retest."
                ),
            )
        if payload.get("status") in {"searching", "DRAFT", "draft"}:
            raise HTTPException(
                status_code=409,
                detail="Cannot restart search after Study is SEALED.",
            )

    try:
        saved = StudyStore().update(study_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StudyDetailSchema(**saved)


@router.post("/{study_id}/new-version", response_model=StudyDetailSchema)
def new_study_version(study_id: str) -> StudyDetailSchema:
    try:
        saved = StudyExecutionService().create_new_version(study_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StudyDetailSchema(**saved)


@router.post("/{study_id}/run", response_model=list[RunDetailSchema])
def execute_study(study_id: str, request: StudyRunRequestSchema) -> list[RunDetailSchema]:
    try:
        study = StudyStore().get(study_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if request.force_research_from_test:
        raise HTTPException(
            status_code=409,
            detail="Re-search using test-split results is forbidden.",
        )

    profile = resolve_study_profile(study)
    profile_id = str(profile.get("id") or study.get("profile") or "research_exact")
    if profile_id == "research_exact":
        if request.rerun_from_manifest:
            raise HTTPException(
                status_code=409,
                detail=(
                    "research_exact sync manifest verification is disabled. "
                    f"Enqueue instead: POST /api/studies/{study_id}/jobs "
                    f'{{"rerun_from_manifest": "{request.rerun_from_manifest}"}} '
                    "and run python -m app.workers.study_worker."
                ),
            )
        raise HTTPException(
            status_code=409,
            detail=(
                "research_exact sync run is disabled. "
                f"Enqueue a Study Job: POST /api/studies/{study_id}/jobs "
                "and run python -m app.workers.study_worker "
                "(or .\\start-worker.ps1)."
            ),
        )

    if is_sealed(study) and study.get("test_evaluated") and not request.rerun_from_manifest:
        raise HTTPException(
            status_code=409,
            detail=(
                "Study already TEST_EVALUATED/SEALED. "
                "Use rerun_from_manifest for verification, or POST .../new-version."
            ),
        )

    try:
        runs = StudyExecutionService().execute_study(
            study_id,
            rerun_from_manifest=request.rerun_from_manifest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchDependencyError as exc:
        raise HTTPException(status_code=503, detail=exc.to_api_detail()) from exc
    except ValueError as exc:
        status = 409 if ("SEALED" in str(exc) or "TEST_EVALUATED" in str(exc)) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    return [RunDetailSchema(**run) for run in runs]
