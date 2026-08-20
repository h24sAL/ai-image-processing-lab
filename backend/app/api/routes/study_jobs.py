"""Durable Study Job endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.evaluation.errors import ResearchDependencyError
from app.services.study_job_service import StudyJobService
from app.services.study_job_store import StudyJobStore

router = APIRouter(prefix="/studies", tags=["study-jobs"])


class StudyJobCreateRequest(BaseModel):
    """Jobs always run with a single external worker (worker_count fixed at 1)."""

    rerun_from_manifest: str | None = None


class StudyJobResumeRequest(BaseModel):
    expected_config_sha256: str | None = None


@router.post("/{study_id}/jobs")
def create_job(study_id: str, request: StudyJobCreateRequest | None = None) -> dict:
    payload = request or StudyJobCreateRequest()
    try:
        return StudyJobService().create_and_start(
            study_id,
            worker_count=1,
            rerun_from_manifest=payload.rerun_from_manifest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchDependencyError as exc:
        raise HTTPException(status_code=503, detail=exc.to_api_detail()) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{study_id}/jobs")
def list_jobs(study_id: str) -> list[dict]:
    return StudyJobStore().list_for_study(study_id)


@router.get("/{study_id}/jobs/{job_id}")
def get_job(study_id: str, job_id: str) -> dict:
    try:
        job = StudyJobStore().get(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.get("study_id") != study_id:
        raise HTTPException(status_code=404, detail="Job not found for study")
    # Annotate lease health for UI
    job = dict(job)
    job["worker_count"] = 1
    job["concurrency_note"] = "fixed_at_1_for_reproducibility"
    return job


@router.post("/{study_id}/jobs/{job_id}/pause")
def pause_job(study_id: str, job_id: str) -> dict:
    try:
        return StudyJobService().pause(job_id)
    except (KeyError, ValueError) as exc:
        code = 404 if isinstance(exc, KeyError) else 409
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/{study_id}/jobs/{job_id}/resume")
def resume_job(study_id: str, job_id: str, request: StudyJobResumeRequest) -> dict:
    try:
        return StudyJobService().resume(
            job_id, expected_config_sha256=request.expected_config_sha256
        )
    except (KeyError, ValueError) as exc:
        code = 404 if isinstance(exc, KeyError) else 409
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/{study_id}/jobs/{job_id}/cancel")
def cancel_job(study_id: str, job_id: str) -> dict:
    try:
        return StudyJobService().cancel(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{study_id}/jobs/{job_id}/retry-failed")
def retry_failed(study_id: str, job_id: str) -> dict:
    try:
        return StudyJobService().retry_failed(job_id)
    except (KeyError, ValueError) as exc:
        code = 404 if isinstance(exc, KeyError) else 409
        raise HTTPException(status_code=code, detail=str(exc)) from exc
