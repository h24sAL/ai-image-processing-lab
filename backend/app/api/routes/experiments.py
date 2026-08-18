"""Experiment history endpoints with diff / export / import / dashboard / report."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

from app.schemas.models import (
    ExperimentCreateRequest,
    ExperimentPatchRequest,
    ExperimentSummarySchema,
)
from app.services.experiment_store import ExperimentStore
from app.services.report import experiment_report_html

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get("", response_model=list[ExperimentSummarySchema])
def list_experiments(
    limit: int = 50,
    tag: str | None = None,
    goal_id: str | None = None,
    q: str | None = None,
) -> list[ExperimentSummarySchema]:
    store = ExperimentStore()
    return [
        ExperimentSummarySchema(**item)
        for item in store.list(limit=limit, tag=tag, goal_id=goal_id, q=q)
    ]


@router.get("/dashboard")
def experiment_dashboard(limit: int = 200) -> dict:
    store = ExperimentStore()
    return store.dashboard(limit=limit)


@router.post("/import")
async def import_experiment(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    store = ExperimentStore()
    try:
        saved = store.import_zip(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Import failed: {exc}") from exc
    return {"id": saved["id"], "summary": store._summary(saved)}


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str) -> dict:
    store = ExperimentStore()
    try:
        return store.get(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{experiment_id}/report", response_class=HTMLResponse)
def experiment_report(experiment_id: str) -> HTMLResponse:
    store = ExperimentStore()
    try:
        data = store.get(experiment_id, hydrate=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return HTMLResponse(content=experiment_report_html(data))


@router.patch("/{experiment_id}", response_model=ExperimentSummarySchema)
def patch_experiment(
    experiment_id: str, request: ExperimentPatchRequest
) -> ExperimentSummarySchema:
    store = ExperimentStore()
    patch = request.model_dump(exclude_unset=True)
    try:
        saved = store.update(experiment_id, patch)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExperimentSummarySchema(**store._summary(saved))


@router.post("", response_model=ExperimentSummarySchema)
def create_experiment(request: ExperimentCreateRequest) -> ExperimentSummarySchema:
    store = ExperimentStore()
    best_score = None
    if request.best_by_weighted_score:
        best = next(
            (c for c in request.candidates if c.name == request.best_by_weighted_score),
            None,
        )
        best_score = best.weighted_score if best else None

    saved = store.create(
        {
            "name": request.name,
            "goal_id": request.goal_id,
            "strategy": request.strategy,
            "weights": request.weights,
            "image_base64": request.image_base64,
            "candidates": [c.model_dump() for c in request.candidates],
            "pareto_front": request.pareto_front,
            "best_by_weighted_score": request.best_by_weighted_score,
            "best_weighted_score": best_score,
            "notes": request.notes,
            "tags": request.tags,
            "goal_schema_version": 2,
            "metric_schema_version": 2,
            "experiment_schema_version": 2,
        }
    )
    return ExperimentSummarySchema(**store._summary(saved))


@router.delete("/{experiment_id}")
def delete_experiment(experiment_id: str) -> dict:
    store = ExperimentStore()
    try:
        store.delete(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": experiment_id}


@router.get("/{left_id}/diff/{right_id}")
def diff_experiments(left_id: str, right_id: str) -> dict:
    store = ExperimentStore()
    try:
        return store.diff(left_id, right_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{experiment_id}/export")
def export_experiment(experiment_id: str) -> Response:
    store = ExperimentStore()
    try:
        raw = store.export_zip(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=raw,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="experiment-{experiment_id}.zip"'
        },
    )
