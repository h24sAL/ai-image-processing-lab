"""Experiment history endpoints with diff / export / import."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from app.schemas.models import ExperimentCreateRequest, ExperimentSummarySchema
from app.services.experiment_store import ExperimentStore

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get("", response_model=list[ExperimentSummarySchema])
def list_experiments(limit: int = 50) -> list[ExperimentSummarySchema]:
    store = ExperimentStore()
    return [ExperimentSummarySchema(**item) for item in store.list(limit=limit)]


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str) -> dict:
    store = ExperimentStore()
    try:
        return store.get(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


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
