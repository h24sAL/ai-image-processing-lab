"""Study run export endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.schemas.models import ExportRequestSchema
from app.services.export_service import ExportService
from app.services.run_store import RunStore

router = APIRouter(prefix="/study-exports", tags=["study-exports"])


@router.post("/runs/{run_id}")
def export_run(run_id: str, request: ExportRequestSchema) -> Response:
    try:
        run = RunStore().get(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        payload, media_type = ExportService().export_run(run, request.format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    suffix = request.format.lower()
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="run-{run_id}.{suffix}"'},
    )
