"""Study run comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.models import StudyComparisonRequest, StudyComparisonResponse
from app.services.run_store import RunStore
from app.services.stats_service import StatsService

router = APIRouter(prefix="/study-stats", tags=["study-stats"])


@router.post("/compare", response_model=StudyComparisonResponse)
def compare_runs(request: StudyComparisonRequest) -> StudyComparisonResponse:
    store = RunStore()
    try:
        left = store.get(request.left_run_id)
        right = store.get(request.right_run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    metrics = request.metrics or sorted(
        set(
            (left.get("raw_records") or [{}])[0].get("evaluation", {}).get("metrics", {}).keys()
        )
    )
    comparisons = StatsService().compare_runs(
        left,
        right,
        metrics=metrics,
        split=request.split,
        test=request.test,
    )
    return StudyComparisonResponse(comparisons=comparisons)
