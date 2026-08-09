"""Goal catalog endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.optimization.goals import get_goal, list_goals

router = APIRouter(prefix="/goals", tags=["goals"])


@router.get("")
def get_goals() -> list[dict]:
    return [goal.to_dict() for goal in list_goals()]


@router.get("/{goal_id}")
def get_goal_detail(goal_id: str) -> dict:
    try:
        return get_goal(goal_id).to_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
