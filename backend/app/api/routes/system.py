"""System / research preflight endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.services.research_preflight import check_research_dependencies
from app.services.worker_status import get_worker_status

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/research-preflight")
def research_preflight(
    profile: str = Query(default="research_exact"),
    domain: str = Query(default="detection"),
) -> dict:
    """Check packages required for research_exact / detection evaluation."""
    return check_research_dependencies(profile=profile, domain=domain)


@router.get("/worker-status")
def worker_status() -> dict:
    """Single Study worker liveness from PID file + process command line."""
    return get_worker_status()
