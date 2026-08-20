"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import (
    ai,
    algorithms,
    datasets,
    experiments,
    goals,
    ground_truth,
    images,
    models,
    optimize,
    pipeline,
    plugins,
    runs,
    studies,
    study_exports,
    study_jobs,
    study_stats,
    system,
    vision,
)
from app.core.access_auth import AccessPasswordMiddleware, auth_required
from app.core.plugins import load_plugins
from app.static_ui import mount_frontend


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_plugins()
    yield


app = FastAPI(
    title="AI Image Processing Lab",
    description=(
        "AI Image Processing Lab API. "
        "Optimality is determined by quantitative evaluation; AI explains results."
    ),
    version=__version__,
    lifespan=lifespan,
)

# Password gate (no-op unless AILAB_ACCESS_PASSWORD is set).
app.add_middleware(AccessPasswordMiddleware)
# CORS outermost so Vite-dev still gets headers on 401 from the password gate.
# Same-origin production UI does not need CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(algorithms.router, prefix="/api")
app.include_router(images.router, prefix="/api")
app.include_router(pipeline.router, prefix="/api")
app.include_router(goals.router, prefix="/api")
app.include_router(optimize.router, prefix="/api")
app.include_router(experiments.router, prefix="/api")
app.include_router(datasets.router, prefix="/api")
app.include_router(studies.router, prefix="/api")
app.include_router(study_jobs.router, prefix="/api")
app.include_router(runs.router, prefix="/api")
app.include_router(study_stats.router, prefix="/api")
app.include_router(study_exports.router, prefix="/api")
app.include_router(ai.router, prefix="/api")
app.include_router(plugins.router, prefix="/api")
app.include_router(vision.router, prefix="/api")
app.include_router(ground_truth.router, prefix="/api")
app.include_router(models.router, prefix="/api")
app.include_router(system.router, prefix="/api")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "phase": 4,
        "lab_features": "common",
        "auth_required": auth_required(),
    }


@app.get("/api/research/dependencies")
def research_dependencies() -> dict:
    """Alias for GET /api/system/research-preflight (research_exact stack)."""
    from app.services.research_preflight import check_research_dependencies

    return check_research_dependencies()


# After API routers: serve frontend/dist (SPA) when present.
mount_frontend(app)
