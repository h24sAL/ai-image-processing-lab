"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import (
    ai,
    algorithms,
    experiments,
    goals,
    ground_truth,
    images,
    models,
    optimize,
    pipeline,
    plugins,
    vision,
)
from app.core.plugins import load_plugins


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
app.include_router(ai.router, prefix="/api")
app.include_router(plugins.router, prefix="/api")
app.include_router(vision.router, prefix="/api")
app.include_router(ground_truth.router, prefix="/api")
app.include_router(models.router, prefix="/api")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "phase": 4, "lab_features": "common"}
