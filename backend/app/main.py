"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import algorithms, images, pipeline

app = FastAPI(
    title="AI Image Processing Lab",
    description=(
        "Phase 1 API for experimental image processing pipelines. "
        "Optimality is determined by quantitative evaluation, not AI alone."
    ),
    version=__version__,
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


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "phase": 1}
