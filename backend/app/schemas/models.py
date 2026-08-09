"""Pydantic models for API request/response."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ParameterDefinitionSchema(BaseModel):
    name: str
    label: str
    type: str
    default: Any
    description: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[Any] | None = None
    odd_only: bool = False


class AlgorithmSchema(BaseModel):
    id: str
    name: str
    category: str
    description: str
    parameters: list[ParameterDefinitionSchema]


class ImageInfoSchema(BaseModel):
    width: int
    height: int
    channels: int
    color_space: str
    file_size: int
    bit_depth: int


class ImageUploadResponse(BaseModel):
    image_id: str
    info: ImageInfoSchema
    preview_base64: str


class PipelineStepSchema(BaseModel):
    step_id: str | None = None
    algorithm_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class PipelineRunRequest(BaseModel):
    image_base64: str
    steps: list[PipelineStepSchema]
    keep_intermediates: bool = True
    evaluate: bool = True


class StepResultSchema(BaseModel):
    step_id: str | None = None
    algorithm_id: str
    parameters: dict[str, Any]
    enabled: bool
    elapsed_ms: float
    image_base64: str | None = None
    error: str | None = None


class EvaluationSchema(BaseModel):
    metrics: dict[str, float]
    notes: list[str] = Field(default_factory=list)


class PipelineRunResponse(BaseModel):
    output_base64: str
    total_elapsed_ms: float
    steps: list[StepResultSchema]
    intermediate_base64: list[str] = Field(default_factory=list)
    evaluation: EvaluationSchema | None = None


class CandidatePipelineSchema(BaseModel):
    name: str
    steps: list[PipelineStepSchema]


class CompareRequest(BaseModel):
    image_base64: str
    candidates: list[CandidatePipelineSchema]


class CandidateResultSchema(BaseModel):
    name: str
    output_base64: str
    total_elapsed_ms: float
    steps: list[StepResultSchema]
    evaluation: EvaluationSchema


class CompareResponse(BaseModel):
    original_base64: str
    candidates: list[CandidateResultSchema]


class ErrorResponse(BaseModel):
    detail: str
