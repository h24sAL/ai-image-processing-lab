"""Dataset CRUD and split preview endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.models import (
    DatasetCreateRequest,
    DatasetDetailSchema,
    DatasetSummarySchema,
    SplitPolicySchema,
    SplitPreviewSchema,
)
from app.services.dataset_store import DatasetStore
from app.services.split_service import SplitService

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get("", response_model=list[DatasetSummarySchema])
def list_datasets() -> list[DatasetSummarySchema]:
    store = DatasetStore()
    return [DatasetSummarySchema(**item) for item in store.list()]


@router.post("", response_model=DatasetDetailSchema)
def create_dataset(request: DatasetCreateRequest) -> DatasetDetailSchema:
    saved = DatasetStore().create(request.model_dump())
    return DatasetDetailSchema(**saved)


@router.post("/import", response_model=DatasetDetailSchema)
async def import_dataset(file: UploadFile = File(...)) -> DatasetDetailSchema:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        payload = json.loads(raw.decode("utf-8"))
        saved = DatasetStore().create(payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Dataset import failed: {exc}") from exc
    return DatasetDetailSchema(**saved)


@router.get("/{dataset_id}", response_model=DatasetDetailSchema)
def get_dataset(dataset_id: str) -> DatasetDetailSchema:
    try:
        data = DatasetStore().get(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DatasetDetailSchema(**data)


@router.post("/{dataset_id}/split-preview", response_model=SplitPreviewSchema)
def preview_dataset_split(dataset_id: str, policy: SplitPolicySchema) -> SplitPreviewSchema:
    try:
        dataset = DatasetStore().get(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    preview = SplitService().preview(dataset, policy.model_dump())
    return SplitPreviewSchema(**preview)
