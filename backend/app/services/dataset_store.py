"""Persistent Dataset storage for Stage 2 studies."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.asset_store import AssetStore


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "datasets"


class DatasetStore:
    def __init__(self, root: Path | None = None, assets: AssetStore | None = None) -> None:
        self.root = root or _default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.assets = assets or AssetStore()

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        dataset_id = payload.get("id") or str(uuid.uuid4())
        record = self._normalize(payload)
        record["id"] = dataset_id
        record["created_at"] = payload.get("created_at") or datetime.now(timezone.utc).isoformat()
        path = self._path(dataset_id)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get(dataset_id)

    def list(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append(self._summary(data))
        return items

    def get(self, dataset_id: str) -> dict[str, Any]:
        path = self._path(dataset_id)
        if not path.exists():
            raise KeyError(f"Dataset not found: {dataset_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _normalize(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = dict(payload)
        normalized_items: list[dict[str, Any]] = []
        hash_inputs: list[str] = []
        for raw_item in record.get("items", []):
            item = dict(raw_item)
            item_id = item.get("id") or str(uuid.uuid4())
            image_hash = self.assets.put_base64(item.pop("image_base64"))
            mask_hash = (
                self.assets.put_base64(item.pop("ground_truth_mask_base64"))
                if item.get("ground_truth_mask_base64")
                else None
            )
            normalized = {
                "id": item_id,
                "image_hash": image_hash,
                "ground_truth_mask_hash": mask_hash,
                "ground_truth_boxes": item.get("ground_truth_boxes") or [],
                "group_id": item.get("group_id"),
                "metadata": item.get("metadata") or {},
            }
            normalized_items.append(normalized)
            hash_inputs.append(
                json.dumps(
                    {
                        "image_hash": image_hash,
                        "mask_hash": mask_hash,
                        "ground_truth_boxes": normalized["ground_truth_boxes"],
                        "group_id": normalized["group_id"],
                    },
                    sort_keys=True,
                )
            )
        dataset_hash = hashlib.sha256("|".join(sorted(hash_inputs)).encode("utf-8")).hexdigest()
        group_count = len({item.get("group_id") for item in normalized_items if item.get("group_id")})
        return {
            "name": str(record.get("name") or "Dataset"),
            "description": str(record.get("description") or ""),
            "items": normalized_items,
            "version": str(record.get("version") or "1"),
            "dataset_hash": dataset_hash,
            "annotation_version": str(record.get("annotation_version") or "1"),
            "tags": record.get("tags") or [],
            "group_count": group_count,
            "image_count": len(normalized_items),
        }

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data.get("id"),
            "name": data.get("name"),
            "description": data.get("description", ""),
            "created_at": data.get("created_at"),
            "version": data.get("version", "1"),
            "dataset_hash": data.get("dataset_hash"),
            "annotation_version": data.get("annotation_version", "1"),
            "image_count": len(data.get("items") or []),
            "tags": data.get("tags") or [],
            "group_count": data.get("group_count", 0),
        }

    def _path(self, dataset_id: str) -> Path:
        safe = dataset_id.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.json"
