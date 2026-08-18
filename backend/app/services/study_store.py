"""Persistent Study storage for Stage 2."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "studies"


class StudyStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or _default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        study_id = payload.get("id") or str(uuid.uuid4())
        record = dict(payload)
        record["id"] = study_id
        record["created_at"] = payload.get("created_at") or datetime.now(timezone.utc).isoformat()
        record.setdefault("status", "draft")
        path = self._path(study_id)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get(study_id)

    def update(self, study_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        data = self.get(study_id)
        data.update({k: v for k, v in patch.items() if v is not None})
        self._path(study_id).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data

    def list(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append(self._summary(data))
        return items

    def get(self, study_id: str) -> dict[str, Any]:
        path = self._path(study_id)
        if not path.exists():
            raise KeyError(f"Study not found: {study_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data.get("id"),
            "name": data.get("name"),
            "dataset_id": data.get("dataset_id"),
            "goal_id": data.get("goal_id"),
            "strategy": data.get("strategy"),
            "created_at": data.get("created_at"),
            "status": data.get("status", "draft"),
            "tags": data.get("tags") or [],
            "notes": data.get("notes") or "",
            "run_count": len(data.get("run_ids") or []),
        }

    def _path(self, study_id: str) -> Path:
        safe = study_id.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.json"
