"""Persistent Run storage for Stage 2."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "runs"


class RunStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or _default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_id = payload.get("id") or str(uuid.uuid4())
        record = dict(payload)
        record["id"] = run_id
        record["created_at"] = payload.get("created_at") or datetime.now(timezone.utc).isoformat()
        path = self._path(run_id)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get(run_id)

    def list(self, *, study_id: str | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = json.loads(path.read_text(encoding="utf-8"))
            if study_id and data.get("study_id") != study_id:
                continue
            items.append(self._summary(data))
        return items

    def get(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        if not path.exists():
            raise KeyError(f"Run not found: {run_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data.get("id"),
            "study_id": data.get("study_id"),
            "created_at": data.get("created_at"),
            "status": data.get("status", "completed"),
            "seed": data.get("seed"),
            "selected_pipeline_label": data.get("selected_pipeline_label", ""),
            "record_count": len(data.get("raw_records") or []),
        }

    def _path(self, run_id: str) -> Path:
        safe = run_id.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.json"
