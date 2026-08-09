"""Persist experiments with content-addressed assets (not inline base64)."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.asset_store import AssetStore


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "experiments"


class ExperimentStore:
    """JSON experiment history with hashed image assets."""

    def __init__(self, root: Path | None = None, assets: AssetStore | None = None) -> None:
        self.root = root or _default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.assets = assets or AssetStore()

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        experiment_id = payload.get("id") or str(uuid.uuid4())
        record = self._normalize_for_storage(payload)
        record["id"] = experiment_id
        record["created_at"] = payload.get("created_at") or datetime.now(timezone.utc).isoformat()
        path = self._path(experiment_id)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get(experiment_id, hydrate=True)

    def list(self, *, limit: int = 50) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items.append(self._summary(data))
            if len(items) >= limit:
                break
        return items

    def get(self, experiment_id: str, *, hydrate: bool = True) -> dict[str, Any]:
        path = self._path(experiment_id)
        if not path.exists():
            raise KeyError(f"Experiment not found: {experiment_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if hydrate:
            return self._hydrate(data)
        return data

    def delete(self, experiment_id: str) -> None:
        path = self._path(experiment_id)
        if not path.exists():
            raise KeyError(f"Experiment not found: {experiment_id}")
        path.unlink()

    def diff(self, left_id: str, right_id: str) -> dict[str, Any]:
        left = self.get(left_id, hydrate=False)
        right = self.get(right_id, hydrate=False)
        left_metrics = self._best_metrics(left)
        right_metrics = self._best_metrics(right)
        keys = sorted(set(left_metrics) | set(right_metrics))
        metric_delta = {
            key: {
                "left": left_metrics.get(key),
                "right": right_metrics.get(key),
                "delta": (
                    None
                    if left_metrics.get(key) is None or right_metrics.get(key) is None
                    else float(right_metrics[key]) - float(left_metrics[key])
                ),
            }
            for key in keys
        }
        return {
            "left": self._summary(left),
            "right": self._summary(right),
            "score_delta": {
                "left": left.get("best_weighted_score"),
                "right": right.get("best_weighted_score"),
                "delta": (
                    None
                    if left.get("best_weighted_score") is None
                    or right.get("best_weighted_score") is None
                    else float(right["best_weighted_score"]) - float(left["best_weighted_score"])
                ),
            },
            "metric_delta": metric_delta,
            "same_goal": left.get("goal_id") == right.get("goal_id"),
            "same_input_image": left.get("image_hash") == right.get("image_hash"),
        }

    def export_zip(self, experiment_id: str) -> bytes:
        data = self.get(experiment_id, hydrate=False)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("experiment.json", json.dumps(data, ensure_ascii=False, indent=2))
            hashes = set()
            if data.get("image_hash"):
                hashes.add(data["image_hash"])
            for cand in data.get("candidates", []):
                if cand.get("output_hash"):
                    hashes.add(cand["output_hash"])
            for digest in sorted(hashes):
                path = self.assets.path_for(digest)
                if path.exists():
                    zf.write(path, arcname=f"assets/{digest}.png")
        return buf.getvalue()

    def import_zip(self, raw: bytes) -> dict[str, Any]:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            experiment_raw = zf.read("experiment.json")
            data = json.loads(experiment_raw.decode("utf-8"))
            for name in zf.namelist():
                if name.startswith("assets/") and name.endswith(".png"):
                    digest = Path(name).stem
                    self.assets.put_bytes(zf.read(name))
                    # ensure filename hash consistency if mismatched
                    _ = digest
        data.pop("id", None)
        return self.create(data)

    def _normalize_for_storage(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = dict(payload)
        if record.get("image_base64") and not record.get("image_hash"):
            record["image_hash"] = self.assets.put_base64(record["image_base64"])
        record.pop("image_base64", None)

        normalized_candidates = []
        for cand in record.get("candidates", []):
            item = dict(cand)
            if item.get("output_base64") and not item.get("output_hash"):
                item["output_hash"] = self.assets.put_base64(item["output_base64"])
            item.pop("output_base64", None)
            # Drop bulky per-step previews if present
            steps = []
            for step in item.get("steps", []):
                s = dict(step)
                s.pop("image_base64", None)
                steps.append(s)
            item["steps"] = steps
            normalized_candidates.append(item)
        record["candidates"] = normalized_candidates
        return record

    def _hydrate(self, data: dict[str, Any]) -> dict[str, Any]:
        out = dict(data)
        if out.get("image_hash") and not out.get("image_base64"):
            try:
                out["image_base64"] = self.assets.get_base64(out["image_hash"])
            except KeyError:
                out["image_base64"] = None
        hydrated = []
        for cand in out.get("candidates", []):
            item = dict(cand)
            if item.get("output_hash") and not item.get("output_base64"):
                try:
                    item["output_base64"] = self.assets.get_base64(item["output_hash"])
                except KeyError:
                    item["output_base64"] = None
            hydrated.append(item)
        out["candidates"] = hydrated
        return out

    def _path(self, experiment_id: str) -> Path:
        safe = experiment_id.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.json"

    @staticmethod
    def _best_metrics(data: dict[str, Any]) -> dict[str, float]:
        best_name = data.get("best_by_weighted_score")
        for cand in data.get("candidates", []):
            if cand.get("name") == best_name:
                metrics = (cand.get("evaluation") or {}).get("metrics") or {}
                return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if data.get("candidates"):
            metrics = (data["candidates"][0].get("evaluation") or {}).get("metrics") or {}
            return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        return {}

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data.get("id"),
            "name": data.get("name"),
            "goal_id": data.get("goal_id"),
            "strategy": data.get("strategy"),
            "created_at": data.get("created_at"),
            "best_by_weighted_score": data.get("best_by_weighted_score"),
            "best_weighted_score": data.get("best_weighted_score"),
            "candidate_count": len(data.get("candidates", [])),
            "pareto_front": data.get("pareto_front", []),
            "image_hash": data.get("image_hash"),
        }
