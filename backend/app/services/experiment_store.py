"""Persist experiments with content-addressed assets (not inline base64)."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from collections import defaultdict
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
        record["tags"] = self._normalize_tags(record.get("tags"))
        record["notes"] = record.get("notes") or record.get("memo") or ""
        path = self._path(experiment_id)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get(experiment_id, hydrate=True)

    def update(self, experiment_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        data = self.get(experiment_id, hydrate=False)
        allowed = {"name", "tags", "notes", "memo"}
        for key, value in patch.items():
            if key not in allowed:
                continue
            if key == "tags":
                data["tags"] = self._normalize_tags(value)
            elif key == "memo":
                data["notes"] = value or ""
            else:
                data[key] = value
        path = self._path(experiment_id)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get(experiment_id, hydrate=True)

    def list(
        self,
        *,
        limit: int = 50,
        tag: str | None = None,
        goal_id: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        tag_l = tag.lower().strip() if tag else None
        goal_l = goal_id.lower().strip() if goal_id else None
        query = q.lower().strip() if q else None
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            tags = self._normalize_tags(data.get("tags"))
            if tag_l and tag_l not in {t.lower() for t in tags}:
                continue
            if goal_l and str(data.get("goal_id") or "").lower() != goal_l:
                continue
            if query:
                hay = " ".join(
                    [
                        str(data.get("name") or ""),
                        str(data.get("notes") or ""),
                        str(data.get("goal_id") or ""),
                        str(data.get("strategy") or ""),
                        " ".join(tags),
                    ]
                ).lower()
                if query not in hay:
                    continue
            items.append(self._summary(data))
            if len(items) >= limit:
                break
        return items

    def dashboard(self, *, limit: int = 200) -> dict[str, Any]:
        raw_items: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            raw_items.append(data)
            if len(raw_items) >= limit:
                break

        score_over_time = []
        by_goal: dict[str, list[float]] = defaultdict(list)
        by_tag: dict[str, list[float]] = defaultdict(list)
        by_strategy: dict[str, list[float]] = defaultdict(list)
        param_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for data in reversed(raw_items):  # chronological
            score = data.get("best_weighted_score")
            if isinstance(score, (int, float)):
                score_over_time.append(
                    {
                        "id": data.get("id"),
                        "name": data.get("name"),
                        "created_at": data.get("created_at"),
                        "goal_id": data.get("goal_id"),
                        "strategy": data.get("strategy"),
                        "score": float(score),
                        "tags": self._normalize_tags(data.get("tags")),
                    }
                )
                by_goal[str(data.get("goal_id") or "unknown")].append(float(score))
                by_strategy[str(data.get("strategy") or "unknown")].append(float(score))
                for tag in self._normalize_tags(data.get("tags")):
                    by_tag[tag].append(float(score))

            for cand in data.get("candidates") or []:
                cscore = cand.get("weighted_score")
                if not isinstance(cscore, (int, float)):
                    continue
                for step in cand.get("steps") or []:
                    algo = step.get("algorithm_id") or "step"
                    for pkey, pval in (step.get("parameters") or {}).items():
                        key = f"{algo}.{pkey}"
                        param_buckets[key][str(pval)].append(float(cscore))

        def _agg(mapping: dict[str, list[float]]) -> list[dict[str, Any]]:
            out = []
            for key, values in mapping.items():
                out.append(
                    {
                        "key": key,
                        "count": len(values),
                        "mean_score": sum(values) / len(values),
                        "max_score": max(values),
                    }
                )
            out.sort(key=lambda x: x["mean_score"], reverse=True)
            return out

        sensitivity = []
        for param, buckets in param_buckets.items():
            if len(buckets) < 2:
                continue
            stats = []
            for value, scores in buckets.items():
                stats.append(
                    {
                        "value": value,
                        "count": len(scores),
                        "mean_score": sum(scores) / len(scores),
                    }
                )
            stats.sort(key=lambda x: x["mean_score"], reverse=True)
            spread = stats[0]["mean_score"] - stats[-1]["mean_score"]
            sensitivity.append(
                {
                    "parameter": param,
                    "spread": spread,
                    "values": stats[:8],
                }
            )
        sensitivity.sort(key=lambda x: x["spread"], reverse=True)

        return {
            "experiment_count": len(raw_items),
            "score_over_time": score_over_time,
            "by_goal": _agg(by_goal),
            "by_tag": _agg(by_tag),
            "by_strategy": _agg(by_strategy),
            "param_sensitivity": sensitivity[:20],
            "recent": [self._summary(d) for d in raw_items[:20]],
        }

    def get(self, experiment_id: str, *, hydrate: bool = True) -> dict[str, Any]:
        path = self._path(experiment_id)
        if not path.exists():
            raise KeyError(f"Experiment not found: {experiment_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        data = self._normalize_loaded_experiment(data)
        data["tags"] = self._normalize_tags(data.get("tags"))
        if data.get("notes") is None:
            data["notes"] = data.get("memo") or ""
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
                    _ = digest
        data.pop("id", None)
        return self.create(data)

    def _normalize_for_storage(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = dict(payload)
        if record.get("image_base64") and not record.get("image_hash"):
            record["image_hash"] = self.assets.put_base64(record["image_base64"])
        record.pop("image_base64", None)
        record["tags"] = self._normalize_tags(record.get("tags"))
        if record.get("memo") and not record.get("notes"):
            record["notes"] = record["memo"]
        record.pop("memo", None)

        normalized_candidates = []
        for cand in record.get("candidates", []):
            item = dict(cand)
            if item.get("output_base64") and not item.get("output_hash"):
                item["output_hash"] = self.assets.put_base64(item["output_base64"])
            item.pop("output_base64", None)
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

    @staticmethod
    def _normalize_loaded_experiment(data: dict[str, Any]) -> dict[str, Any]:
        out = dict(data)
        out.setdefault("experiment_schema_version", 1)
        for candidate in out.get("candidates", []) or []:
            evaluation = candidate.get("evaluation") or {}
            evaluation.setdefault("schema_version", 1)
            metrics = dict(evaluation.get("metrics") or {})
            if "detection_density" in metrics and "diagnostic_detection_coverage" not in metrics:
                metrics["diagnostic_detection_coverage"] = metrics["detection_density"]
            if "map" in metrics and "ap50" not in metrics:
                metrics["ap50"] = metrics["map"]
            evaluation["metrics"] = metrics
            candidate["evaluation"] = evaluation
        return out

    def _path(self, experiment_id: str) -> Path:
        safe = experiment_id.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.json"

    @staticmethod
    def _normalize_tags(tags: Any) -> list[str]:
        if not tags:
            return []
        if isinstance(tags, str):
            parts = [p.strip() for p in tags.replace(";", ",").split(",")]
            return [p for p in parts if p]
        if isinstance(tags, list):
            out: list[str] = []
            for t in tags:
                s = str(t).strip()
                if s and s not in out:
                    out.append(s)
            return out
        return []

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
            "tags": ExperimentStore._normalize_tags(data.get("tags")),
            "notes": data.get("notes") or "",
        }
