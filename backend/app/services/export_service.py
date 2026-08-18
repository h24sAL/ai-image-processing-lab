"""Raw result export helpers."""

from __future__ import annotations

import csv
import io
import json
from typing import Any


class ExportService:
    def export_run(self, run: dict[str, Any], fmt: str) -> tuple[bytes, str]:
        fmt = fmt.lower()
        if fmt == "json":
            return json.dumps(run, ensure_ascii=False, indent=2).encode("utf-8"), "application/json"
        if fmt == "csv":
            return self._csv(run), "text/csv"
        if fmt == "parquet":
            raise ValueError("Parquet export is not available yet in this build.")
        raise ValueError(f"Unsupported export format: {fmt}")

    @staticmethod
    def _csv(run: dict[str, Any]) -> bytes:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["run_id", "image_id", "split", "metric", "value", "weighted_score", "elapsed_ms"])
        for record in run.get("raw_records") or []:
            metrics = (record.get("evaluation") or {}).get("metrics") or {}
            if not metrics:
                writer.writerow(
                    [
                        run.get("id"),
                        record.get("image_id"),
                        record.get("split"),
                        "",
                        "",
                        record.get("weighted_score"),
                        record.get("total_elapsed_ms"),
                    ]
                )
                continue
            for metric, value in metrics.items():
                writer.writerow(
                    [
                        run.get("id"),
                        record.get("image_id"),
                        record.get("split"),
                        metric,
                        value,
                        record.get("weighted_score"),
                        record.get("total_elapsed_ms"),
                    ]
                )
        return buf.getvalue().encode("utf-8")
