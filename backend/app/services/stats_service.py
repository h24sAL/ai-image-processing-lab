"""Aggregate and compare study run results."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy import stats


class StatsService:
    def aggregate_run(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        times: dict[str, list[float]] = defaultdict(list)
        failures: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for record in run.get("raw_records") or []:
            split = str(record.get("split") or "unknown")
            metrics = (record.get("evaluation") or {}).get("metrics") or {}
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    grouped[split][metric].append(float(value))
            elapsed = record.get("total_elapsed_ms")
            if isinstance(elapsed, (int, float)):
                times[split].append(float(elapsed))
            for metric, detail in ((record.get("evaluation") or {}).get("metric_details") or {}).items():
                if detail.get("status") != "ok":
                    failures[split][metric] += 1

        out: list[dict[str, Any]] = []
        for split, metrics in grouped.items():
            split_metrics: dict[str, Any] = {}
            for metric, values in metrics.items():
                arr = np.asarray(values, dtype=float)
                ci_low, ci_high = self._bootstrap_ci(arr)
                split_metrics[metric] = {
                    "mean": float(np.mean(arr)) if len(arr) else None,
                    "median": float(np.median(arr)) if len(arr) else None,
                    "sd": float(np.std(arr, ddof=0)) if len(arr) else None,
                    "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) else None,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "failures": int(failures[split].get(metric, 0)),
                    "mean_rank": None,
                    "mean_time_ms": float(np.mean(times[split])) if times[split] else None,
                    "count": int(len(arr)),
                }
            out.append({"split": split, "metrics": split_metrics})
        return out

    def compare_runs(
        self,
        left: dict[str, Any],
        right: dict[str, Any],
        *,
        metrics: list[str],
        split: str,
        test: str,
    ) -> list[dict[str, Any]]:
        left_map = self._pair_map(left, split)
        right_map = self._pair_map(right, split)
        shared_keys = sorted(set(left_map) & set(right_map))
        results: list[dict[str, Any]] = []

        raw_p_values: list[float] = []
        pending: list[dict[str, Any]] = []
        for metric in metrics:
            left_vals: list[float] = []
            right_vals: list[float] = []
            for key in shared_keys:
                lv = left_map[key].get(metric)
                rv = right_map[key].get(metric)
                if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                    left_vals.append(float(lv))
                    right_vals.append(float(rv))
            comparison = self._single_compare(metric, split, test, left_vals, right_vals)
            pending.append(comparison)
            if comparison["p_value"] is not None:
                raw_p_values.append(comparison["p_value"])

        corrected = self._bonferroni(raw_p_values)
        corr_iter = iter(corrected)
        for item in pending:
            if item["p_value"] is not None:
                item["corrected_p_value"] = next(corr_iter)
            results.append(item)
        return results

    @staticmethod
    def _pair_map(run: dict[str, Any], split: str) -> dict[str, dict[str, float]]:
        paired: dict[str, dict[str, float]] = {}
        for record in run.get("raw_records") or []:
            if record.get("split") != split:
                continue
            paired[str(record["image_id"])] = (record.get("evaluation") or {}).get("metrics") or {}
        return paired

    def _single_compare(
        self, metric: str, split: str, test: str, left_vals: list[float], right_vals: list[float]
    ) -> dict[str, Any]:
        if not left_vals or len(left_vals) != len(right_vals):
            return {
                "metric": metric,
                "split": split,
                "test": test,
                "p_value": None,
                "corrected_p_value": None,
                "effect_size": None,
                "ci95_low": None,
                "ci95_high": None,
                "n_pairs": 0,
            }
        diff = np.asarray(right_vals) - np.asarray(left_vals)
        if test == "wilcoxon":
            stat = stats.wilcoxon(left_vals, right_vals, zero_method="wilcox", alternative="two-sided")
            p_value = float(stat.pvalue)
        else:
            p_value = float(self._paired_permutation_pvalue(diff))
        ci_low, ci_high = self._bootstrap_ci(diff)
        pooled = np.std(diff, ddof=0) or 1.0
        return {
            "metric": metric,
            "split": split,
            "test": test,
            "p_value": p_value,
            "corrected_p_value": None,
            "effect_size": float(np.mean(diff) / pooled),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "n_pairs": len(diff),
        }

    @staticmethod
    def _bootstrap_ci(arr: np.ndarray, repeats: int = 400) -> tuple[float | None, float | None]:
        if arr.size == 0:
            return None, None
        if arr.size == 1:
            value = float(arr[0])
            return value, value
        rng = np.random.default_rng(42)
        samples = [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(repeats)]
        return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))

    @staticmethod
    def _paired_permutation_pvalue(diff: np.ndarray, repeats: int = 2000) -> float:
        rng = np.random.default_rng(42)
        observed = abs(float(np.mean(diff)))
        count = 0
        for _ in range(repeats):
            signs = rng.choice([-1.0, 1.0], size=diff.size)
            perm = abs(float(np.mean(diff * signs)))
            if perm >= observed:
                count += 1
        return (count + 1) / (repeats + 1)

    @staticmethod
    def _bonferroni(p_values: list[float]) -> list[float]:
        n = max(len(p_values), 1)
        return [min(1.0, p * n) for p in p_values]
