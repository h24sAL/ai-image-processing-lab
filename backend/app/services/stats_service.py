"""Aggregate and compare study run results."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy import stats

_EMPTY_GT_TOKENS = ("empty_ground_truth", "empty_gt_foreground")


class StatsService:
    def aggregate_run(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        # split -> metric -> valid numeric values
        grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        # split -> metric -> group_id -> values (image-level values within group)
        grouped_by_group: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        # split -> whether any raw record carried a real group_id
        split_has_groups: dict[str, bool] = defaultdict(bool)
        # split -> metric -> coverage counters
        coverage_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )
        times: dict[str, list[float]] = defaultdict(list)
        skip_reasons: dict[str, list[dict[str, Any]]] = defaultdict(list)
        record_totals: dict[str, int] = defaultdict(int)

        for record in run.get("raw_records") or []:
            split = str(record.get("split") or "unknown")
            record_totals[split] += 1
            evaluation = record.get("evaluation") or {}
            metrics = evaluation.get("metrics") or {}
            details = evaluation.get("metric_details") or {}
            extras = evaluation.get("context_metadata") or {}

            group_id = self._record_group_id(record)
            if group_id is not None:
                split_has_groups[split] = True

            metric_ids = set(metrics.keys()) | set(details.keys())
            for metric in metric_ids:
                detail = details.get(metric) or {}
                status = str(detail.get("status") or "")
                note = str(detail.get("note") or "")
                skip_reason = self._extract_skip_reason(detail, note, extras)
                value = detail.get("value") if "value" in detail else metrics.get(metric)

                counts = coverage_counts[split][metric]
                counts["total_count"] += 1

                if status == "ok" and isinstance(value, (int, float)):
                    grouped[split][metric].append(float(value))
                    gkey = group_id if group_id is not None else f"image:{record.get('image_id')}"
                    grouped_by_group[split][metric][str(gkey)].append(float(value))
                    counts["valid_count"] += 1
                elif status == "unavailable":
                    counts["unavailable_count"] += 1
                    counts["skipped_count"] += 1
                    if self._is_empty_gt_reason(skip_reason, note):
                        counts["empty_gt_count"] += 1
                elif status == "error":
                    counts["failed_count"] += 1
                elif status == "" and isinstance(value, (int, float)):
                    # Legacy records without metric_details status
                    grouped[split][metric].append(float(value))
                    gkey = group_id if group_id is not None else f"image:{record.get('image_id')}"
                    grouped_by_group[split][metric][str(gkey)].append(float(value))
                    counts["valid_count"] += 1
                elif status == "":
                    counts["unavailable_count"] += 1
                    counts["skipped_count"] += 1

                if skip_reason or (status in {"unavailable", "error"} and note):
                    skip_reasons[split].append(
                        {
                            "image_id": record.get("image_id"),
                            "metric": metric,
                            "status": status or None,
                            "skip_reason": skip_reason or None,
                            "note": note or None,
                        }
                    )

            elapsed = record.get("total_elapsed_ms")
            if isinstance(elapsed, (int, float)):
                times[split].append(float(elapsed))

            # Accumulate mask TP/FP/FN/TN for micro metrics + empty-GT FP diagnostics
            mask_diag = record.get("mask_eval") or (evaluation.get("context_metadata") or {}).get("mask_counts")
            if isinstance(mask_diag, dict):
                mc = coverage_counts[split].setdefault("_mask_micro", defaultdict(float))
                for key in ("tp", "fp", "fn", "tn"):
                    if isinstance(mask_diag.get(key), (int, float)):
                        mc[key] += float(mask_diag[key])
                fp_list = coverage_counts[split].setdefault("_fp_per_image", [])
                if isinstance(mask_diag.get("fp"), (int, float)):
                    fp_list.append(float(mask_diag["fp"]))
                mpix = coverage_counts[split].setdefault("_megapixels", [])
                shape = record.get("image_shape") or mask_diag.get("shape")
                if isinstance(shape, (list, tuple)) and len(shape) >= 2:
                    mpix.append((float(shape[0]) * float(shape[1])) / 1_000_000.0)

            self._accumulate_detection_empty_gt_fp(coverage_counts[split], record)

        splits = sorted(set(record_totals) | set(grouped) | set(coverage_counts))
        out: list[dict[str, Any]] = []
        overall_values: dict[str, list[float]] = defaultdict(list)
        overall_by_group: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        overall_has_groups = False
        overall_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        overall_skip: list[dict[str, Any]] = []
        overall_times: list[float] = []
        overall_records = 0
        overall_coverage_diag: dict[str, Any] = defaultdict(list)

        for split in splits:
            use_group = bool(split_has_groups.get(split))
            ci_unit = "group" if use_group else "image"
            ci_note = (
                "Bootstrap resamples groups (e.g. patients) with replacement; "
                "all image-level metric values within a sampled group are included. Not pixels."
                if use_group
                else "Bootstrap resamples images with replacement. Not pixels or groups."
            )
            split_metrics = self._build_metric_block(
                grouped.get(split, {}),
                coverage_counts.get(split, {}),
                times.get(split, []),
                values_by_group=grouped_by_group.get(split) if use_group else None,
                ci_unit=ci_unit,
            )
            coverage = {
                "total_records": int(record_totals.get(split, 0)),
                "metrics": {
                    metric: {
                        "total_count": int(c.get("total_count", 0)),
                        "valid_count": int(c.get("valid_count", 0)),
                        "unavailable_count": int(c.get("unavailable_count", 0)),
                        "failed_count": int(c.get("failed_count", 0)),
                        "empty_gt_count": int(c.get("empty_gt_count", 0)),
                        "skipped_count": int(c.get("skipped_count", 0)),
                    }
                    for metric, c in coverage_counts.get(split, {}).items()
                    if not str(metric).startswith("_")
                },
            }
            micro = self._micro_from_counts(coverage_counts.get(split, {}))
            fp_rates = self._fp_rate_block(coverage_counts.get(split, {}), record_totals.get(split, 0))
            out.append(
                {
                    "split": split,
                    "metrics": split_metrics,
                    "macro_metrics": split_metrics,  # image-wise means (valid only)
                    "micro_metrics": micro,
                    "false_positive_rates": fp_rates,
                    "coverage": coverage,
                    "skip_reasons": list(skip_reasons.get(split, [])),
                    "ci_unit": ci_unit,
                    "ci_note": ci_note,
                }
            )

            overall_records += int(record_totals.get(split, 0))
            overall_times.extend(times.get(split, []))
            overall_skip.extend(skip_reasons.get(split, []))
            if use_group:
                overall_has_groups = True
            for metric, values in grouped.get(split, {}).items():
                overall_values[metric].extend(values)
            for metric, by_g in grouped_by_group.get(split, {}).items():
                for gid, vals in by_g.items():
                    # Prefix split to avoid colliding group ids across splits
                    overall_by_group[metric][f"{split}:{gid}"].extend(vals)
            for metric, c in coverage_counts.get(split, {}).items():
                if str(metric).startswith("_"):
                    if isinstance(c, list):
                        overall_coverage_diag[metric].extend(c)
                    elif isinstance(c, dict):
                        bucket = overall_coverage_diag.setdefault(metric, defaultdict(float))
                        for k, v in c.items():
                            bucket[k] += float(v)
                    continue
                for key, val in c.items():
                    overall_counts[metric][key] += int(val)

        overall_ci_unit = "group" if overall_has_groups else "image"
        overall_metrics = self._build_metric_block(
            overall_values,
            overall_counts,
            overall_times,
            values_by_group=overall_by_group if overall_has_groups else None,
            ci_unit=overall_ci_unit,
        )
        out.append(
            {
                "split": "overall",
                "metrics": overall_metrics,
                "false_positive_rates": self._fp_rate_block(overall_coverage_diag, overall_records),
                "coverage": {
                    "total_records": overall_records,
                    "metrics": {
                        metric: {
                            "total_count": int(c.get("total_count", 0)),
                            "valid_count": int(c.get("valid_count", 0)),
                            "unavailable_count": int(c.get("unavailable_count", 0)),
                            "failed_count": int(c.get("failed_count", 0)),
                            "empty_gt_count": int(c.get("empty_gt_count", 0)),
                            "skipped_count": int(c.get("skipped_count", 0)),
                        }
                        for metric, c in overall_counts.items()
                    },
                },
                "skip_reasons": overall_skip,
                "ci_unit": overall_ci_unit,
                "ci_note": (
                    "Bootstrap resamples groups (e.g. patients) with replacement; "
                    "all image-level metric values within a sampled group are included. Not pixels."
                    if overall_has_groups
                    else "Bootstrap resamples images with replacement. Not pixels or groups."
                ),
            }
        )
        return out

    def _build_metric_block(
        self,
        grouped: dict[str, list[float]],
        coverage_counts: dict[str, dict[str, int]],
        times: list[float],
        *,
        values_by_group: dict[str, dict[str, list[float]]] | None = None,
        ci_unit: str = "image",
    ) -> dict[str, Any]:
        metric_ids = set(grouped) | {
            m for m in coverage_counts if not str(m).startswith("_")
        }
        split_metrics: dict[str, Any] = {}
        mean_time = float(np.mean(times)) if times else None
        for metric in sorted(metric_ids):
            values = grouped.get(metric, [])
            arr = np.asarray(values, dtype=float)
            counts = coverage_counts.get(metric, {})
            by_group = (values_by_group or {}).get(metric) if ci_unit == "group" else None
            if by_group:
                ci_low, ci_high = self._bootstrap_ci_grouped(by_group)
            else:
                ci_low, ci_high = self._bootstrap_ci(arr)
            split_metrics[metric] = {
                "mean": float(np.mean(arr)) if len(arr) else None,
                "median": float(np.median(arr)) if len(arr) else None,
                "sd": float(np.std(arr, ddof=0)) if len(arr) else None,
                "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) else None,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "ci_unit": ci_unit,
                "failures": int(counts.get("failed_count", 0)),
                "mean_rank": None,
                "mean_time_ms": mean_time,
                "count": int(len(arr)),
                "total_count": int(counts.get("total_count", 0)),
                "valid_count": int(counts.get("valid_count", len(arr))),
                "unavailable_count": int(counts.get("unavailable_count", 0)),
                "failed_count": int(counts.get("failed_count", 0)),
                "empty_gt_count": int(counts.get("empty_gt_count", 0)),
                "skipped_count": int(counts.get("skipped_count", 0)),
            }
        return split_metrics

    @staticmethod
    def _record_group_id(record: dict[str, Any]) -> str | None:
        gid = record.get("group_id")
        if gid is None:
            return None
        text = str(gid).strip()
        return text if text else None

    @staticmethod
    def _accumulate_detection_empty_gt_fp(counts: dict[str, Any], record: dict[str, Any]) -> None:
        det_diag = record.get("detection_eval") or {}
        if not isinstance(det_diag, dict) or not det_diag.get("empty_gt"):
            return
        fp_raw = det_diag.get("false_positive_count")
        if not isinstance(fp_raw, (int, float)):
            fp_raw = det_diag.get("prediction_count")
        if not isinstance(fp_raw, (int, float)):
            fp_raw = len(det_diag.get("pred_boxes") or det_diag.get("predictions") or [])
        fp_list = counts.setdefault("_det_empty_gt_fp", [])
        fp_list.append(float(fp_raw))

        mp = det_diag.get("megapixels")
        if not isinstance(mp, (int, float)):
            w = det_diag.get("image_width") or det_diag.get("width") or 0
            h = det_diag.get("image_height") or det_diag.get("height") or 0
            try:
                w_f, h_f = float(w), float(h)
            except (TypeError, ValueError):
                w_f, h_f = 0.0, 0.0
            mp = (w_f * h_f) / 1_000_000.0 if w_f > 0 and h_f > 0 else 0.0
        mp_list = counts.setdefault("_det_empty_gt_megapixels", [])
        mp_list.append(float(mp))

    @staticmethod
    def _micro_from_counts(counts: dict[str, Any]) -> dict[str, float | None]:
        mc = counts.get("_mask_micro") or {}
        tp = float(mc.get("tp", 0.0))
        fp = float(mc.get("fp", 0.0))
        fn = float(mc.get("fn", 0.0))
        tn = float(mc.get("tn", 0.0))
        if tp + fp + fn + tn <= 0:
            return {}
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "dice": dice,
            "aggregation": "micro_sum_confusion",
        }

    @staticmethod
    def _empty_gt_fp_block(counts: dict[str, Any]) -> dict[str, Any] | None:
        fp_imgs = list(counts.get("_det_empty_gt_fp") or [])
        if not fp_imgs:
            return None
        mpix = list(counts.get("_det_empty_gt_megapixels") or [])
        n_empty = len(fp_imgs)
        total_fp = float(sum(fp_imgs))
        with_fp = sum(1 for x in fp_imgs if x > 0)
        total_mpix = float(sum(mpix)) if mpix else 0.0
        return {
            "n_empty_gt_images": int(n_empty),
            "fp_per_empty_gt_image": total_fp / n_empty,
            "fp_per_megapixel_on_empty_gt": (
                (total_fp / total_mpix) if total_mpix > 0 else None
            ),
            "fraction_empty_gt_images_with_fp": with_fp / n_empty,
            "definitions": {
                "n_empty_gt_images": (
                    "Count of empty-GT images in this split (includes zero-prediction images)."
                ),
                "fp_per_empty_gt_image": "sum(FP on empty-GT) / n_empty_gt_images",
                "fp_per_megapixel_on_empty_gt": (
                    "sum(FP on empty-GT) / sum(megapixels of empty-GT images)"
                ),
                "fraction_empty_gt_images_with_fp": (
                    "fraction of empty-GT images with FP>0 (zero-pred empty-GT in denominator)"
                ),
                "denominator_note": (
                    "Denominators use empty-GT images only — not all images, "
                    "and not prediction_count."
                ),
            },
        }

    @staticmethod
    def _fp_rate_block(counts: dict[str, Any], n_images: int) -> dict[str, Any]:
        out: dict[str, Any] = {
            "definitions": {
                "fp_per_image": "mean false positives per image (mask path)",
                "fp_per_megapixel": "sum(FP) / sum(megapixels) (mask path)",
                "images_with_false_positive_rate": "fraction of images with FP>0 (mask path)",
                "denominator_note": (
                    "Mask rates use mask-eval images. Detection empty-GT rates are under empty_gt "
                    "and must not be read as all-image n_images."
                ),
            }
        }
        empty_gt = StatsService._empty_gt_fp_block(counts)
        if empty_gt is not None:
            out["empty_gt"] = empty_gt

        fp_imgs = list(counts.get("_fp_per_image") or [])
        mpix = list(counts.get("_megapixels") or [])
        if fp_imgs:
            total_fp = float(sum(fp_imgs))
            with_fp = sum(1 for x in fp_imgs if x > 0)
            total_mpix = float(sum(mpix)) if mpix else None
            out["fp_per_image"] = total_fp / max(len(fp_imgs), 1)
            out["fp_per_megapixel"] = (
                (total_fp / total_mpix) if total_mpix and total_mpix > 0 else None
            )
            out["images_with_false_positive_rate"] = with_fp / max(len(fp_imgs), 1)
            out["n_mask_images"] = int(len(fp_imgs))
            # Keep legacy key but do not imply empty-GT denominator.
            out["n_images"] = int(n_images or len(fp_imgs))
        return out

    @staticmethod
    def _extract_skip_reason(detail: dict[str, Any], note: str, extras: dict[str, Any]) -> str:
        for key in ("skip_reason", "reason"):
            value = detail.get(key)
            if isinstance(value, str) and value:
                return value
        for token in _EMPTY_GT_TOKENS:
            if token in note:
                return token
        for key in ("skip_reason", "reason"):
            value = extras.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    @staticmethod
    def _is_empty_gt_reason(skip_reason: str, note: str) -> bool:
        blob = f"{skip_reason} {note}".lower()
        return any(token in blob for token in _EMPTY_GT_TOKENS)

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
    def _bootstrap_group_resamples(
        values_by_group: dict[str, list[float]],
        repeats: int = 400,
        *,
        seed: int = 42,
    ) -> tuple[list[float], list[list[str]]]:
        """Resample group ids with replacement; keep all image values inside each group."""
        group_ids = [str(g) for g in values_by_group.keys()]
        if not group_ids:
            return [], []
        flat_n = sum(len(v) for v in values_by_group.values())
        if flat_n == 0:
            return [], []
        rng = np.random.default_rng(seed)
        means: list[float] = []
        sampled_units: list[list[str]] = []
        n_groups = len(group_ids)
        for _ in range(repeats):
            chosen_idx = rng.integers(0, n_groups, size=n_groups)
            chosen = [group_ids[int(i)] for i in chosen_idx]
            vals: list[float] = []
            for gid in chosen:
                vals.extend(float(x) for x in values_by_group[gid])
            means.append(float(np.mean(vals)))
            sampled_units.append(chosen)
        return means, sampled_units

    @staticmethod
    def _bootstrap_ci_grouped(
        values_by_group: dict[str, list[float]],
        repeats: int = 400,
        *,
        seed: int = 42,
    ) -> tuple[float | None, float | None]:
        means, _ = StatsService._bootstrap_group_resamples(
            values_by_group, repeats=repeats, seed=seed
        )
        if not means:
            return None, None
        if len({round(m, 12) for m in means}) == 1:
            value = float(means[0])
            return value, value
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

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
