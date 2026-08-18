"""Split generation with optional group leakage prevention."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any


class SplitService:
    SPLITS = ("search", "validation", "test")

    def preview(self, dataset: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
        ratios = self._normalize_ratios(policy)
        seed = int(policy.get("seed", 42))
        group_by = str(policy.get("group_by") or "group_id")
        items = dataset.get("items") or []

        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            group_id = item.get(group_by) or item.get("group_id") or item.get("id")
            grouped.setdefault(str(group_id), []).append(item)

        rng = random.Random(seed)
        group_keys = list(grouped)
        rng.shuffle(group_keys)

        total_items = max(len(items), 1)
        targets = {name: ratios[name] * total_items for name in self.SPLITS}
        counts = Counter()
        assignments: dict[str, str] = {}

        for group_key in group_keys:
            group_items = grouped[group_key]
            split = min(self.SPLITS, key=lambda name: counts[name] - targets[name])
            for item in group_items:
                assignments[str(item["id"])] = split
                counts[split] += 1

        leakage = self._has_group_leakage(assignments, grouped)
        return {
            "dataset_id": dataset.get("id"),
            "policy": {
                "search_ratio": ratios["search"],
                "validation_ratio": ratios["validation"],
                "test_ratio": ratios["test"],
                "seed": seed,
                "group_by": group_by,
            },
            "assignments": assignments,
            "counts": dict(counts),
            "group_leakage": leakage,
        }

    @staticmethod
    def _normalize_ratios(policy: dict[str, Any]) -> dict[str, float]:
        raw = {
            "search": float(policy.get("search_ratio", 0.6)),
            "validation": float(policy.get("validation_ratio", 0.2)),
            "test": float(policy.get("test_ratio", 0.2)),
        }
        total = sum(raw.values()) or 1.0
        return {key: value / total for key, value in raw.items()}

    @staticmethod
    def _has_group_leakage(assignments: dict[str, str], grouped: dict[str, list[dict[str, Any]]]) -> bool:
        for items in grouped.values():
            seen = {assignments[str(item["id"])] for item in items}
            if len(seen) > 1:
                return True
        return False
