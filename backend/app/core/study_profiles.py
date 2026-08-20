"""Study execution profiles (research_exact vs realtime)."""

from __future__ import annotations

from typing import Any


RESEARCH_EXACT_PROFILE: dict[str, Any] = {
    "id": "research_exact",
    "preview_max_side": None,
    "full_res_refine": True,
    "full_resolution_search": True,
    "full_resolution_validation": True,
    "full_resolution_test": True,
    "processing_speed_in_score": False,
    "processing_speed_weight": 0.0,
    "record_processing_time": True,
    "save_pareto_front": True,
    "raw_metrics_primary": True,
    "weighted_score_auxiliary": True,
    "separate_optimizer_split_seeds": True,
    "multi_optimizer_seeds": True,
    "execution_mode": "research_strict",
    "empty_ground_truth_policy": "exclude",
    "detection_out_of_bounds_policy": "error",
}

REALTIME_PROFILE: dict[str, Any] = {
    "id": "realtime",
    "preview_max_side": 512,
    "full_res_refine": True,
    "full_resolution_search": False,
    "full_resolution_validation": False,
    "full_resolution_test": True,
    "processing_speed_in_score": True,
    "processing_speed_weight": None,  # use goal default
    "record_processing_time": True,
    "save_pareto_front": True,
    "raw_metrics_primary": True,
    "weighted_score_auxiliary": True,
    "separate_optimizer_split_seeds": True,
    "multi_optimizer_seeds": False,
    "execution_mode": "compatibility",
}

PROFILES: dict[str, dict[str, Any]] = {
    "research_exact": RESEARCH_EXACT_PROFILE,
    "realtime": REALTIME_PROFILE,
}


def resolve_study_profile(study: dict[str, Any]) -> dict[str, Any]:
    profile_id = str(study.get("profile") or "research_exact")
    base = dict(PROFILES.get(profile_id, RESEARCH_EXACT_PROFILE))
    # Study-level overrides win for explicit knobs when profile allows
    if "preview_max_side" in study:
        base["preview_max_side"] = study.get("preview_max_side")
    if "full_res_refine" in study:
        base["full_res_refine"] = study.get("full_res_refine")
    return base


def apply_profile_to_weights(
    weights: dict[str, float],
    profile: dict[str, Any],
) -> dict[str, float]:
    out = dict(weights)
    if not profile.get("processing_speed_in_score", False):
        out["processing_speed"] = 0.0
    elif profile.get("processing_speed_weight") is not None:
        out["processing_speed"] = float(profile["processing_speed_weight"])
    return out
