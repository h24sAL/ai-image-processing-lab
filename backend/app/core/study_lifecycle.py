"""Study lifecycle state machine (research validity)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Iterable


class StudyLifecycleState(str, Enum):
    DRAFT = "DRAFT"
    SEARCH_COMPLETED = "SEARCH_COMPLETED"
    VALIDATION_SELECTED = "VALIDATION_SELECTED"
    TEST_EVALUATED = "TEST_EVALUATED"
    SEALED = "SEALED"


# Fields that must not change after TEST_EVALUATED / SEALED
SEALED_IMMUTABLE_FIELDS = frozenset(
    {
        "weights",
        "metrics",
        "strategy",
        "max_candidates",
        "max_trials_per_template",
        "evaluation_config",
        "evaluation_domain",
        "allow_research_from_test",
        "split_policy",
        "dataset_id",
        "goal_id",
        "preview_max_side",
        "full_res_refine",
        "seeds",
        "optimizer_seeds",
        "split_seed",
        "profile",
        "pipeline",
        "selected_pipeline",
    }
)

_ORDER = [
    StudyLifecycleState.DRAFT,
    StudyLifecycleState.SEARCH_COMPLETED,
    StudyLifecycleState.VALIDATION_SELECTED,
    StudyLifecycleState.TEST_EVALUATED,
    StudyLifecycleState.SEALED,
]


def normalize_lifecycle(value: str | None) -> StudyLifecycleState:
    if not value:
        return StudyLifecycleState.DRAFT
    raw = str(value).strip()
    upper = raw.upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "DRAFT": StudyLifecycleState.DRAFT,
        "SEARCH_COMPLETED": StudyLifecycleState.SEARCH_COMPLETED,
        "VALIDATION_SELECTED": StudyLifecycleState.VALIDATION_SELECTED,
        "TEST_EVALUATED": StudyLifecycleState.TEST_EVALUATED,
        "SEALED": StudyLifecycleState.SEALED,
        # legacy status values
        "COMPLETED": StudyLifecycleState.SEALED,
        "SEARCHING": StudyLifecycleState.DRAFT,
        "RUNNING": StudyLifecycleState.DRAFT,
    }
    if upper in aliases:
        return aliases[upper]
    try:
        return StudyLifecycleState(upper)
    except ValueError:
        return StudyLifecycleState.DRAFT


def is_sealed(study: dict[str, Any]) -> bool:
    state = normalize_lifecycle(study.get("lifecycle_state") or study.get("status"))
    return state in {StudyLifecycleState.TEST_EVALUATED, StudyLifecycleState.SEALED} or bool(
        study.get("lock_test_results")
    )


def assert_config_mutable(study: dict[str, Any], touched: Iterable[str]) -> None:
    """Raise ValueError if sealed study is being mutated on locked fields."""
    if not is_sealed(study):
        return
    bad = sorted(set(touched) & SEALED_IMMUTABLE_FIELDS)
    if bad:
        raise ValueError(
            f"Study is SEALED/TEST_EVALUATED; cannot change {bad}. "
            "Create a new Study version to retest."
        )


def advance_lifecycle(study: dict[str, Any], target: StudyLifecycleState) -> dict[str, Any]:
    current = normalize_lifecycle(study.get("lifecycle_state") or study.get("status"))
    cur_i = _ORDER.index(current)
    tgt_i = _ORDER.index(target)
    if tgt_i < cur_i:
        raise ValueError(f"Cannot move lifecycle from {current.value} to {target.value}")
    study["lifecycle_state"] = target.value
    if target == StudyLifecycleState.SEALED:
        study["status"] = "sealed"
    elif target == StudyLifecycleState.DRAFT:
        study["status"] = "draft"
    else:
        study["status"] = target.value.lower()
    if target in {StudyLifecycleState.TEST_EVALUATED, StudyLifecycleState.SEALED}:
        study["lock_test_results"] = True
        study["test_evaluated"] = True
    return study
