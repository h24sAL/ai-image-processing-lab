"""Evaluation domain taxonomy and study-level domain resolution."""

from __future__ import annotations

from typing import Any

from app.core.evaluation.coco_dataset import DETECTION_DATASET_METRIC_IDS

EVALUATION_DOMAINS = (
    "image_quality",
    "denoising",
    "edge",
    "binary_mask",
    "segmentation",
    "detection",
    "ocr",
    "vessel",
)

DEFAULT_EVALUATION_DOMAIN = "image_quality"

# Default domain per goal id (must cover every registered goal in goals.py).
GOAL_DEFAULT_DOMAIN: dict[str, str] = {
    "noise_reduction": "denoising",
    "contrast_enhancement": "image_quality",
    "image_quality": "image_quality",
    "edge_detection": "edge",
    "binarization": "binary_mask",
    "segmentation_preprocess": "segmentation",
    "ocr_preprocess": "ocr",
    "object_detection_preprocess": "detection",
    "segmentation": "segmentation",
    "ai_denoise": "denoising",
    "defect_detection": "detection",
    "vessel_extraction": "vessel",
}


def normalize_domain(value: Any) -> str:
    if value is None:
        return DEFAULT_EVALUATION_DOMAIN
    text = str(value).strip().lower()
    if not text:
        return DEFAULT_EVALUATION_DOMAIN
    if text not in EVALUATION_DOMAINS:
        raise ValueError(
            f"Unknown evaluation_domain {value!r}; expected one of {EVALUATION_DOMAINS}"
        )
    return text


def resolve_evaluation_domain(study: dict[str, Any], goal_id: str | None = None) -> str:
    """Resolve domain from study config, else goal default, else image_quality."""
    raw = study.get("evaluation_domain") if isinstance(study, dict) else None
    if raw is not None and str(raw).strip():
        return normalize_domain(raw)
    gid = goal_id if goal_id is not None else (study.get("goal_id") if isinstance(study, dict) else None)
    if gid:
        mapped = GOAL_DEFAULT_DOMAIN.get(str(gid))
        if mapped:
            return normalize_domain(mapped)
        try:
            from app.core.optimization.goals import get_goal

            goal = get_goal(str(gid))
            goal_domain = getattr(goal, "evaluation_domain", None)
            if goal_domain:
                return normalize_domain(goal_domain)
        except KeyError:
            pass
    return DEFAULT_EVALUATION_DOMAIN


def is_detection_domain(domain: str) -> bool:
    return normalize_domain(domain) == "detection"


def requires_pycocotools(
    domain: str,
    profile: str,
    metrics: list[str] | tuple[str, ...] | None,
) -> bool:
    """True only for detection + research_exact + COCO dataset metric ids."""
    if not is_detection_domain(domain):
        return False
    if str(profile or "").strip().lower() != "research_exact":
        return False
    if not metrics:
        return False
    return bool(set(metrics) & DETECTION_DATASET_METRIC_IDS)


def ensure_pycocotools_for_research(*, domain: str, profile: str, metrics: list[str]) -> None:
    """Fail fast at study/job start when research_exact detection needs pycocotools."""
    if not requires_pycocotools(domain, profile, metrics):
        return
    try:
        import pycocotools  # noqa: F401
    except ImportError as exc:
        from app.core.evaluation.errors import ResearchDependencyError
        from app.services.research_preflight import check_research_dependencies, default_install_cmd

        preflight = check_research_dependencies(profile=profile, domain=domain)
        install_cmd = default_install_cmd(package="pycocotools>=2.0.7")
        raise ResearchDependencyError(
            "research_exact detection studies require pycocotools for dataset-level COCOeval; "
            f"install with: {install_cmd} "
            f"(or {default_install_cmd()}). Refusing silent proxy fallback.",
            missing=list(preflight.get("missing") or []),
            install_cmd=install_cmd,
        ) from exc


__all__ = [
    "DEFAULT_EVALUATION_DOMAIN",
    "EVALUATION_DOMAINS",
    "GOAL_DEFAULT_DOMAIN",
    "ensure_pycocotools_for_research",
    "is_detection_domain",
    "normalize_domain",
    "requires_pycocotools",
    "resolve_evaluation_domain",
]
