"""Purpose / goal definitions for Phase 2 optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


ObjectiveDirection = Literal["maximize", "minimize"]


@dataclass(frozen=True)
class ObjectiveSpec:
    """Single optimization objective derived from a raw metric."""

    id: str
    label: str
    metric: str
    direction: ObjectiveDirection
    # Soft normalization anchors for converting raw metric -> 0..100 score
    ref_low: float
    ref_high: float


@dataclass(frozen=True)
class GoalDefinition:
    id: str
    name: str
    category: str
    description: str
    metrics: tuple[str, ...]
    objectives: tuple[ObjectiveSpec, ...]
    default_weights: dict[str, float]
    pipeline_templates: tuple[tuple[str, ...], ...]
    # Discrete search grids keyed by algorithm_id -> param -> values
    search_grids: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    schema_version: int = 2
    profile: str = "heuristic"
    objective_aliases: dict[str, str] = field(default_factory=dict)
    evaluation_domain: str = "image_quality"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "metrics": list(self.metrics),
            "objectives": [
                {
                    "id": o.id,
                    "label": o.label,
                    "metric": o.metric,
                    "direction": o.direction,
                }
                for o in self.objectives
            ],
            "default_weights": dict(self.default_weights),
            "pipeline_templates": [list(t) for t in self.pipeline_templates],
            "schema_version": self.schema_version,
            "profile": self.profile,
            "objective_aliases": dict(self.objective_aliases),
            "evaluation_domain": self.evaluation_domain,
        }


COMMON_SEARCH_GRIDS: dict[str, dict[str, list[Any]]] = {
    "gaussian": {
        "kernel_size": [3, 5, 7, 9],
        "sigma_x": [0.5, 1.0, 1.5, 2.0],
        "sigma_y": [0.0],
    },
    "median": {
        "kernel_size": [3, 5, 7, 9],
    },
    "bilateral": {
        "diameter": [5, 9, 15],
        "sigma_color": [50.0, 75.0, 100.0],
        "sigma_space": [50.0, 75.0, 100.0],
    },
    "canny": {
        "threshold_low": [30, 50, 70, 100],
        "threshold_high": [100, 150, 200, 250],
        "aperture_size": [3],
    },
    "clahe": {
        "clip_limit": [1.0, 2.0, 3.0, 4.0],
        "tile_grid_size": [4, 8, 16],
    },
    "sobel": {
        "ksize": [3, 5],
        "dx": [1],
        "dy": [1],
    },
    "nlm_denoise": {
        "h": [7.0, 10.0, 15.0],
        "template_window_size": [7],
        "search_window_size": [21],
    },
    "ocr_binarize": {
        "method": ["adaptive", "otsu"],
        "block_size": [15, 21],
        "c": [5, 8, 12],
        "invert": [False],
    },
    "threshold": {
        "threshold": [64, 96, 127, 160, 192],
        "invert": [False],
    },
    "kmeans_segmentation": {
        "k": [2, 3, 4],
        "attempts": [3],
    },
    "contour_detection": {
        "min_area": [80, 150, 300],
        "blur_ksize": [5],
        "canny_low": [40, 60],
        "canny_high": [120, 160],
    },
    "histogram_equalization": {
        "mode": ["luminance", "grayscale"],
    },
    "morphology": {
        "operation": ["open", "close", "tophat", "blackhat"],
        "kernel_size": [3, 5, 9, 15],
        "shape": ["ellipse"],
        "iterations": [1],
        "grayscale": [True],
    },
    "morph_open": {
        "kernel_size": [3, 5, 9],
        "shape": ["ellipse"],
        "iterations": [1],
        "grayscale": [True],
    },
    "morph_close": {
        "kernel_size": [3, 5, 9],
        "shape": ["ellipse"],
        "iterations": [1],
        "grayscale": [True],
    },
    "morph_tophat": {
        "kernel_size": [9, 15, 21],
        "shape": ["ellipse"],
        "iterations": [1],
        "grayscale": [True],
    },
    "morph_blackhat": {
        "kernel_size": [9, 15, 21],
        "shape": ["ellipse"],
        "iterations": [1],
        "grayscale": [True],
    },
    "vessel_enhance": {
        "kernel_size": [11, 15, 21],
        "shape": ["ellipse"],
        "invert": [True],
        "channel": ["green", "gray"],
    },
    "frangi_vessel": {
        "scale_min": [1.0],
        "scale_max": [3.0, 5.0],
        "scale_step": [1.0],
        "beta": [0.5],
        "gamma": [10.0, 15.0],
        "invert": [True],
        "channel": ["green", "gray"],
    },
}


_GOALS: dict[str, GoalDefinition] = {}


def _register(goal: GoalDefinition) -> GoalDefinition:
    if goal.id in _GOALS:
        raise ValueError(f"Duplicate goal id: {goal.id}")
    # Normalize weights to sum 1.0 for stability
    total = sum(goal.default_weights.values()) or 1.0
    normalized = {k: v / total for k, v in goal.default_weights.items()}
    object.__setattr__(goal, "default_weights", normalized)
    _GOALS[goal.id] = goal
    return goal


def list_goals() -> list[GoalDefinition]:
    return sorted(_GOALS.values(), key=lambda g: (g.category, g.name))


def get_goal(goal_id: str) -> GoalDefinition:
    try:
        return _GOALS[goal_id]
    except KeyError as exc:
        raise KeyError(f"Unknown goal: {goal_id}") from exc


# --- Goal catalog (Phase 2) ---

_register(
    GoalDefinition(
        id="noise_reduction",
        name="ノイズ除去",
        category="画像品質改善",
        description="ノイズを抑えつつエッジをできるだけ保持する。",
        metrics=(
            "mse",
            "psnr",
            "ssim",
            "noise_estimate",
            "edge_preservation",
            "sharpness",
            "contrast",
        ),
        objectives=(
            ObjectiveSpec("noise_reduction", "Noise Reduction", "noise_estimate", "minimize", 2.0, 40.0),
            ObjectiveSpec("edge_preservation", "Edge Preservation", "edge_preservation", "maximize", 0.0, 1.0),
            ObjectiveSpec("image_quality", "Image Quality", "ssim", "maximize", 0.0, 1.0),
            ObjectiveSpec("processing_speed", "Processing Speed", "processing_time_ms", "minimize", 1.0, 200.0),
        ),
        default_weights={
            "noise_reduction": 0.40,
            "edge_preservation": 0.30,
            "image_quality": 0.20,
            "processing_speed": 0.10,
        },
        profile="reference_aware",
        evaluation_domain="denoising",
        pipeline_templates=(
            ("median",),
            ("gaussian",),
            ("bilateral",),
            ("median", "gaussian"),
            ("bilateral", "clahe"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="contrast_enhancement",
        name="コントラスト改善",
        category="画像品質改善",
        description="コントラストと視認性を改善する。",
        metrics=("contrast", "sharpness", "ssim", "noise_estimate"),
        objectives=(
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 10.0, 90.0),
            ObjectiveSpec("sharpness", "Sharpness", "sharpness", "maximize", 10.0, 800.0),
            ObjectiveSpec("image_quality", "Image Quality", "ssim", "maximize", 0.0, 1.0),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
        ),
        default_weights={
            "contrast": 0.40,
            "sharpness": 0.25,
            "image_quality": 0.20,
            "noise_control": 0.15,
        },
        profile="reference_aware",
        evaluation_domain="image_quality",
        pipeline_templates=(
            ("clahe",),
            ("histogram_equalization",),
            ("grayscale", "clahe"),
            ("gaussian", "clahe"),
            ("median", "clahe"),
            ("histogram_equalization", "clahe"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="image_quality",
        name="画質改善",
        category="画像品質改善",
        description="総合的な画質（SSIM / シャープネス / ノイズ）を改善する。",
        metrics=("ssim", "psnr", "sharpness", "contrast", "noise_estimate"),
        objectives=(
            ObjectiveSpec("image_quality", "Image Quality", "ssim", "maximize", 0.0, 1.0),
            ObjectiveSpec("sharpness", "Sharpness", "sharpness", "maximize", 10.0, 800.0),
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 10.0, 90.0),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
        ),
        default_weights={
            "image_quality": 0.35,
            "sharpness": 0.25,
            "contrast": 0.20,
            "noise_control": 0.20,
        },
        profile="reference_aware",
        evaluation_domain="image_quality",
        pipeline_templates=(
            ("bilateral", "clahe"),
            ("median", "clahe"),
            ("gaussian", "clahe"),
            ("clahe",),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="edge_detection",
        name="エッジ検出",
        category="解析",
        description="物体の輪郭をできるだけ正確に抽出する。",
        metrics=(
            "edge_density",
            "edge_continuity",
            "sharpness",
            "noise_estimate",
            "edge_preservation",
        ),
        objectives=(
            ObjectiveSpec("edge_density", "Edge Density", "edge_density", "maximize", 0.01, 0.25),
            ObjectiveSpec("continuity", "Continuity", "edge_continuity", "maximize", 0.0, 0.5),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 50.0),
            ObjectiveSpec("processing_speed", "Processing Speed", "processing_time_ms", "minimize", 1.0, 200.0),
        ),
        default_weights={
            "edge_density": 0.40,
            "continuity": 0.30,
            "noise_control": 0.20,
            "processing_speed": 0.10,
        },
        objective_aliases={"edge_accuracy": "edge_density"},
        evaluation_domain="edge",
        pipeline_templates=(
            ("grayscale", "gaussian", "canny"),
            ("grayscale", "median", "clahe", "canny"),
            ("grayscale", "bilateral", "clahe", "canny"),
            ("grayscale", "gaussian", "sobel"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="binarization",
        name="二値化",
        category="解析",
        description="安定した二値画像を得る前処理を探索する。",
        metrics=("contrast", "edge_density", "noise_estimate", "ssim"),
        objectives=(
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 20.0, 120.0),
            ObjectiveSpec("structure", "Structure", "edge_density", "maximize", 0.01, 0.35),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
            ObjectiveSpec("processing_speed", "Processing Speed", "processing_time_ms", "minimize", 1.0, 150.0),
        ),
        default_weights={
            "contrast": 0.35,
            "structure": 0.30,
            "noise_control": 0.25,
            "processing_speed": 0.10,
        },
        evaluation_domain="binary_mask",
        pipeline_templates=(
            ("grayscale", "gaussian", "otsu"),
            ("grayscale", "median", "otsu"),
            ("grayscale", "median", "clahe", "otsu"),
            ("grayscale", "bilateral", "otsu"),
            ("grayscale", "gaussian", "threshold"),
            ("grayscale", "median", "threshold"),
            ("grayscale", "clahe", "threshold"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="segmentation_preprocess",
        name="セグメンテーション前処理",
        category="解析",
        description="領域分割しやすいコントラストと境界を得る。",
        metrics=("contrast", "edge_density", "edge_continuity", "noise_estimate"),
        objectives=(
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 15.0, 100.0),
            ObjectiveSpec("boundaries", "Boundaries", "edge_density", "maximize", 0.01, 0.3),
            ObjectiveSpec("continuity", "Continuity", "edge_continuity", "maximize", 0.0, 0.5),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
        ),
        default_weights={
            "contrast": 0.30,
            "boundaries": 0.30,
            "continuity": 0.20,
            "noise_control": 0.20,
        },
        evaluation_domain="segmentation",
        pipeline_templates=(
            ("grayscale", "clahe", "gaussian"),
            ("grayscale", "bilateral", "clahe"),
            ("grayscale", "median", "clahe", "gaussian"),
            ("grayscale", "gaussian", "otsu"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="ocr_preprocess",
        name="OCR前処理",
        category="OCR",
        description="文字を読みやすくするための前処理を探索し、OCRエンジンへ渡す。",
        metrics=("contrast", "sharpness", "noise_estimate", "text_region_density"),
        objectives=(
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 20.0, 110.0),
            ObjectiveSpec("sharpness", "Sharpness", "sharpness", "maximize", 20.0, 900.0),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 35.0),
            ObjectiveSpec("text_regions", "Text Regions", "text_region_density", "maximize", 0.01, 0.35),
        ),
        default_weights={
            "contrast": 0.30,
            "sharpness": 0.20,
            "noise_control": 0.20,
            "text_regions": 0.30,
        },
        evaluation_domain="ocr",
        pipeline_templates=(
            ("grayscale", "clahe", "ocr_binarize"),
            ("grayscale", "median", "clahe", "ocr_binarize"),
            ("grayscale", "nlm_denoise", "clahe", "ocr_binarize"),
            ("grayscale", "bilateral", "ocr_binarize"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="object_detection_preprocess",
        name="物体検出前処理",
        category="物体検出",
        description="対象物を見つけやすくするノイズ除去・コントラスト・エッジ強調。",
        metrics=("noise_estimate", "contrast", "edge_density", "edge_preservation", "sharpness"),
        objectives=(
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 15.0, 100.0),
            ObjectiveSpec("edges", "Edge Emphasis", "edge_density", "maximize", 0.01, 0.3),
            ObjectiveSpec("edge_preservation", "Edge Preservation", "edge_preservation", "maximize", 0.0, 1.0),
        ),
        default_weights={
            "noise_control": 0.30,
            "contrast": 0.30,
            "edges": 0.20,
            "edge_preservation": 0.20,
        },
        evaluation_domain="detection",
        pipeline_templates=(
            ("bilateral", "clahe"),
            ("median", "clahe"),
            ("nlm_denoise", "clahe"),
            ("bilateral", "clahe", "contour_detection"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="segmentation",
        name="セグメンテーション",
        category="解析",
        description="領域分割結果のまとまりと境界品質を評価する。",
        metrics=("region_count", "edge_density", "contrast", "noise_estimate"),
        objectives=(
            ObjectiveSpec("regions", "Regions", "region_count", "maximize", 2.0, 10.0),
            ObjectiveSpec("boundaries", "Boundaries", "edge_density", "maximize", 0.01, 0.3),
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 15.0, 100.0),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
        ),
        default_weights={
            "regions": 0.30,
            "boundaries": 0.30,
            "contrast": 0.20,
            "noise_control": 0.20,
        },
        evaluation_domain="segmentation",
        pipeline_templates=(
            ("bilateral", "kmeans_segmentation"),
            ("nlm_denoise", "kmeans_segmentation"),
            ("gaussian", "watershed_segmentation"),
            ("median", "clahe", "kmeans_segmentation"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="ai_denoise",
        name="AIノイズ除去",
        category="AI Restoration",
        description="NLM 等の高度なノイズ除去を探索する。",
        metrics=("noise_estimate", "edge_preservation", "ssim", "sharpness"),
        objectives=(
            ObjectiveSpec("noise_reduction", "Noise Reduction", "noise_estimate", "minimize", 2.0, 40.0),
            ObjectiveSpec("edge_preservation", "Edge Preservation", "edge_preservation", "maximize", 0.0, 1.0),
            ObjectiveSpec("image_quality", "Image Quality", "ssim", "maximize", 0.0, 1.0),
            ObjectiveSpec("sharpness", "Sharpness", "sharpness", "maximize", 10.0, 800.0),
        ),
        default_weights={
            "noise_reduction": 0.40,
            "edge_preservation": 0.30,
            "image_quality": 0.20,
            "sharpness": 0.10,
        },
        profile="reference_aware",
        evaluation_domain="denoising",
        pipeline_templates=(
            ("nlm_denoise",),
            ("nlm_denoise", "clahe"),
            ("bilateral", "nlm_denoise"),
            ("median", "nlm_denoise"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="defect_detection",
        name="欠陥検出前処理",
        category="工業・検査",
        description="傷・異物・欠陥を見つけやすくする検出前処理を探索する。",
        metrics=("diagnostic_detection_coverage", "contrast", "edge_density", "noise_estimate"),
        objectives=(
            ObjectiveSpec("detection_coverage", "Diagnostic Detection Coverage", "diagnostic_detection_coverage", "maximize", 0.01, 0.4),
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 15.0, 100.0),
            ObjectiveSpec("edges", "Edges", "edge_density", "maximize", 0.01, 0.35),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 40.0),
        ),
        default_weights={
            "detection_coverage": 0.35,
            "contrast": 0.25,
            "edges": 0.20,
            "noise_control": 0.20,
        },
        objective_aliases={"detections": "detection_coverage"},
        evaluation_domain="detection",
        pipeline_templates=(
            ("nlm_denoise", "clahe", "contour_detection"),
            ("bilateral", "clahe", "contour_detection"),
            ("median", "clahe", "canny"),
            ("gaussian", "clahe", "sobel"),
            ("clahe", "morph_tophat", "otsu"),
            ("clahe", "morph_blackhat", "otsu"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)

_register(
    GoalDefinition(
        id="vessel_extraction",
        name="血管抽出",
        category="医療・生体",
        description=(
            "管状構造（血管など）を強調・抽出する前処理を探索する。"
            "CLAHE / ヒストグラム平坦化 + Top-hat / Frangi + 二値化。"
        ),
        metrics=(
            "edge_density",
            "edge_continuity",
            "contrast",
            "diagnostic_detection_coverage",
            "noise_estimate",
        ),
        objectives=(
            ObjectiveSpec("vessel_response", "Vessel Response", "edge_density", "maximize", 0.02, 0.45),
            ObjectiveSpec("continuity", "Continuity", "edge_continuity", "maximize", 0.1, 0.9),
            ObjectiveSpec("contrast", "Contrast", "contrast", "maximize", 15.0, 100.0),
            ObjectiveSpec("structure", "Diagnostic Structure Coverage", "diagnostic_detection_coverage", "maximize", 0.01, 0.35),
            ObjectiveSpec("noise_control", "Noise Control", "noise_estimate", "minimize", 2.0, 45.0),
        ),
        default_weights={
            "vessel_response": 0.30,
            "continuity": 0.25,
            "contrast": 0.15,
            "structure": 0.15,
            "noise_control": 0.15,
        },
        evaluation_domain="vessel",
        pipeline_templates=(
            ("clahe", "vessel_enhance", "otsu"),
            ("clahe", "frangi_vessel", "otsu"),
            ("clahe", "morph_tophat", "otsu"),
            ("histogram_equalization", "morph_tophat", "otsu"),
            ("clahe", "frangi_vessel", "morph_close", "otsu"),
            ("clahe", "vessel_enhance", "morph_close", "canny"),
        ),
        search_grids=COMMON_SEARCH_GRIDS,
    )
)
