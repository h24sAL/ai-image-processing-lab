"""Typed pipeline artifacts (raw evaluation data, not display overlays)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.spatial import SpatialTransform

MASK_BACKGROUND = 0
MASK_FOREGROUND = 255

_VALID_NAN_INF_POLICIES = frozenset({"reject", "replace_zero"})
_VALID_OOB_POLICIES = frozenset({"clip", "error"})


@dataclass
class Detection:
    x: float
    y: float
    w: float
    h: float
    score: float
    class_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "label": self.class_id,
            "class_id": self.class_id,
            "score": self.score,
            "confidence": self.score,
        }

    @property
    def box(self) -> "Detection":
        return self

    @classmethod
    def from_xywh(
        cls,
        *,
        x: float,
        y: float,
        w: float,
        h: float,
        score: float = 1.0,
        class_id: str = "object",
    ) -> "Detection":
        return cls(x=x, y=y, w=w, h=h, score=score, class_id=class_id)


def validate_detections(
    detections: list[Detection],
    shape: tuple[int, ...],
    policy: str = "error",
) -> list[dict[str, Any]]:
    """Validate detection boxes against image shape=(H,W).

    Returns list of clip records when policy=='clip' (may be empty).
    Mutates detections in place when clipping.
    """
    if policy not in _VALID_OOB_POLICIES:
        raise ValueError(
            f"out_of_bounds_policy must be 'clip' or 'error'; got {policy!r}"
        )
    if len(shape) < 2:
        raise ValueError("DETECTIONS artifacts require reference shape=(H,W)")
    height = int(shape[0])
    width = int(shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid DETECTIONS reference shape={shape}")

    clipped_records: list[dict[str, Any]] = []
    for index, det in enumerate(detections):
        for name, value in (
            ("x", det.x),
            ("y", det.y),
            ("w", det.w),
            ("h", det.h),
            ("score", det.score),
        ):
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Detection.{name} must be numeric; got {value!r}") from exc
            if not math.isfinite(numeric):
                raise ValueError(f"Detection.{name} must be finite; got {value!r}")
            setattr(det, name, numeric)

        if det.w <= 0 or det.h <= 0:
            raise ValueError(f"Detection w and h must be > 0; got w={det.w}, h={det.h}")
        if not (0.0 <= det.score <= 1.0):
            raise ValueError(f"Detection score must be in [0, 1]; got {det.score}")
        if not isinstance(det.class_id, str) or not det.class_id.strip():
            raise ValueError("Detection class_id must be a non-empty string")

        x2 = det.x + det.w
        y2 = det.y + det.h
        out_of_bounds = det.x < 0 or det.y < 0 or x2 > width or y2 > height
        if not out_of_bounds:
            continue

        if policy == "error":
            raise ValueError(
                f"Detection box extends outside image [0,{width}]x[0,{height}]: "
                f"xywh=({det.x}, {det.y}, {det.w}, {det.h})"
            )

        original = {"x": det.x, "y": det.y, "w": det.w, "h": det.h}
        cx1 = max(0.0, min(det.x, float(width)))
        cy1 = max(0.0, min(det.y, float(height)))
        cx2 = max(0.0, min(x2, float(width)))
        cy2 = max(0.0, min(y2, float(height)))
        cw = cx2 - cx1
        ch = cy2 - cy1
        if cw <= 0 or ch <= 0:
            raise ValueError(
                f"Detection box is fully outside image after clip; original={original}"
            )
        det.x, det.y, det.w, det.h = cx1, cy1, cw, ch
        clipped_records.append(
            {
                "index": index,
                "original": original,
                "clipped": {"x": det.x, "y": det.y, "w": det.w, "h": det.h},
            }
        )
    return clipped_records


@dataclass
class TypedArtifact:
    kind: ArtifactKind
    data: np.ndarray | None = None
    detections: list[Detection] | None = None
    dtype: str = "uint8"
    shape: tuple[int, ...] = ()
    color_space: str = "bgr"
    value_range: tuple[float, float] = (0.0, 255.0)
    spatial_transform: SpatialTransform = field(default_factory=SpatialTransform)
    pixel_spacing: tuple[float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.metadata = dict(self.metadata or {})
        self._normalize_and_validate()

    def _normalize_and_validate(self) -> None:
        if self.kind == ArtifactKind.DETECTIONS:
            if self.data is not None:
                raise ValueError("DETECTIONS artifacts must set data=None (preview is separate)")
            if self.detections is None:
                self.detections = []
            self.dtype = "detections"
            self.color_space = "detections"
            if not self.shape:
                raise ValueError("DETECTIONS artifacts require reference shape=(H,W)")
            self.shape = tuple(int(x) for x in self.shape)
            self.value_range = (0.0, 1.0)
            policy = str(self.metadata.get("out_of_bounds_policy", "error"))
            self.metadata["out_of_bounds_policy"] = policy
            clipped = validate_detections(self.detections, self.shape, policy)
            if clipped:
                self.metadata["clipped_detections"] = clipped
            return

        if self.data is None:
            raise ValueError(f"{self.kind.value} artifact requires ndarray data")

        arr = np.asarray(self.data)
        self.data = arr
        self.dtype = str(arr.dtype)
        self.shape = tuple(int(x) for x in arr.shape)
        finite = np.isfinite(arr) if np.issubdtype(arr.dtype, np.floating) else None
        if finite is not None and not bool(np.all(finite)):
            policy = str(self.metadata.get("nan_inf_policy", "reject"))
            nan_count = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
            inf_count = int(np.isinf(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
            self.metadata["nan_inf_detected"] = True
            self.metadata["nan_count"] = nan_count
            self.metadata["inf_count"] = inf_count
            if policy == "allow":
                raise ValueError(
                    "nan_inf_policy=allow is forbidden; use reject or replace_zero"
                )
            if policy not in _VALID_NAN_INF_POLICIES:
                raise ValueError(
                    f"nan_inf_policy must be 'reject' or 'replace_zero'; got {policy!r}"
                )
            if policy == "reject":
                raise ValueError(
                    f"{self.kind.value} contains NaN/Inf; set metadata nan_inf_policy="
                    "'replace_zero' to accept with zero substitution"
                )
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            self.data = arr
            self.metadata["nan_inf_policy"] = "replace_zero"
            self.metadata["nan_inf_replaced_count"] = int(nan_count + inf_count)
        else:
            self.metadata.setdefault("nan_inf_detected", False)

        if arr.size == 0:
            self.value_range = (0.0, 0.0)
        else:
            self.value_range = (float(np.min(arr)), float(np.max(arr)))

        if self.kind == ArtifactKind.MASK_BINARY:
            uniq = {int(v) for v in np.unique(arr).tolist()}
            allowed = {MASK_BACKGROUND, MASK_FOREGROUND}
            if not uniq.issubset(allowed):
                raise ValueError(
                    f"MASK_BINARY only allows values {sorted(allowed)}; got {sorted(uniq)}"
                )
            self.color_space = "mask"
            if not np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.uint8:
                raise ValueError("MASK_BINARY requires integer/uint8 dtype")

        elif self.kind == ArtifactKind.LABEL_MAP:
            if not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"LABEL_MAP requires integer dtype; got {arr.dtype}")
            self.color_space = "label"

        elif self.kind in {ArtifactKind.EDGE_RESPONSE, ArtifactKind.VESSELNESS_MAP}:
            if not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(
                    f"{self.kind.value} requires float dtype by invariant; got {arr.dtype}"
                )
            self.color_space = "edge" if self.kind == ArtifactKind.EDGE_RESPONSE else "vesselness"

        elif self.kind == ArtifactKind.IMAGE_GRAY:
            if arr.ndim != 2:
                raise ValueError(f"IMAGE_GRAY requires 2D array; got shape {arr.shape}")
            self.color_space = "gray"

        elif self.kind == ArtifactKind.IMAGE_COLOR:
            if arr.ndim != 3 or arr.shape[2] not in (3, 4):
                raise ValueError(f"IMAGE_COLOR requires HxWx3/4; got shape {arr.shape}")
            self.color_space = self.color_space or "bgr"

        # Metadata must not contradict derived fields
        if "declared_dtype" in self.metadata and str(self.metadata["declared_dtype"]) != self.dtype:
            raise ValueError("metadata declared_dtype contradicts data.dtype")
        if "declared_shape" in self.metadata:
            declared = tuple(int(x) for x in self.metadata["declared_shape"])
            if declared != self.shape:
                raise ValueError("metadata declared_shape contradicts data.shape")

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "color_space": self.color_space,
            "value_range": [self.value_range[0], self.value_range[1]],
            "spatial_transform": self.spatial_transform.to_dict(),
            "pixel_spacing": list(self.pixel_spacing) if self.pixel_spacing else None,
            "metadata": dict(self.metadata),
            "detections": [d.to_dict() for d in (self.detections or [])],
        }


def artifact_from_ndarray(
    image: np.ndarray,
    *,
    kind: ArtifactKind = ArtifactKind.IMAGE_COLOR,
    color_space: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> TypedArtifact:
    arr = np.asarray(image)
    meta = dict(metadata or {})
    if kind == ArtifactKind.IMAGE_COLOR and arr.ndim == 2:
        kind = ArtifactKind.IMAGE_GRAY
        color_space = color_space or "gray"
    if kind in {ArtifactKind.EDGE_RESPONSE, ArtifactKind.VESSELNESS_MAP}:
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
    if kind == ArtifactKind.MASK_BINARY:
        # Normalize common 0/1 masks to 0/255 for invariant compliance
        uniq = set(int(v) for v in np.unique(arr).tolist())
        if uniq <= {0, 1}:
            arr = np.where(arr > 0, np.uint8(MASK_FOREGROUND), np.uint8(MASK_BACKGROUND))
        else:
            arr = arr.astype(np.uint8, copy=False)
    if color_space is None:
        defaults = {
            ArtifactKind.IMAGE_GRAY: "gray",
            ArtifactKind.MASK_BINARY: "mask",
            ArtifactKind.LABEL_MAP: "label",
            ArtifactKind.EDGE_RESPONSE: "edge",
            ArtifactKind.VESSELNESS_MAP: "vesselness",
            ArtifactKind.IMAGE_COLOR: "bgr",
        }
        color_space = defaults.get(kind, "bgr")
    hw = (int(arr.shape[0]), int(arr.shape[1])) if arr.ndim >= 2 else (0, 0)
    return TypedArtifact(
        kind=kind,
        data=arr,
        color_space=color_space,
        spatial_transform=SpatialTransform.identity(hw),
        metadata=meta,
    )


def artifact_from_detections(
    detections: list[Detection],
    *,
    reference_shape: tuple[int, int],
    metadata: dict[str, Any] | None = None,
    out_of_bounds_policy: str = "error",
) -> TypedArtifact:
    """Create DETECTIONS artifact. Preview must NOT be stored in data."""
    meta = dict(metadata or {})
    meta["out_of_bounds_policy"] = out_of_bounds_policy
    return TypedArtifact(
        kind=ArtifactKind.DETECTIONS,
        data=None,
        detections=list(detections),
        shape=reference_shape,
        metadata=meta,
    )
