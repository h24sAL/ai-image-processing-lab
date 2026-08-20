"""Registered converters between artifact kinds (research_strict only)."""

from __future__ import annotations

from typing import Callable

from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.types import TypedArtifact, artifact_from_ndarray
from app.core.image_utils import ensure_grayscale, ensure_uint8, to_bgr

Converter = Callable[[TypedArtifact], TypedArtifact]

_REGISTRY: dict[tuple[ArtifactKind, ArtifactKind], Converter] = {}


def register_converter(src: ArtifactKind, dst: ArtifactKind):
    def decorator(fn: Converter) -> Converter:
        _REGISTRY[(src, dst)] = fn
        return fn

    return decorator


def can_convert(src: ArtifactKind, dst: ArtifactKind) -> bool:
    return src == dst or (src, dst) in _REGISTRY


def convert_artifact(artifact: TypedArtifact, dst: ArtifactKind) -> TypedArtifact:
    if artifact.kind == dst:
        return artifact
    key = (artifact.kind, dst)
    if key not in _REGISTRY:
        raise ValueError(f"No registered converter from {artifact.kind.value} to {dst.value}")
    return _REGISTRY[key](artifact)


@register_converter(ArtifactKind.IMAGE_COLOR, ArtifactKind.IMAGE_GRAY)
def _color_to_gray(artifact: TypedArtifact) -> TypedArtifact:
    gray = ensure_grayscale(artifact.data)
    return artifact_from_ndarray(gray, kind=ArtifactKind.IMAGE_GRAY, metadata={"converted_from": "IMAGE_COLOR"})


@register_converter(ArtifactKind.IMAGE_GRAY, ArtifactKind.IMAGE_COLOR)
def _gray_to_color(artifact: TypedArtifact) -> TypedArtifact:
    return artifact_from_ndarray(
        to_bgr(artifact.data),
        kind=ArtifactKind.IMAGE_COLOR,
        metadata={"converted_from": "IMAGE_GRAY"},
    )


@register_converter(ArtifactKind.MASK_BINARY, ArtifactKind.IMAGE_GRAY)
def _mask_to_gray(artifact: TypedArtifact) -> TypedArtifact:
    return artifact_from_ndarray(
        ensure_grayscale(artifact.data),
        kind=ArtifactKind.IMAGE_GRAY,
        metadata={"converted_from": "MASK_BINARY"},
    )


# No VESSELNESS/EDGE/LABEL → IMAGE_* converters: those are lossy (preview-only).
# Threshold/edge consumers must accept VESSELNESS_MAP / EDGE_RESPONSE directly.


# Compatibility-only helpers (not registered for research_strict lossy paths)
def lossy_float_to_uint8_preview(arr: np.ndarray) -> np.ndarray:
    return ensure_uint8(arr)
