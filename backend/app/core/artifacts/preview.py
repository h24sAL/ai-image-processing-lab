"""Derive uint8 BGR previews from typed artifacts (display only)."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.artifacts.kinds import ArtifactKind
from app.core.artifacts.types import TypedArtifact
from app.core.image_utils import ensure_uint8, to_bgr


def artifact_to_preview_bgr(artifact: TypedArtifact) -> np.ndarray:
    """Convert raw artifact to a uint8 BGR image for API base64 / UI."""
    if artifact.kind == ArtifactKind.DETECTIONS:
        if artifact.data is not None:
            return ensure_uint8(to_bgr(artifact.data))
        h, w = artifact.shape[:2] if len(artifact.shape) >= 2 else (64, 64)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        for det in artifact.detections or []:
            x, y, bw, bh = int(det.box.x), int(det.box.y), int(det.box.w), int(det.box.h)
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 220, 120), 2)
        return canvas

    if artifact.data is None:
        return np.zeros((64, 64, 3), dtype=np.uint8)

    data = artifact.data
    if artifact.kind == ArtifactKind.VESSELNESS_MAP:
        arr = np.asarray(data, dtype=np.float64)
        vmax = float(arr.max()) if arr.size else 0.0
        if vmax > 1e-12:
            arr = arr / vmax
        return to_bgr(ensure_uint8(arr))

    if artifact.kind == ArtifactKind.LABEL_MAP:
        labels = np.asarray(data)
        if labels.ndim == 3:
            labels = labels[:, :, 0]
        colored = np.zeros((*labels.shape[:2], 3), dtype=np.uint8)
        for label in np.unique(labels):
            if int(label) <= 0:
                continue
            mask = labels == label
            colored[mask] = (
                (37 * int(label)) % 255,
                (17 * int(label)) % 255,
                (97 * int(label)) % 255,
            )
        return colored

    if artifact.kind in {
        ArtifactKind.EDGE_RESPONSE,
        ArtifactKind.MASK_BINARY,
        ArtifactKind.IMAGE_GRAY,
    }:
        arr = np.asarray(data)
        if arr.dtype != np.uint8:
            arr = ensure_uint8(arr)
        return to_bgr(arr)

    return ensure_uint8(to_bgr(data))


def ndarray_for_legacy_ops(artifact: TypedArtifact) -> np.ndarray:
    """Provide an ndarray suitable for algorithms that still expect images."""
    if artifact.kind == ArtifactKind.DETECTIONS:
        if artifact.data is not None:
            return ensure_uint8(to_bgr(artifact.data))
        return artifact_to_preview_bgr(artifact)
    if artifact.data is None:
        raise ValueError(f"Artifact {artifact.kind} has no array data")
    if artifact.kind in {ArtifactKind.VESSELNESS_MAP, ArtifactKind.EDGE_RESPONSE}:
        return np.asarray(artifact.data)
    if artifact.kind == ArtifactKind.LABEL_MAP:
        return np.asarray(artifact.data)
    if artifact.kind == ArtifactKind.IMAGE_GRAY and artifact.data.ndim == 2:
        return artifact.data
    return artifact.data
