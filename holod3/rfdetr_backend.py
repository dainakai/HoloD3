"""RF-DETR Large inference for the single-class, 600-query particle checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_rfdetr(weights: Path, device: str) -> Any:
    try:
        from rfdetr import RFDETR
    except ModuleNotFoundError as exc:
        if exc.name != "rfdetr":
            raise
        raise RuntimeError(
            "RF-DETR requires the rfdetr extra. Use uv run --extra rfdetr or install holod3[rfdetr]."
        ) from exc

    model = RFDETR.from_checkpoint(
        weights,
        device=f"cuda:{device}" if device.isdigit() else device,
        resolution=1024,
        num_queries=600,
        num_select=600,
        group_detr=5,
    )
    if model.model_config.num_classes != 1 or model.model_config.model_name != "RFDETRLarge":
        raise ValueError("Expected a single-class RF-DETR Large particle checkpoint.")
    return model


def particle_boxes(
    result: Any, *, confidence: float, iou: float, max_detections: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Suppress duplicate queries without merging nearby particles with distinct centers."""
    boxes = np.asarray(result.xyxy, dtype=np.float64)
    scores = np.asarray(result.confidence)
    # The single-class model can also return its background slot at low thresholds.
    valid = (
        (np.asarray(result.class_id) == 0)
        & (scores >= confidence)
        & np.isfinite(scores)
        & np.isfinite(boxes).all(axis=1)
        & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    )
    order = np.argsort(-scores[valid], kind="stable")
    boxes, scores = boxes[valid][order], scores[valid][order]
    size = boxes[:, 2:] - boxes[:, :2]
    centers = boxes[:, :2] + size * 0.5
    areas = size[:, 0] * size[:, 1]
    sides = size.max(axis=1)
    # Only close centers can be duplicates. Compute overlaps for those pairs.
    dx = centers[:, None, 0] - centers[None, :, 0]
    dy = centers[:, None, 1] - centers[None, :, 1]
    close = dx * dx + dy * dy <= (0.35 * np.minimum(sides[:, None], sides[None, :])) ** 2
    a, b = np.nonzero(np.triu(close, k=1))
    overlap = np.minimum(boxes[a, 2:], boxes[b, 2:]) - np.maximum(boxes[a, :2], boxes[b, :2])
    intersection = np.maximum(overlap, 0).prod(axis=1)
    duplicate = (intersection >= iou * (areas[a] + areas[b] - intersection)) | (
        intersection >= 0.90 * np.minimum(areas[a], areas[b])
    )
    suppressed = np.zeros(len(scores), dtype=bool)
    for first, second in zip(a[duplicate], b[duplicate], strict=True):
        if not suppressed[first]:
            suppressed[second] = True
    keep = np.flatnonzero(~suppressed)[:max_detections]
    return boxes[keep], scores[keep], np.zeros(len(keep), dtype=np.int64)
