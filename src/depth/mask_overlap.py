"""Describe the two projected disks and the portions of their phase masks that do not overlap."""
from __future__ import annotations

import numpy as np

ENVELOPE = ("iou", "det", "seg", "offset", "max_size", "relative_size", "min_size", "area_ratio")
DISK = ("iou", "iou_delta", "det_delta", "seg_delta", "edge_fit", "edge_error", "inside", "radius_offset")
OVERLAP = ("shared", "jaccard", "shared_in", "union_in", "union_det", "union_seg", "union_error")
EXPOSED = (
    "area", "hidden", "in_box", "ex_in", "box_share", "box_ex_share",
    "det", "seg", "det_delta", "seg_delta", "toward_det", "toward_seg",
)
COLUMNS = (
    *(f"envelope_{field}" for field in ENVELOPE),
    *(f"{side}_disk_{field}" for side in ("first", "second") for field in DISK),
    *(f"mask_{field}" for field in OVERLAP),
    *(f"{side}_exposed_{field}" for side in ("first", "second") for field in EXPOSED),
)


def distance(x: np.ndarray) -> np.ndarray:
    """Evaluate the same two squared coordinates and one sum as the Euclidean norm."""
    return np.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])


def _envelope(
    xy: np.ndarray, seg: np.ndarray, wh: np.ndarray,
    p: np.ndarray, q: np.ndarray, r: np.ndarray, s: np.ndarray,
) -> list[np.ndarray]:
    """Compare the detector box to boxes enclosing both disks or just one."""
    wh = wh.clip(0.1)
    low = np.minimum(p - r[:, :, None], q - s[:, :, None])
    high = np.maximum(p + r[:, :, None], q + s[:, :, None])
    extent = (high - low).clip(0.1)
    mid = (low + high) * 0.5
    box_area = wh.prod(2)
    extent_area = extent.prod(2)
    lower, upper = xy - wh * 0.5, xy + wh * 0.5

    def intersection(a, b):
        length = np.minimum(b, upper) - np.maximum(a, lower)
        return length.clip(0).prod(2)

    cover = intersection(low, high)
    iou = cover / (box_area + extent_area - cover).clip(0.01)
    detectors, segments = distance(mid - xy), distance(mid - seg)
    values = [
        iou, detectors, segments, distance((mid - xy) / wh), abs(extent - wh).max(2),
        distance(extent / wh - 1), abs(extent - wh).min(2), extent_area / box_area,
    ]
    for centre, radius in ((p, r), (q, s)):
        rad = radius[:, :, None]
        offset = abs(centre - xy)
        outer = abs(offset + rad - wh * 0.5)
        inner = abs(offset - rad + wh * 0.5)
        area = intersection(centre - rad, centre + rad)
        single = area / (4 * radius**2 + box_area - area).clip(0.01)
        centre_distance = distance(centre - xy)
        values.extend([
            single, single - iou, centre_distance - detectors, distance(centre - seg) - segments,
            np.minimum(outer, inner).max(2), np.maximum(outer, inner).mean(2),
            (offset < rad).sum(2), centre_distance / radius.clip(0.1),
        ])
    return values


def _box_coverage(xy: np.ndarray, wh: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return the fraction of each 4 x 4 pixel mask cell inside the subpixel detector box."""
    def fraction(offset, size):
        a = np.minimum(offset + 2, size * 0.5)
        b = np.maximum(offset - 2, -size * 0.5)
        return ((a - b) * 0.25).clip(0, 1).astype(np.float32)

    x = fraction(axis - xy[:, 0, None], wh[:, 0, None])
    y = fraction(axis - xy[:, 1, None], wh[:, 1, None])
    return y[:, None, :, None] * x[:, None, None, :]


def overlap_features(
    xy: np.ndarray, seg: np.ndarray, wh: np.ndarray, p: np.ndarray, q: np.ndarray,
    r: np.ndarray, s: np.ndarray, first: np.ndarray, second: np.ndarray,
) -> np.ndarray:
    """Measure both rival pairs in the common 64 x 64 crop. All inputs come from the detector and the phase head."""
    if first.shape != (len(xy), 2, 16, 16) or second.shape != first.shape:
        raise ValueError("Expected two pairs of phase masks per detection")
    if any(not np.all((x >= 0) & (x <= 1)) for x in (first, second)):
        raise ValueError("Expected finite phase mask probabilities")
    values = _envelope(xy, seg, wh, p, q, r, s)
    origin = np.rint(seg - 32)
    axis = np.arange(16, dtype=np.float32) * 4 + 1.5
    box = _box_coverage((xy - origin)[:, 0], wh[:, 0], axis)

    def area(mask):
        return mask.sum((2, 3))

    def centroid(mask, mass):
        weighted = np.stack([mask.sum(2) @ axis, mask.sum(3) @ axis], axis=2)
        return weighted / mass.clip(1e-6)[:, :, None] + origin

    shared = first * second
    union = first + second - shared
    common_area = area(shared)
    total = area(union)
    mid = centroid(union, total)
    values.extend([
        common_area, common_area / total.clip(1e-6), area(shared * box) / common_area.clip(1e-6),
        area(union * box) / total.clip(1e-6), distance(mid - xy), distance(mid - seg), abs(total * 16 - wh.prod(2)),
    ])
    box_area = area(box).clip(1e-5)
    for centre, mask in ((p, first), (q, second)):
        exposed = (mask - shared).clip(0)
        unique = area(exposed)
        point = centroid(exposed, unique)
        det_distance = distance(point - xy)
        seg_distance = distance(point - seg)
        weight = area(mask).clip(1e-6)
        covered = area(mask * box)
        visible = area(exposed * box)
        values.extend([
            unique, common_area / weight, covered / weight, visible / unique.clip(1e-6),
            covered / box_area, visible / box_area, det_distance, seg_distance,
            det_distance - distance(centre - xy), seg_distance - distance(centre - seg),
            ((point - centre) * (xy - centre)).sum(2), ((point - centre) * (seg - centre)).sum(2),
        ])
    return np.stack(values, axis=2).astype(np.float32)
