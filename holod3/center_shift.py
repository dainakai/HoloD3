"""Combine detections for the two stride-two phases without a second set of weights."""

from __future__ import annotations

import numpy as np


def _neighbors(a: np.ndarray, b: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate pairs within a radius. Only enumerate nearby x intervals."""
    order = np.argsort(b[:, 0])
    x = b[order, 0].astype(np.float64)
    query = a[:, 0].astype(np.float64)
    start = np.searchsorted(x, query - radius)
    width = np.searchsorted(x, query + radius, side="right") - start
    left = np.repeat(np.arange(len(a)), width)
    right = order[(start - np.cumsum(width) + width)[left] + np.arange(len(left))]
    diff = a[left, :2].astype(np.float64) - b[right, :2]
    dist = np.hypot(diff[:, 0], diff[:, 1])
    keep = dist <= radius
    return left[keep], right[keep], dist[keep]


def _nearest(size: int, ii: np.ndarray, jj: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Choose the nearest detection with a stable tie break (highest score first)."""
    d = np.full(size, np.inf)
    np.minimum.at(d, ii, distances)
    tied = d[ii] == distances
    index = np.full(size, np.iinfo(np.intp).max, dtype=np.intp)
    np.minimum.at(index, ii[tied], jj[tied])
    return index


def _shared(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i, j, d = _neighbors(a, b, 7.0)
    size = np.minimum(a[i, 2:4].mean(axis=1), b[j, 2:4].mean(axis=1))
    keep = (_nearest(len(a), i, j, d)[i] == j) & (_nearest(len(b), j, i, d)[j] == i)
    keep &= d <= np.clip(0.33 * size, 2.5, 7.0)
    return i[keep], j[keep]


def merge_shifted(original: np.ndarray, translated: np.ndarray, size: int) -> np.ndarray:
    """Fuse calibrated XYWH+score rows. Both inputs are in the original network coordinates."""

    def interior(rows: np.ndarray, margin: float) -> np.ndarray:
        return np.minimum(rows[:, :2], size - rows[:, :2]).min(axis=1) >= margin

    primary = interior(original, 16.0) & (original[:, 4] >= 0.02)
    if size <= 48:
        return original.copy()
    a = original[primary]
    b = translated[interior(translated, 16.0) & (translated[:, 4] >= 0.02)]
    i, j = _shared(a, b)
    u, v = a[i], b[j]
    fraction = u[:, 4:5] / (u[:, 4:5] + v[:, 4:5])
    pairs = fraction * u + (1.0 - fraction) * v
    pairs[:, 4] = 0.5 * (u[:, 4] + v[:, 4])
    # A high-confidence object can still be real if it falls between cells in one view.
    left, right = np.ones(len(a), bool), np.ones(len(b), bool)
    left[i], right[j] = False, False
    separate = np.concatenate((a[left], b[right]))
    separate[:, 4] *= 0.5
    # Use the first view alone at the perimeter. The shifted input loses
    # the last column and row, so a missing match there is uninformative.
    unchanged = ~(interior(original, 24.0) & (original[:, 4] >= 0.02))
    merged = np.concatenate((pairs[interior(u, 24.0)], separate[interior(separate, 24.0)], original[unchanged]))
    merged = merged[np.argsort(-merged[:, 4], kind="stable")]
    # Suppress duplicate centers in the union. Keep nearby but separate particles.
    u, v, _ = _neighbors(merged, merged, 1.7)
    keep = np.ones(len(merged), bool)
    ordered = u < v
    for a_idx, b_idx in zip(u[ordered], v[ordered], strict=True):
        if keep[a_idx]:
            keep[b_idx] = False
    out = merged[keep]
    # Translated coordinates can extend one pixel beyond the original top or left edge.
    half = 0.5 * out[:, 2:4]
    clip = ((out[:, :2] - half < 0.0) | (out[:, :2] + half > size)).any(axis=1)
    lo = np.maximum(out[clip, :2] - half[clip], 0.0)
    hi = np.minimum(out[clip, :2] + half[clip], float(size))
    out[clip, :2] = (hi + lo) * 0.5
    out[clip, 2:4] = hi - lo
    return out
