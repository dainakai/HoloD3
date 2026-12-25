"""Optional MinIP schedule with two directly propagated fields per five interior planes."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from holod3.acquisition import AcquisitionConfig
from holod3.minip_interpolation import ProjectionStep, check_sampling, propagation_band

TAPS = 56
HALF_BAND = 0.996
# More direct samples near each edge keep all the remaining fits well conditioned.
_BOUNDARY = (1, 3, 4, 8, 13, 18, 23, 28, 33, 38, 43, 459, 464, 469, 473, 478, 484, 489, 494, 496, 498, 504, 506, 508, 509, 511)
_ANCHORS = tuple(sorted({i for i in range(512) if i % 5 in (0, 2)}.union(_BOUNDARY)))


class CosetPlan(NamedTuple):
    steps: tuple[ProjectionStep, ...]
    # Each sliding window reconstructs targets in [ptr[w], ptr[w+1]).
    ptr: tuple[int, ...]
    rows: tuple[int, ...]
    offsets: np.ndarray
    weights: np.ndarray


def coset_capacity(config: AcquisitionConfig, budget_mib: int, available_bytes: int) -> int:
    if (
        check_sampling(config) != 512 or config.optics.slice_count != 1024
        or config.optics.image_size_px != 1024 or config.reconstruction.fft_padding_side != 1536
    ):
        raise ValueError("56-tap MinIP requires 1024 slices, a 1024 px sensor and 1536 px FFT padding")
    required = len(_ANCHORS) * config.optics.image_size_px**2 * 8
    if type(budget_mib) is not int or budget_mib * 1024**2 < required:
        raise ValueError("56-tap MinIP requires a buffer budget of at least 1848 MiB")
    if available_bytes < required:
        raise ValueError("Insufficient free CUDA memory for 56-tap MinIP")
    return len(_ANCHORS)


@lru_cache(maxsize=1)
def coset_plan() -> CosetPlan:
    """Fit each distinct window once, using only the prescribed propagation grid."""
    anchors = np.array(_ANCHORS)
    missing = np.setdiff1d(np.arange(512), anchors)
    starts = np.clip(anchors.searchsorted(missing) - TAPS // 2, 0, len(anchors) - TAPS)
    ptr = np.r_[0, np.cumsum(np.bincount(starts, minlength=len(anchors) - TAPS + 1))]
    patterns = {}
    rows = []
    for target, start in zip(missing, starts, strict=True):
        key = tuple(anchors[start:start + TAPS] - target)
        rows.append(patterns.setdefault(key, len(patterns)))
    offsets = np.array(list(patterns))
    # Fit a constant response after removing the carrier. Real weights give
    # conjugate symmetry, so only the positive half-band needs to be sampled.
    theta = HALF_BAND / 2 * (np.cos(np.arange(256) * np.pi / 255) + 1)
    radius = int(abs(offsets).max())
    angles = np.outer(theta, np.arange(-radius, radius + 1))
    basis = np.vstack([np.cos(angles), np.sin(angles)]).T.copy()
    target_response = np.r_[np.ones(len(theta)), np.zeros(len(theta))]
    weights = np.empty(offsets.shape, dtype=np.float64)
    for i, pattern in enumerate(offsets):
        matrix = basis[pattern + radius].T
        try:
            coeff = np.linalg.lstsq(matrix, target_response, rcond=5e-9)[0]
        except np.linalg.LinAlgError as exc:
            raise ValueError("Could not solve 56-tap MinIP fit") from exc
        residual = np.einsum("ij,j->i", matrix, coeff) - target_response
        if not (abs(coeff).sum() < 3.5 and np.max(np.hypot(*np.split(residual, 2))) < 1e-7):
            raise ValueError("Unstable 56-tap MinIP interpolation coefficients")
        weights[i] = coeff
    offsets.flags.writeable = weights.flags.writeable = False
    # All fields fit in the workspace. Launch a single interpolation kernel at the last plane.
    steps = [ProjectionStep(i, int(d), 0, 0) for i, d in enumerate(np.diff(anchors))]
    steps.append(ProjectionStep(len(anchors) - 1, 0, 0, len(missing)))
    return CosetPlan(tuple(steps), tuple(ptr.tolist()), tuple(rows), offsets, weights)


def coset_coefficients(step: torch.Tensor) -> np.ndarray:
    centre, band = propagation_band(step)
    if band > HALF_BAND:
        raise ValueError("Propagation bandwidth exceeds the 56-tap MinIP fit")
    plan = coset_plan()
    return (plan.weights * np.exp(-1j * plan.offsets * centre)).astype(np.complex64)
