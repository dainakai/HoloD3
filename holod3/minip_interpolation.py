"""Optional interpolation of intermediate complex fields during MinIP preparation."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

from holod3.acquisition import AcquisitionConfig

TAPS = 32
RING = 64
CAPACITIES = (RING, 128, 256)


class ProjectionStep(NamedTuple):
    """One direct inverse FFT and the windows completed by that field."""

    slot: int
    advance: int
    first_window: int
    windows: int


def buffer_capacity(planes: int, size: int, budget_mib: int, available_bytes: int) -> int:
    """Select a ring that fits after reserving space for the camera cache and FFT workspaces."""
    if type(budget_mib) is not int or budget_mib < 0 or planes < 1 or size < 1:
        raise ValueError("Invalid MinIP interpolation buffer settings")
    field_bytes = size**2 * 8
    # Zero preserves the original 64-field allocation for any sensor size.
    budget = budget_mib * 1024**2 if budget_mib else RING * field_bytes
    if budget < RING * field_bytes:
        raise ValueError("MinIP interpolation budget is too small for 64 fields")
    anchors = (planes + 1) // 2
    for capacity in reversed(CAPACITIES):
        if capacity <= max(RING, anchors) and capacity * field_bytes <= min(budget, available_bytes):
            return capacity
    raise ValueError("Insufficient free CUDA memory for MinIP interpolation")


def projection_steps(planes: int, capacity: int = RING) -> list[ProjectionStep]:
    """Use direct transforms at both boundaries. Never extrapolate an incomplete window."""
    if planes < 1:
        raise ValueError("Expected at least one MinIP plane")
    if type(capacity) is not int or capacity not in CAPACITIES:
        raise ValueError("Unsupported MinIP interpolation capacity")
    anchors = (planes + 1) // 2
    first = plane = 0
    steps = []
    while plane < planes:
        index, odd = divmod(plane, 2)
        # The window starting at k interpolates position 2*k + TAPS - 1
        # from the evenly spaced fields at 2*k, 2*k + 2, ..., 2*k + 62.
        skip_next = not odd and TAPS // 2 - 1 <= index < anchors - TAPS // 2
        advance = 2 if skip_next else 1
        count = 0
        if not odd and (index + 1 == anchors or index + 1 - first == capacity):
            count = max(0, index + 2 - TAPS - first)
        steps.append(ProjectionStep(-1 if odd else index % capacity, advance if plane + 1 < planes else 0, first, count))
        first += count
        plane += advance
    return steps


def propagation_band(step: torch.Tensor) -> tuple[float, float]:
    """Check every bin and return the carrier and guarded half-band in radians per depth step."""
    if step.ndim != 2 or step.shape[0] != step.shape[1] or step.shape[0] % 2 or step.numel() < 4:
        raise ValueError("Expected an even square transfer function")
    middle = step.shape[0] // 2
    dc = complex(step[0, 0].item())
    edge = complex(step[middle, middle].item())
    if not abs(abs(dc) - 1) < 1e-5 or not abs(abs(edge) - 1) < 1e-5:
        raise ValueError("Invalid propagation amplitude")
    span = float(np.angle(edge / dc))
    if not 1.98 < span < 2.0:
        raise ValueError("Unsupported propagation bandwidth")
    # Within this range the relative phase does not wrap around pi. Check
    # every bin in case of a modified transfer or an incompatible grid.
    delta = torch.angle(step / dc)
    in_band = (delta >= -0.00025) & (delta <= span + 0.00025) & ((step.abs() - 1).abs() < 1e-5)
    if not in_band.all():
        raise ValueError("Transfer contains frequencies outside the interpolation band")
    return np.angle(dc) + span / 2, span / 2 + 0.00025


def interpolation_weights(step: torch.Tensor) -> np.ndarray:
    """Fit the complex propagator over its observed angular bandwidth, including the carrier."""
    centre, band = propagation_band(step)
    # After centring, combine symmetric pairs at offsets +/-1, +/-3, ...
    # and approximate unit response using real cosine coefficients.
    theta = np.linspace(0, band, 4097)
    basis = 2 * np.cos(theta[:, None] * np.arange(1, TAPS, 2))
    half = np.linalg.lstsq(basis, np.ones(len(theta)), rcond=None)[0]
    if not np.max(np.abs(basis @ half - 1)) < 1e-8:
        raise ValueError("Inaccurate MinIP interpolation coefficients")
    phase = np.exp(-1j * np.arange(1 - TAPS, TAPS, 2) * centre)
    return (np.concatenate((half[::-1], half)) * phase).astype(np.complex64)


def check_sampling(config: AcquisitionConfig) -> int:
    """Return the dense plane count only for the validated optical sampling."""
    optics, settings = config.optics, config.reconstruction
    # Both modes use the same propagation transfer after forming the input wavefront.
    config.validate_camera_mode()
    if (
        settings.minip_slice_step != 2 or optics.wavelength_um != 0.6328
        or optics.slice_spacing_um != 100 or optics.pixel_pitch_um != 10
    ):
        raise ValueError("MinIP interpolation requires step 2, 0.6328 um wavelength, 10 um pixels and 100 um spacing")
    side = settings.fft_padding_side
    if isinstance(optics.image_size_px, tuple):
        raise ValueError("Use direct MinIP for rectangular images")
    if side % 2 or not (1 <= optics.image_size_px <= side <= math.isqrt(2**31 - 1)):
        raise ValueError("MinIP interpolation requires an even padded side within CUDA indexing limits")
    planes = len(range(0, optics.slice_count, settings.minip_slice_step))
    if planes < 2 * TAPS - 1:
        raise ValueError("MinIP interpolation requires at least 63 projection planes")
    return planes
