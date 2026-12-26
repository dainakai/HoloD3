"""Coordinates for applying the reference phase-overlap models to another acquisition."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from holod3.acquisition import GABOR_MODEL_WARNING, OpticsConfig

REFERENCE_PITCH = 10.0
REFERENCE_WAVELENGTH = 0.6328
REFERENCE_SPACING = 100.0
STRIDE = 16


def model_domain_warning(mode: str, scaled: bool) -> str | None:
    parts = [GABOR_MODEL_WARNING] if mode == "single_gabor" else []
    if scaled:
        parts.append("Experimental optical scaling. Verify accuracy on your own images before measuring a series.")
    return " ".join(parts) or None


def reference_grid(optics: OpticsConfig) -> bool:
    return (
        optics.image_size_px == optics.slice_count == 1024
        and math.isclose(optics.wavelength_um, REFERENCE_WAVELENGTH, rel_tol=1e-6)
        and math.isclose(optics.pixel_pitch_um, REFERENCE_PITCH)
        and math.isclose(optics.slice_spacing_um, REFERENCE_SPACING)
    )


@dataclass(frozen=True)
class PhaseGrid:
    """One-based model indices start at the actual first acquisition plane.

    The paraxial invariant wavelength * distance / pitch**2 sets the model unit.
    Propagation still uses the physical angular spectrum of the acquisition.
    """

    optics: OpticsConfig

    def __post_init__(self) -> None:
        if self.optics.slice_count < 2:
            raise ValueError("Scaled phase overlap requires at least two reconstruction planes")
        if not all(
            math.isfinite(x) and x > 0
            for x in (
                self.xy,
                self.optics.wavelength_um,
                self.extent_um,
            )
        ):
            raise ValueError("Invalid optical scale or depth interval for phase overlap")
        if not (0 < self.spacing_um < math.inf and 1 < self.last < math.inf):
            raise ValueError("Invalid optical scale or depth interval for phase overlap")

    @property
    def xy(self) -> float:
        return self.optics.pixel_pitch_um / REFERENCE_PITCH

    @property
    def z(self) -> float:
        return self.xy * self.xy * REFERENCE_WAVELENGTH / self.optics.wavelength_um

    @property
    def spacing_um(self) -> float:
        return REFERENCE_SPACING * self.z

    @property
    def extent_um(self) -> float:
        return (self.optics.slice_count - 1) * self.optics.slice_spacing_um

    @property
    def last(self) -> float:
        return 1 + self.extent_um / self.spacing_um

    @property
    def coarse_count(self) -> int:
        # Collapse a numerically indistinguishable extra endpoint on float32 device grids.
        intervals = (self.last - 1) / STRIDE
        if round(intervals) > 0 and math.isclose(intervals, round(intervals), rel_tol=1e-7):
            return round(intervals) + 1
        return math.ceil(intervals) + 1

    def planes(self) -> list[float]:
        # The final gap is generally fractional. Never round it to an acquisition slice.
        return [1 + STRIDE * i for i in range(self.coarse_count - 1)] + [self.last]

    def check_cache(self, padding_side: int, budget_mib: int) -> None:
        """Check the complex64 stack before materializing a long scan or running a detector."""
        side = min(padding_side, self.optics.image_side + 2 * 64)
        needed = self.coarse_count * side**2 * 8
        if needed > budget_mib * 2**20:
            raise ValueError(
                f"Scaled phase overlap needs {(needed + 2**20 - 1) // 2**20} MiB of complex field cache. "
                "Reduce the depth span or increase runtime.complex_field_cache_mib."
            )

    def acquisition_slices(self, model_slices: np.ndarray) -> np.ndarray:
        mapped = 1 + (model_slices.astype(np.float64) - 1) * self.spacing_um / self.optics.slice_spacing_um
        return np.clip(mapped, 1, self.optics.slice_count)

    def summary(self) -> dict[str, float | int]:
        return {
            "xy_scale": self.xy,
            "z_scale": self.z,
            "model_spacing_um": self.spacing_um,
            "coarse_spacing_um": STRIDE * self.spacing_um,
            "coarse_planes": self.coarse_count,
            "depth_span_um": self.extent_um,
        }
