"""Coarse focus selection followed by particle-local angular-spectrum propagation."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from holod3.reconstruction import PropagationSetup

CROP = 64
HALO = 16
SIDE = CROP + 2 * HALO
RADIUS = 8  # Local search on the acquisition grid, in slices on either side.
CONTRAST_WEIGHT = 10.0


def contrast_filters(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """A bank of zero-DC disk vs surrounding annulus contrasts on 64 px crops."""
    axis = torch.arange(CROP, device=device) - (CROP - 1) / 2
    rr = axis[:, None].square() + axis[None, :].square()
    radii = torch.arange(2, 26, 2, device=device, dtype=torch.float32)
    inner = rr.flatten()[:, None] < radii.square()
    ring = (rr.flatten()[:, None] < (radii + 4).square()) & ~inner
    filters = ring / ring.sum(0) - inner / inner.sum(0)
    return filters * (radii / 10).sqrt() * CONTRAST_WEIGHT, radii


def local_phase(wavelength_um: float, pitch_um: float, device: torch.device, *, side: int = SIDE) -> torch.Tensor:
    """Phase in rad/um for backward propagation with the constant carrier removed."""
    axis = torch.fft.fftfreq(side, d=pitch_um, device=device)
    q = wavelength_um**2 * (axis[:, None].square() + axis[None, :].square())
    # 1 - sqrt(1-q) loses precision for low spatial frequencies.
    return (2 * math.pi / wavelength_um) * q / (1 + torch.sqrt(1 - q))


def patch_intensity(field: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Discard the propagation halo and mean-pad pixels outside the sensor."""
    intensity = field[:, HALO:-HALO, HALO:-HALO].abs().square().clamp_max_(1.0)
    mean = (intensity * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    return torch.where(valid, intensity, mean[:, None, None])


def peak_offset(scores: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Sub-slice parabolic peak. Keep an endpoint or a tied peak on the grid."""
    maximum, index = scores.max(1)
    rows = torch.arange(len(index), device=index.device)
    left = scores[rows, (index - 1).clamp_min(0)]
    right = scores[rows, (index + 1).clamp_max(len(offsets) - 1)]
    interior = (maximum > left) & (maximum > right) & torch.isfinite(left) & torch.isfinite(right)
    shift = 0.5 * (right - left) / ((maximum - left) + (maximum - right))
    peak = offsets[index] + torch.where(interior, shift.clamp(-0.5, 0.5), 0.0)
    # An empty or constant aperture provides no evidence for moving the particle.
    flat = (scores == maximum[:, None]) | ~torch.isfinite(scores)
    return torch.where(flat.all(1) | ~torch.isfinite(maximum), 0.0, peak)


class LocalFocus:
    """Keep only one block of fields plus the winning complex patch per particle."""

    def __init__(
        self, setup: PropagationSetup, wavelength_um: float, pitch_um: float, block: int, *, retain_fields: bool = True,
        image_shape: tuple[int, int] | None = None,
    ):
        device = setup.slice_transfer.device
        self.image_size = setup.image_size
        self.height, self.width = image_shape or (setup.image_size, setup.image_size)
        self.side = setup.padding_side
        self.margin = (self.side - self.image_size) // 2
        self.filters, self.radii = contrast_filters(device)
        self.phase = local_phase(wavelength_um, pitch_um, device) * setup.slice_spacing_um
        self.offsets = torch.arange(-RADIUS, RADIUS + 1, device=device)
        self.transfers = torch.exp(1j * self.offsets[:, None, None] * self.phase)
        axis = torch.arange(CROP, device=device) - (CROP - 1) / 2
        self.r2 = axis[1:, None].square() + axis[None, 1:].square()
        # In cached mode the stack owns the fields. Preserve the leading
        # dimension for the streaming profile block and its look-ahead slot.
        side = self.side if retain_fields else 0
        self.fields = torch.empty((block, side, side), dtype=torch.complex64, device=device)

    def begin_frame(self, x0: torch.Tensor, y0: torch.Tensor, small_bbox: torch.Tensor | None = None) -> None:
        """x0 and y0 are the same 64 px crop origins used by the neural scorer."""
        axis = torch.arange(SIDE, device=self.fields.device) - HALO
        xx = x0[:, None, None] + axis[None, None, :]
        yy = y0[:, None, None] + axis[None, :, None]
        self.xx = (xx + self.margin).clamp(0, self.side - 1)
        self.yy = (yy + self.margin).clamp(0, self.side - 1)
        self.valid = ((xx >= 0) & (xx < self.width) & (yy >= 0) & (yy < self.height))[
            :, HALO:-HALO, HALO:-HALO
        ]
        self.valid = self.valid.contiguous()
        self.rows = torch.arange(len(x0), device=axis.device)
        self.small_bbox = small_bbox
        self.best_field = torch.zeros((len(x0), SIDE, SIDE), device=axis.device, dtype=torch.complex64)
        self.best_radius = torch.zeros(len(x0), device=axis.device)
        self.raw_score = torch.full_like(self.best_radius, -torch.inf)

    def select(
        self,
        crops: torch.Tensor,
        scores: torch.Tensor,
        previous: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rerank coarse candidates using radial contrast independent of the detector box size."""
        responses = crops.flatten(1) @ self.filters
        contrast, ridx = responses.max(1)
        joint = scores + contrast.view_as(scores)
        if self.small_bbox is not None:
            # A failed ROI segmentation gives only a box size. Keep evidence
            # from all radii, but also test for a central 2, 4 or 6 px disk.
            central = responses[:, :3].amax(1).view_as(scores)
            joint = torch.where(self.small_bbox[None, :], joint + central, joint)
        values, arg = joint.masked_fill(~torch.isfinite(joint), -torch.inf).max(0)
        improve = values > previous
        local = self.fields[arg[:, None, None], self.yy, self.xx]
        self.best_field = torch.where(improve[:, None, None], local, self.best_field)
        radius = self.radii[ridx.view_as(scores)[arg, self.rows]]
        self.best_radius = torch.where(improve, radius, self.best_radius)
        self.raw_score = torch.where(improve, scores[arg, self.rows], self.raw_score)
        return values, arg

    def gradient_scores(self, fields: torch.Tensor, valid: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """Fourth moment of amplitude gradients inside the valid central aperture."""
        amplitude = fields[:, :, HALO:-HALO, HALO:-HALO].abs()
        center = amplitude[:, :, 1:, 1:]
        dx = center - amplitude[:, :, 1:, :-1]
        dy = center - amplitude[:, :, :-1, 1:]
        aperture = self.r2 < (radius[:, None, None] + 5).square()
        aperture &= valid[:, 1:, 1:] & valid[:, :-1, 1:] & valid[:, 1:, :-1]
        return ((dx.square() + dy.square()).square() * aperture[:, None]).sum((-2, -1))

    def refine(
        self,
        coarse: torch.Tensor,
        first: int,
        last: int,
        *,
        reduction: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return continuous one-based slice positions and intensity crops at those positions."""
        if not torch.isfinite(self.raw_score).all():
            raise ValueError("No finite coarse focus score for one or more particles")
        positions, crops = [], []
        # Bound FFT workspace independently of detector count and engine batch sizes.
        for start in range(0, len(coarse), 64):
            part = slice(start, start + 64)
            spectrum = torch.fft.fft2(self.best_field[part])
            fields = torch.fft.ifft2(spectrum[:, None] * self.transfers)
            valid = self.valid[part]
            sharpness = (reduction or self.gradient_scores)(fields, valid, self.best_radius[part])
            planes = coarse[part, None] + self.offsets
            sharpness.masked_fill_((planes < first) | (planes > last), -torch.inf)
            shift = peak_offset(sharpness, self.offsets)
            positions.append(coarse[part] + shift)
            focused = torch.fft.ifft2(spectrum * torch.exp(1j * shift[:, None, None] * self.phase))
            crops.append(patch_intensity(focused, valid))
        return torch.cat(positions), torch.cat(crops)
