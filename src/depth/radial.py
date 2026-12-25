"""Rank axial planes from annular measurements of particle-centred intensity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from holod3.checkpoints import load_state_checkpoint

if TYPE_CHECKING:
    from src.common.cuda_radial import CudaRadialReductions

RADIAL_FORMAT = "radial_depth_v1"
PROFILE_SIZE = 64
CONDITION_COLUMNS = ("diameter_um", "diameter_method", "w", "h", "xc", "yc", "seg_xc", "seg_yc", "conf")


def ring_coordinates(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Ring number and angular basis for each pixel of a centred 64 × 64 crop."""
    axis = torch.arange(64, device=device, dtype=torch.float32) - 31.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    r2 = x.square() + y.square()
    r = r2.sqrt()  # The optical axis lies between the four central pixels.
    bins = (r * 0.5).floor().reshape(-1)
    harmonics = torch.stack((x / r, y / r, (x.square() - y.square()) / r2, 2 * x * y / r2), dim=-1)
    return bins, harmonics.view(-1, 4)


class RadialProfiles:
    """Measure 16 two-pixel rings and the first two angular harmonics on each ring."""

    def __init__(self, device: torch.device):
        bins, harmonics = ring_coordinates(device)
        rings = (bins[:, None] == torch.arange(16, device=device)).float()
        self.rings = rings / rings.sum(0)
        self.basis = torch.cat([self.rings, *(self.rings * h[:, None] for h in harmonics.T)], dim=1)

    def extract(self, crops: torch.Tensor) -> torch.Tensor:
        """Return mean, standard deviation and harmonic magnitudes for a batch of crops."""
        if crops.shape[-2:] != (64, 64):
            raise ValueError("Radial profiles require 64 x 64 crops")
        x = crops.reshape(-1, 4096)
        mean, dx, dy, u, v = (x @ self.basis).chunk(5, dim=1)
        std = (x.square() @ self.rings - mean.square()).clamp_min_(0).sqrt_()
        first = (dx.square() + dy.square()).sqrt_()
        second = (u.square() + v.square()).sqrt_()
        return torch.cat((mean, std, first, second), dim=1)


def radial_conditions(rows: pd.DataFrame) -> np.ndarray:
    """Use only detector and measured ROI features available before reconstruction."""
    missing = sorted(set(CONDITION_COLUMNS) - set(rows))
    if missing:
        raise ValueError(f"Missing radial depth inputs: {missing}")
    w = rows["w"].to_numpy(np.float32)
    h = rows["h"].to_numpy(np.float32)
    if (w < 0).any() or (h < 0).any():
        raise ValueError("Box dimensions must be nonnegative")
    diameter = rows["diameter_um"].to_numpy(np.float32)
    fallback = rows["diameter_method"].astype(str).str.contains("fallback", case=False, na=False)
    shift = np.hypot(rows["xc"] - rows["seg_xc"], rows["yc"] - rows["seg_yc"])
    result = np.stack(
        (
            np.log(diameter.clip(5, 1200) / 140),
            np.log(np.maximum(w + h, 1) / 28),
            np.log((w + 1) / (h + 1)),
            rows["conf"].to_numpy() * 2 - 1,
            fallback.to_numpy(dtype=np.float32),
            shift / 2,
            np.minimum(w, h) / 32,
            np.maximum(w, h) / 32,
        ),
        axis=1,
    ).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite radial depth inputs")
    return result


class RadialRanker(nn.Module):
    """Predict a score and auxiliary log diameter for every particle and plane."""

    def __init__(self, *, width: int = 64, context: bool = True, harmonic: bool = True, condition: bool = True):
        super().__init__()
        if type(width) is not int or not 2 <= width <= 512:
            raise ValueError("Radial ranker width must be an integer between 2 and 512")
        if not all(isinstance(value, bool) for value in (context, harmonic, condition)):
            raise ValueError("Radial ranker flags must be boolean")
        self.input_kernels: CudaRadialReductions | None = None
        self.width = width
        self.context = context
        self.harmonic = harmonic
        self.condition = condition
        n = (PROFILE_SIZE if harmonic else 32) + (8 if condition else 0)
        self.register_buffer("shift", torch.tensor([0.26] * 16 + [0.08] * 16 + [0.04] * 16 + [0.025] * 16))
        self.register_buffer("scale", torch.tensor([7.0] * 16 + [16.0] * 16 + [26.0] * 16 + [35.0] * 16))
        self.stem = nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        if context:
            self.neighbors = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.head = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 2)
        )

    def forward(self, profile: torch.Tensor, condition: torch.Tensor | None) -> torch.Tensor:
        x = (profile - self.shift) * self.scale
        if not self.harmonic:
            x = x[:, :, :32]
        if self.condition:
            if condition is None:
                raise ValueError("Missing detector measurements for the radial ranker")
            x = torch.cat((x, condition[:, None, :].expand(-1, x.shape[1], -1)), dim=-1)
        h = self.stem(x)
        if self.context:
            if (
                self.input_kernels is not None and not self.training and torch.is_inference_mode_enabled()
                and h.dtype == torch.float32 and h.is_contiguous() and h.size(1) and 3 * h.numel() < 2**31
            ):
                context = self.input_kernels.rank_context(h)
            else:
                left = torch.cat((h[:, :1], h[:, :-1]), dim=1)
                right = torch.cat((h[:, 1:], h[:, -1:]), dim=1)
                context = torch.cat((h, left + right - 2 * h, (left - right).abs()), dim=-1)
            h = h + self.neighbors(context)
        return self.head(h).float()

    def architecture(self) -> dict[str, int | bool]:
        return {"width": self.width, "context": self.context, "harmonic": self.harmonic, "condition": self.condition}


def save_radial_checkpoint(path: Path, model: RadialRanker, slice_step: int) -> None:
    """Export the scoring weights and their axial sampling without training data."""
    if type(slice_step) is not int or slice_step <= 0:
        raise ValueError("Expected a positive integer slice step")
    torch.save(
        {
            "checkpoint_format": RADIAL_FORMAT,
            "architecture": model.architecture(),
            "slice_step": slice_step,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_radial_checkpoint(
    path: Path, device: torch.device, *, slice_step: int, pixel_pitch_um: float, slice_spacing_um: float
) -> tuple[RadialRanker, dict[str, Any]]:
    """Reject a mismatched optical scale or coarse grid before starting the sweep."""
    return radial_from_state(
        load_state_checkpoint(path, map_location="cpu"), device, slice_step=slice_step,
        pixel_pitch_um=pixel_pitch_um, slice_spacing_um=slice_spacing_um,
    )


def radial_from_state(
    state: dict[str, Any], device: torch.device, *, slice_step: int, pixel_pitch_um: float, slice_spacing_um: float
) -> tuple[RadialRanker, dict[str, Any]]:
    """Validate a stand-alone ranker or the coarse stage of a combined checkpoint."""
    if not math.isclose(pixel_pitch_um, 10.0) or not math.isclose(slice_spacing_um, 100.0):
        raise ValueError("Radial depth v1 requires 10 um/px and 100 um slice spacing")
    if state.get("checkpoint_format") != RADIAL_FORMAT:
        raise ValueError(f"Expected a {RADIAL_FORMAT} depth checkpoint")
    if type(state.get("slice_step")) is not int or state["slice_step"] != slice_step or slice_step <= 0:
        raise ValueError(f"Radial checkpoint slice_step {state.get('slice_step')} does not match {slice_step}")
    args = state.get("architecture")
    if not isinstance(args, dict) or set(args) != {"width", "context", "condition", "harmonic"}:
        raise ValueError("Invalid radial depth architecture")
    model = RadialRanker(**args)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.eval().to(device), {
        "arch": RADIAL_FORMAT,
        "model_backend": "torch",
        "inference_precision": "fp32",
        "slice_step": slice_step,
        **model.architecture(),
    }
