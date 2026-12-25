"""Estimate a bounded depth residual from a refocused complex wave."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from holod3.artifacts import sha256_file
from holod3.checkpoints import load_state_checkpoint
from src.depth.complex import _block

if TYPE_CHECKING:
    from src.common.cuda_radial import CudaRadialReductions

AXIAL_FORMAT = "axial_depth_v1"
MAX_SHIFT_UM = 360.0


def axial_features(
    positions: torch.Tensor,
    coarse: torch.Tensor,
    coarse_score: torch.Tensor,
    model_score: torch.Tensor,
    roi_diameter_um: torch.Tensor,
) -> torch.Tensor:
    """Use the initial fractional plane, both focus scores and the pre-depth ROI size."""
    return torch.stack(
        (
            (positions - coarse) / 8,
            (coarse_score - 8) / 6,
            (model_score - 6) / 5,
            (roi_diameter_um.clamp_min(1) / 140).log(),
        ),
        dim=1,
    )


def wave_derivatives(image: torch.Tensor) -> torch.Tensor:
    """Five-point Laplacians and Im(conj(field) * Laplacian(field)), without phase unwrapping."""
    pad = F.pad(image, (1, 1, 1, 1), mode="replicate")
    lap = pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:] - 4 * image
    flux = image[:, 1] * lap[:, 2] - image[:, 2] * lap[:, 1]
    return torch.cat((lap, flux[:, None]), dim=1)


class AxialRefiner(nn.Module):
    """Predict a shift in micrometres. The second output is an auxiliary training target."""

    def __init__(self) -> None:
        super().__init__()
        q = torch.arange(64) - 31.5
        self.input_kernels: CudaRadialReductions | None = None
        r = (q[None, :].square() + q[:, None].square()).sqrt()
        self.register_buffer("radius", (r / 16 - 1)[None, None])
        self.stem = nn.Sequential(_block(8, 16, 2), _block(16, 24), _block(24, 32, 2), _block(32, 48))
        self.local = nn.Sequential(_block(48, 48), nn.Conv2d(48, 1, 1))
        self.body = nn.Sequential(_block(48, 64, 2), _block(64, 64), _block(64, 64))
        self.head = nn.Sequential(nn.Linear(180, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.input_kernels is not None and not self.training and torch.is_inference_mode_enabled():
            inputs = self.input_kernels.cnn_inputs("axial", image, self.radius)
        else:
            radius = self.radius.expand(len(image), -1, -1, -1)
            raw = torch.cat(((image[:, :1] - 0.30) * 8, (image[:, 1:2] - 0.54) * 8, image[:, 2:] * 8, radius), dim=1)
            x = torch.cat((raw, wave_derivatives(image) * 6), dim=1)
            inputs = x.contiguous(memory_format=torch.channels_last)
        stem = self.stem(inputs)
        weight = self.local(stem).flatten(1).float().softmax(1)
        pooled = (stem.flatten(2).float() * weight[:, None]).sum(-1)
        body = self.body(stem).flatten(2).float()
        out = self.head(torch.cat((pooled, body.mean(-1), body.amax(-1), features), dim=1)).float()
        return MAX_SHIFT_UM * out[:, 0].tanh(), out[:, 1]

    @torch.inference_mode()
    def predict(self, crops: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Quantize intensity once, keeping the already quantized aligned field channels."""
        if crops.shape != (len(crops), 3, 64, 64) or features.shape != (len(crops), 4):
            raise ValueError("Axial correction expects 3 × 64 × 64 crops and four features per detection")
        if not len(crops):
            return features.new_empty(0)
        shifts = []
        for patch, info in zip(crops.split(384), features.split(384), strict=True):
            intensity = (patch[:, :1].clamp(0, 1) * 255).round() / 255
            shifts.append(self(torch.cat((intensity, patch[:, 1:]), dim=1), info)[0])
        dz = torch.cat(shifts)
        if not torch.isfinite(dz).all():
            raise ValueError("Non-finite axial correction")
        return dz


def _check_settings(depth_sha256: str, slice_step: int, max_candidates: int) -> None:
    if not isinstance(depth_sha256, str) or not re.fullmatch("[0-9a-f]{64}", depth_sha256):
        raise ValueError("Invalid parent depth SHA-256")
    if type(slice_step) is not int or slice_step <= 0 or type(max_candidates) is not int or max_candidates not in (3, 9, 13):
        raise ValueError("Invalid axial correction slice step or candidate limit")


def save_axial_checkpoint(
    path: Path, model: AxialRefiner, *, depth_sha256: str, slice_step: int, max_candidates: int
) -> None:
    """Store only inference tensors and the identity of the frozen complex depth stage."""
    _check_settings(depth_sha256, slice_step, max_candidates)
    torch.save(
        dict(
            checkpoint_format=AXIAL_FORMAT,
            depth_sha256=depth_sha256,
            slice_step=slice_step,
            max_candidates=max_candidates,
            state_dict=model.state_dict(),
        ),
        path,
    )


def load_axial_checkpoint(
    path: Path, device: torch.device, *, depth_path: Path, slice_step: int, max_candidates: int
) -> AxialRefiner:
    """The parent complex loader has already checked wavelength, pitch and slice spacing."""
    state = load_state_checkpoint(path, map_location="cpu")
    if state.get("checkpoint_format") != AXIAL_FORMAT:
        raise ValueError(f"Expected an {AXIAL_FORMAT} checkpoint")
    _check_settings(state.get("depth_sha256"), state.get("slice_step"), state.get("max_candidates"))
    if state["slice_step"] != slice_step or state["max_candidates"] != max_candidates:
        raise ValueError("Axial correction slice step or candidate limit differs from training")
    if state["depth_sha256"] != sha256_file(depth_path):
        raise ValueError("Axial correction requires its original parent depth checkpoint")
    model = AxialRefiner()
    model.load_state_dict(state["state_dict"], strict=True)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("Non-finite axial correction weights")
    return model.eval().to(device, memory_format=torch.channels_last)
