"""Bounded corrections from the complex field around the measured particle rim."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from holod3.artifacts import sha256_file
from holod3.phase_grid import PhaseGrid

FORMAT = "phase_rim_v1"
ENSEMBLE_FORMAT = "phase_rim_ensemble_v1"
DCT_FORMAT = "phase_rim_dct_v1"
SHAPE_FORMAT = "phase_rim_shape_v1"
OFFSETS = tuple(i / 2 for i in range(-8, 9))
DIRECTIONS = 64
LIMITS = (100.0, 2.5)
PERIODS = (1, 2, 4, 8)
FEATURES = (
    "d", "log_d", "inv_d", "sigma", "log_sigma", "relative", "softness", "softness_d", "shift", "edge_clearance",
    *(f"{method}_{period}" for period in PERIODS for method in ("sum", "product", "sin", "cos")),
    *(f"{kind}_{channel}_{offset:g}" for kind in ("mean", "std") for channel in ("intensity", "real", "imag")
      for offset in OFFSETS),
)
SHAPE_FEATURES = FEATURES + tuple(
    f"{kind}_{channel}_{offset:g}"
    for kind in ("angular_1", "angular_2", "angular_cos_4")
    for channel in ("intensity", "real", "imag")
    for offset in OFFSETS
)
OUTPUTS = ("rim_z_um", "rim_depth_um", "rim_diameter_um", "rim_applied")


class RimSampler:
    """Measure the intensity and both phase channels at 17 radii centred on a soft mask."""

    def __init__(self, device: torch.device, *, shape: bool = False) -> None:
        self.axis = torch.arange(16, dtype=torch.float32, device=device) * 4 + 1.5
        self.offsets = torch.tensor(OFFSETS, dtype=torch.float32, device=device)
        angle = torch.arange(DIRECTIONS, dtype=torch.float32, device=device) * (2 * torch.pi / DIRECTIONS)
        self.cos = angle.cos()
        self.sin = angle.sin()
        self.angular_basis = None
        if shape:
            self.angular_basis = torch.stack(
                [v for k in (1, 2, 4) for v in ((k * angle).cos(), (k * angle).sin())], dim=1
            )

    def angular_curves(self, samples: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        """Measure centre offset, ellipticity and alignment with the square detector grid."""
        if self.angular_basis is None:
            raise ValueError("Angular sampling was not enabled")
        modes = (samples - mean[..., None]) @ self.angular_basis * (2.0 / DIRECTIONS)
        magnitude = torch.linalg.vector_norm(modes.unflatten(-1, (3, 2)), dim=-1)
        return torch.cat((magnitude[..., 0], magnitude[..., 1], modes[..., 4]), dim=1)

    def __call__(
        self, images: torch.Tensor, diameter: torch.Tensor, sigma: torch.Tensor, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(images)
        if (
            images.shape != (n, 3, 64, 64) or diameter.shape != (n,) or sigma.shape != (n,)
            or logits.shape != (n, 16, 16)
        ):
            raise ValueError("Expected aligned complex crops, measurements and phase masks")
        mask = logits.float().sigmoid()
        weight = mask / mask.sum((1, 2)).clamp_min(1e-6)[:, None, None]
        cx = (weight * self.axis[None, None, :]).sum((1, 2))
        cy = (weight * self.axis[None, :, None]).sum((1, 2))
        softness = (weight * (1 - mask)).sum((1, 2))
        shift = torch.hypot(cx - 31.5, cy - 31.5)
        edge = torch.minimum(torch.minimum(cx, cy), torch.minimum(63 - cx, 63 - cy))
        # The parent model measures diameter in micrometres at 10 um per pixel.
        d = diameter.float()
        radius = d / 20
        columns = [
            d, d.clamp_min(1).log(), 1 / (d + 1), sigma, sigma.log(), sigma / (d + 1),
            softness, softness * d, shift, edge - radius,
        ]
        for period in PERIODS:
            scale = 2 * torch.pi / period
            u, v = (scale * (cx + 0.5)).cos(), (scale * (cy + 0.5)).cos()
            columns.extend([u + v, u * v, (radius * scale).sin(), (radius * scale).cos()])
        # Pixel centres map to (i + 0.5) / 32 - 1 with align_corners=False.
        r = (radius[:, None] + self.offsets).clamp_min(0)[:, :, None]
        x = cx[:, None, None] + r * self.cos
        y = cy[:, None, None] + r * self.sin
        grid = (torch.stack((x, y), dim=3) + 0.5) / 32 - 1
        samples = F.grid_sample(images.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        mean = samples.mean(3)
        summary = torch.cat((mean, samples.std(3, unbiased=False)), dim=1)
        if self.angular_basis is not None:
            summary = torch.cat((summary, self.angular_curves(samples, mean)), dim=1)
        features = torch.cat((torch.stack(columns, dim=1), summary.flatten(1)), dim=1)
        eligible = (sigma <= 6) & (edge - radius >= 0) & (d > 5)
        return features, eligible


class RimNet(nn.Module):
    """Regress a depth and diameter adjustment from one measured crop."""

    def __init__(self, *, shape: bool = False) -> None:
        super().__init__()
        width = len(SHAPE_FEATURES if shape else FEATURES)
        self.net = nn.Sequential(
            nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.zeros_(self.net[-1].weight)
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.register_buffer("limits", torch.tensor(LIMITS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(((x - self.mu) / self.sd).clamp(-6, 6)).tanh() * self.limits


def _load_head(state: dict, *, shape: bool = False) -> RimNet:
    with torch.random.fork_rng(devices=[]):
        net = RimNet(shape=shape)
    expected = net.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Invalid rim correction parameters")
    for name, parameter in expected.items():
        t = state[name]
        if (
            not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.dtype != parameter.dtype
            or t.shape != parameter.shape or not torch.isfinite(t).all()
        ):
            raise ValueError(f"Invalid rim correction tensor {name}")
    if not torch.equal(state["limits"], net.limits) or (state["sd"] <= 0).any():
        raise ValueError("Invalid rim correction limits or normalization")
    net.load_state_dict(state)
    return net.eval()


class RimEnsemble(nn.Module):
    """Average two independently trained corrections after each network applies its physical limits."""

    def __init__(self, states: list[dict], *, shape: bool = False) -> None:
        super().__init__()
        if not isinstance(states, list) or len(states) != 2:
            raise ValueError("Expected two rim correction networks")
        self.members = nn.ModuleList(_load_head(state, shape=shape) for state in states)
        for name in ("mu", "sd"):
            if not torch.equal(states[0][name], states[1][name]):
                raise ValueError("Rim correction ensemble requires shared normalization")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        a, b = self.members
        return (a(features) + b(features)) * 0.5


RIM_START = len(FEATURES) - 6 * len(OFFSETS)


def cosine_basis() -> np.ndarray:
    """Orthonormal DCT-II, mapping 17 signed radial offsets to 17 frequency coefficients."""
    n = len(OFFSETS)
    k = np.arange(n)
    matrix = np.cos(np.pi / n * (k[:, None] + 0.5) * k[None, :]) * np.sqrt(2 / n)
    matrix[:, 0] = 1 / np.sqrt(n)
    return matrix.astype(np.float32)


class RimCosineEnsemble(nn.Module):
    """Combine the original curves and their cosine coefficients from a single optical measurement."""

    def __init__(self, members: list[dict], cosine_members: list[dict]) -> None:
        super().__init__()
        self.radial = RimEnsemble(members)
        self.cosine = RimEnsemble(cosine_members)
        for name in ("mu", "sd"):
            if not torch.equal(members[0][name][:RIM_START], cosine_members[0][name][:RIM_START]):
                raise ValueError("Rim views require shared normalization of the mask features")
        self.register_buffer("basis", torch.from_numpy(cosine_basis()), persistent=False)

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        curves = features[:, RIM_START:].reshape(len(features), 6, len(OFFSETS))
        coefficients = (curves @ self.basis).flatten(1)
        return torch.cat((features[:, :RIM_START], coefficients), dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return (self.radial(features) + self.cosine(self.transform(features))) * 0.5


class RimShapeEnsemble(nn.Module):
    """Average two original networks with two angular networks after bounded prediction."""

    def __init__(self, members: list[dict], shape_members: list[dict]) -> None:
        super().__init__()
        self.radial = RimEnsemble(members)
        self.shape = RimEnsemble(shape_members, shape=True)
        for name in ("mu", "sd"):
            if not torch.equal(members[0][name][:RIM_START], shape_members[0][name][:RIM_START]):
                raise ValueError("Rim views require shared normalization of the mask features")
        self.register_buffer("basis", torch.from_numpy(cosine_basis()), persistent=False)

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        curves = features[:, RIM_START:].reshape(len(features), 15, len(OFFSETS))
        return torch.cat((features[:, :RIM_START], (curves @ self.basis).flatten(1)), dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return (self.radial(features[:, :len(FEATURES)]) + self.shape(self.transform(features))) * 0.5


class RimCorrection:
    def __init__(self, path: Path, comparison: Path, device: torch.device) -> None:
        if path.stat().st_size > 1024**2:
            raise ValueError("Rim correction checkpoint too large")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(obj, dict) or obj.get("format") not in (FORMAT, ENSEMBLE_FORMAT, DCT_FORMAT, SHAPE_FORMAT)
            or obj.get("columns") != list(SHAPE_FEATURES if obj["format"] == SHAPE_FORMAT else FEATURES)
        ):
            raise ValueError("Invalid rim correction format or feature order")
        # PairRanker verifies the depth, axial and diameter parents of this comparison.
        if obj.get("comparison_sha256") != sha256_file(comparison):
            raise ValueError("Rim correction requires its original focus comparison checkpoint")
        self.sampler = RimSampler(device, shape=obj["format"] == SHAPE_FORMAT)
        if obj["format"] == SHAPE_FORMAT:
            if obj.keys() != {"format", "comparison_sha256", "columns", "members", "shape_members"}:
                raise ValueError("Invalid rim correction angular ensemble fields")
            self.depth = self.diameter = RimShapeEnsemble(obj["members"], obj["shape_members"]).eval().to(device)
        elif obj["format"] == DCT_FORMAT:
            if obj.keys() != {"format", "comparison_sha256", "columns", "members", "cosine_members"}:
                raise ValueError("Invalid rim correction cosine ensemble fields")
            self.depth = self.diameter = RimCosineEnsemble(obj["members"], obj["cosine_members"]).eval().to(device)
        elif obj["format"] == ENSEMBLE_FORMAT:
            if obj.keys() != {"format", "comparison_sha256", "columns", "members"}:
                raise ValueError("Invalid rim correction ensemble fields")
            self.depth = self.diameter = RimEnsemble(obj["members"]).eval().to(device)
        else:
            self.depth = _load_head(obj.get("depth"))
            self.diameter = _load_head(obj.get("diameter"))
            if all(torch.equal(t, obj["diameter"][name]) for name, t in obj["depth"].items()):
                self.diameter = self.depth
            self.depth.to(device)
            self.diameter.to(device)

    @torch.inference_mode()
    def predict(self, images: torch.Tensor, d: torch.Tensor, sigma: torch.Tensor, logits: torch.Tensor) -> np.ndarray:
        features, eligible = self.sampler(images, d, sigma, logits)
        delta = self.depth(features)
        if self.depth is not self.diameter:
            delta[:, 1] = self.diameter(features)[:, 1]
        return torch.cat((delta, eligible[:, None]), dim=1).cpu().numpy()


def append_rim_estimates(
    rows: pd.DataFrame, measurements: np.ndarray, start_um: float, *, grid: PhaseGrid | None = None,
) -> None:
    """Apply corrections only to final rows and keep the original fallback and coordinates."""
    if any(name in rows for name in OUTPUTS):
        raise ValueError("Rim correction columns already present")
    if (
        measurements.shape != (len(rows), 3) or not np.isfinite(measurements).all()
        or (abs(measurements[:, :2]) > LIMITS).any() or not np.isin(measurements[:, 2], [0, 1]).all()
    ):
        raise ValueError("Invalid rim correction measurements")
    used = measurements[:, 2].astype(bool) & ~rows["diameter_fallback_to_contrast_area"].to_numpy(bool)
    delta = np.where(used[:, None], measurements[:, :2], 0.0)
    if grid is not None:
        # Validate corrections in training units before converting them to physical increments.
        delta = delta * np.asarray([grid.z, grid.xy])
    z = (rows["z_um"].to_numpy(float) + delta[:, 0]).clip(0.0, grid.extent_um if grid else 102300.0)
    d = rows["final_diameter_um"].to_numpy(float) + delta[:, 1]
    values = np.column_stack((z, z + start_um, d))
    if not np.isfinite(values).all() or (d <= 0).any():
        raise ValueError("Invalid corrected depth or diameter")
    rows[list(OUTPUTS[:3])] = values
    rows["rim_applied"] = used
