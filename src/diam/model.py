from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from holod3.checkpoints import load_state_checkpoint


if TYPE_CHECKING:
    from src.common.cuda_radial import CudaRadialReductions

CHECKPOINT_FORMAT = "slice_diammodel_v1"
# Production checkpoints predate explicit sampling metadata.
DEFAULT_TRAINING_PITCH_UM = 10.0
AREA_FORMAT = "area_diameter_v1"
PHASE_AREA_FORMAT = "phase_area_diameter_v1"


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src").is_dir():
            return candidate
    raise RuntimeError(f"Could not find repository root from {start}")


REPO_ROOT = find_repo_root(Path(__file__).resolve())


def checkpoint_path(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.bn1(self.conv1(x)), inplace=True)
        y = self.drop(y)
        y = self.bn2(self.conv2(y))
        return F.silu(y + self.skip(x), inplace=True)


class DiameterNet(nn.Module):
    """Canonical SliceDiamModel architecture used by training and production."""

    def __init__(self, min_sigma_norm: float = 0.025, dropout: float = 0.10) -> None:
        super().__init__()
        self.min_sigma_norm = min_sigma_norm
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResBlock(32, 32, stride=1, dropout=0.02),
            ResBlock(32, 48, stride=2, dropout=0.02),
            ResBlock(48, 64, stride=1, dropout=0.03),
            ResBlock(64, 96, stride=2, dropout=0.04),
            ResBlock(96, 128, stride=2, dropout=0.05),
            ResBlock(128, 160, stride=2, dropout=0.06),
            ResBlock(160, 192, stride=2, dropout=0.06),
        )
        self.head = nn.Sequential(
            nn.Linear(192, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.SiLU(inplace=True),
        )
        self.mu_head = nn.Linear(96, 1)
        self.sigma_head = nn.Linear(96, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.blocks(self.stem(x)).mean(dim=(2, 3))
        h = self.head(feat)
        mu = self.mu_head(h).squeeze(1)
        sigma = F.softplus(self.sigma_head(h).squeeze(1)) + self.min_sigma_norm
        return mu, sigma


class AreaDiameterNet(nn.Module):
    """Estimate an equivalent circular diameter from a 16 x 16 soft occupancy map."""

    checkpoint_format = AREA_FORMAT
    pitch_um = 10.0
    reference_um = 160.0

    def __init__(self) -> None:
        super().__init__()

        def block(ch_in: int, ch_out: int, stride: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(ch_in, ch_out, 2 + stride, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(ch_out),
                nn.SiLU(),
            )

        axis = torch.arange(64, dtype=torch.float32) - 31.5
        radius = (axis[None, :].square() + axis[:, None].square()).sqrt()
        self.register_buffer("radius", (radius / 16 - 1)[None, None])
        self.stem = nn.Sequential(block(2, 16, 2), block(16, 24), block(24, 32, 2), block(32, 48))
        self.body = nn.Sequential(block(48, 48), block(48, 48), block(48, 48))
        self.head = nn.Sequential(block(48, 32), nn.Conv2d(32, 1, 1))
        self.uncertainty = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

    def _inputs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(((x - 0.3) * 8, self.radius.expand(x.shape[0], -1, -1, -1)), dim=1)

    def measurement(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return diameter and scale in micrometres and the occupancy logits for training."""
        stem = self.stem(self._inputs(x))
        features = stem + self.body(stem)
        logits = self.head(features).float().squeeze(1)
        # Each output cell spans four pixels in each direction.
        area = logits.sigmoid().sum((1, 2))
        diameter = (area + 1e-5).sqrt() * (8 * self.pitch_um / math.sqrt(math.pi))
        scale = F.softplus(self.uncertainty(features.mean((2, 3))).squeeze(1).float()) + 0.25
        return diameter, scale, logits

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diameter, scale, _ = self.measurement(x)
        return (diameter / self.reference_um).log(), scale / diameter


class PhaseAreaDiameterNet(AreaDiameterNet):
    """Estimate diameter from intensity and the carrier-aligned complex field at the same focus."""

    checkpoint_format = PHASE_AREA_FORMAT

    def __init__(self) -> None:
        super().__init__()
        self.stem[0][0] = nn.Conv2d(4, 16, 4, stride=2, padding=1, bias=False)
        self.input_kernels: CudaRadialReductions | None = None

    def _inputs(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 64, 64):
            raise ValueError("PhaseAreaDiameterNet requires intensity, real and imaginary 64 px channels")
        if self.input_kernels is not None and not self.training and torch.is_inference_mode_enabled():
            return self.input_kernels.cnn_inputs("phase", x, self.radius)
        return torch.cat(
            (
                (x[:, :1] - 0.3) * 8,
                self.radius.expand(x.shape[0], -1, -1, -1),
                (x[:, 1:2] - 0.5) * 8,
                x[:, 2:] * 8,
            ),
            dim=1,
        )


def _serialized_args(args: Namespace | Mapping[str, Any]) -> dict[str, Any]:
    values = vars(args) if isinstance(args, Namespace) else dict(args)
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def save_model_checkpoint(
    path: Path,
    model: DiameterNet | AreaDiameterNet,
    args: Namespace | Mapping[str, Any],
    epoch: int,
    metrics: dict[str, Any],
    norm: dict[str, float],
    calibration_scale: float,
) -> None:
    path = checkpoint_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_format": model.checkpoint_format if isinstance(model, AreaDiameterNet) else CHECKPOINT_FORMAT,
            "model_class": f"src.diam.model.{type(model).__name__}",
            "model": model.state_dict(),
            "args": _serialized_args(args),
            "epoch": epoch,
            "metrics": metrics,
            "norm": norm,
            "calibration_scale": calibration_scale,
        },
        path,
    )


def load_model(
    weights: Path,
    device: torch.device,
) -> tuple[DiameterNet | AreaDiameterNet, dict[str, float], float, dict[str, Any]]:
    """Load both historical checkpoints and checkpoints saved by this workspace."""
    weights = checkpoint_path(weights)
    ckpt = load_state_checkpoint(weights, map_location=device)
    if "model" not in ckpt or "norm" not in ckpt:
        raise RuntimeError(f"Invalid SliceDiamModel checkpoint (missing model/norm): {weights}")
    if ckpt.get("checkpoint_format") == PHASE_AREA_FORMAT:
        model = PhaseAreaDiameterNet()
    elif ckpt.get("checkpoint_format") == AREA_FORMAT:
        model = AreaDiameterNet()
    else:
        model = DiameterNet()
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()
    norm = ckpt["norm"]
    return model, norm, float(ckpt.get("calibration_scale", 1.0)), ckpt


__all__ = [
    "AREA_FORMAT", "PHASE_AREA_FORMAT", "CHECKPOINT_FORMAT", "AreaDiameterNet", "PhaseAreaDiameterNet",
    "DiameterNet", "ResBlock", "load_model", "save_model_checkpoint",
]
