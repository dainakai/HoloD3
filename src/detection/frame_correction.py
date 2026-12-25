"""Optional bounded residuals from the complete set of detections in each image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from holod3.artifacts import sha256_file
from src.detection.measurement_features import FEATURES, MAX_Z_UM, features

FORMAT = "phase_frame_v1"
LIMITS = (120.0, 3.0)
OUTPUTS = ("frame_z_um", "frame_depth_um", "frame_diameter_um")


class FrameNet(nn.Module):
    """Pool a learned mean and standard deviation over each image independently."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mu", torch.zeros(len(FEATURES)))
        self.register_buffer("sigma", torch.ones(len(FEATURES)))
        self.register_buffer("cap", torch.tensor(LIMITS))
        self.enc = nn.Sequential(nn.Linear(len(FEATURES), 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.summary = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 16))
        self.context = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 20), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(68, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.out[-1].bias)
        nn.init.zeros_(self.out[-1].weight)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        h = self.enc(((x - self.mu) / self.sigma).clamp(-5, 5))
        f = self.summary(h)
        # The mask distinguishes padding only. Unmatched detections also contribute.
        w = valid.to(dtype=f.dtype).unsqueeze(-1)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1.0)
        centre = (w * f).sum(dim=1, keepdim=True)
        variance = (w * (f - centre).square()).sum(dim=1, keepdim=True)
        context = self.context(torch.cat((centre, (variance + 1e-6).sqrt()), dim=-1))
        joint = torch.cat((h, context.expand(-1, h.size(1), -1)), dim=2)
        return self.cap * torch.tanh(self.out(joint))


def load_head(state: dict) -> FrameNet:
    with torch.random.fork_rng(devices=[]):
        model = FrameNet()
    tensors = model.state_dict()
    if not isinstance(state, dict) or state.keys() != tensors.keys():
        raise ValueError("Invalid frame correction parameters")
    for name, expected in tensors.items():
        x = state[name]
        if (
            not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.layout != torch.strided
            or x.shape != expected.shape or not torch.isfinite(x).all()
        ):
            raise ValueError(f"Invalid frame correction tensor {name}")
    if not torch.equal(state["cap"], model.cap) or (state["sigma"] <= 0).any():
        raise ValueError("Invalid frame correction limits or normalization")
    model.load_state_dict(state)
    return model.eval()


class FrameCorrection:
    """Append optional estimates without changing the reconstruction, masks or fallback decisions."""

    def __init__(self, path: Path, comparison: Path) -> None:
        if path.stat().st_size > 1024**2:
            raise ValueError("Frame correction checkpoint too large")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict) or obj.get("format") != FORMAT or obj.get("columns") != list(FEATURES):
            raise ValueError("Invalid frame correction format or feature order")
        # The comparison file binds the three other parent checkpoints.
        if obj.get("comparison_sha256") != sha256_file(comparison):
            raise ValueError("Frame correction requires its original focus comparison checkpoint")
        self.depth = load_head(obj.get("depth"))
        self.diameter = load_head(obj.get("diameter"))

    @torch.inference_mode()
    def append(self, rows: pd.DataFrame, start_um: float) -> None:
        if any(name in rows for name in OUTPUTS):
            raise ValueError("Frame correction columns already present")
        if rows.empty:
            rows[list(OUTPUTS)] = np.empty((0, 3))
            return
        if rows["file"].isna().any() or rows["frame"].isna().any():
            raise ValueError("Missing frame identity")
        pairs = rows[["file", "frame"]].drop_duplicates()
        if not pairs["file"].is_unique or not pairs["frame"].is_unique:
            raise ValueError("Ambiguous frame identity")
        x = features(rows)
        groups = list(rows.groupby("file", sort=False).indices.values())
        delta = np.empty((len(rows), 2), dtype=np.float64)
        for i in range(0, len(groups), 16):
            block = groups[i:i + 16]
            count = np.array([len(ids) for ids in block])
            index = np.concatenate(block)
            # Preserve complete frames even when a custom detector returns more than 600 rows.
            width = max(600, int(count.max()))
            valid = np.arange(width) < count[:, None]
            packed = np.zeros((*valid.shape, len(FEATURES)), dtype=np.float32)
            packed[valid] = x[index]
            inputs, mask = torch.from_numpy(packed), torch.from_numpy(valid)
            for j, net in enumerate((self.depth, self.diameter)):
                delta[index, j] = net(inputs, mask)[:, :, j].numpy()[valid]
        z = (rows["z_um"].to_numpy(float) + delta[:, 0]).clip(0.0, MAX_Z_UM)
        d = rows["final_diameter_um"].to_numpy(float)
        fallback = rows["diameter_fallback_to_contrast_area"].to_numpy(bool)
        corrected = np.where(fallback, d, np.maximum(d + delta[:, 1], 0.1))
        out = np.column_stack((z, z + start_um, corrected))
        if not np.isfinite(out).all() or (d <= 0).any():
            raise ValueError("Invalid corrected depth or diameter")
        rows[list(OUTPUTS)] = out
