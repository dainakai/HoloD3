"""Four-view diameter estimation and checkpoint-specific median bias correction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from holod3.artifacts import sha256_file

METHOD = "rot4_median_bias_v1"


@dataclass(frozen=True)
class DiameterCalibration:
    centers_um: np.ndarray
    bias_um: np.ndarray

    def __post_init__(self) -> None:
        x, y = self.centers_um, self.bias_um
        if (
            x.ndim != 1
            or len(x) < 2
            or y.shape != x.shape
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or np.any(x <= 0)
            or np.any(x - y <= 0)
            or np.any(np.diff(x) <= 0)
            or np.any(np.diff(x - y) <= 0)
        ):
            raise ValueError("Diameter calibration must define a positive, increasing piecewise linear map")

    @classmethod
    def load(cls, path: Path, weights: Path) -> DiameterCalibration:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["method"] != METHOD or data["weights_sha256"] != sha256_file(weights):
            raise ValueError(
                "Diameter calibration method or checkpoint mismatch. Fit a matching calibration or omit it."
            )
        return cls(np.asarray(data["centers_um"], dtype=float), np.asarray(data["bias_um"], dtype=float))

    def correct(self, prediction: np.ndarray) -> np.ndarray:
        # Continue the two end segments with constant relative corrections.
        x = self.centers_um
        bounded = np.clip(prediction, x[0], x[-1])
        corrected = bounded - np.interp(bounded, x, self.bias_um)
        return (prediction * (corrected / bounded)).astype(np.float32)


@torch.inference_mode()
def predict_views(
    model: torch.nn.Module, inputs: torch.Tensor, norm: dict[str, float], calibration_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-view diameters and mixture spread in log space, using one engine batch per view."""
    views = [model(inputs.rot90(k, (-2, -1)).contiguous()) for k in range(4)]
    mu, sigma = (torch.stack(values).float() for values in zip(*views, strict=True))
    mu = mu * norm["log_diam_std"] + norm["log_diam_mean"]
    sigma = sigma * (norm["log_diam_std"] * calibration_scale)
    # Views share the same photons. Include disagreement instead of treating
    # the four model outputs as independent measurements.
    spread = (sigma.square().mean(0) + mu.var(0, correction=0)).sqrt()
    return mu.exp().cpu().numpy(), spread.cpu().numpy(), sigma[0].cpu().numpy()
