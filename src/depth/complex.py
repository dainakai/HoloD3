"""Rank particle-local complex wavefronts and predict a signed axial correction."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from holod3.artifacts import sha256_file
from holod3.checkpoints import load_state_checkpoint
from src.depth.radial import RadialRanker, radial_from_state

if TYPE_CHECKING:
    from src.common.cuda_radial import CudaRadialReductions

COMPLEX_FORMAT = "complex_depth_v1"
MAX_OFFSET_UM = 1600.0


def measured_carrier(measured: torch.Tensor, count: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Align masked samples using the same Torch reduction order on both inference paths."""
    dc = measured.sum((1, 2)) / count
    rotation = dc.conj() / dc.abs().clamp_min(1e-7)
    return dc, rotation


def carrier_alignment(patch: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return measured_carrier(patch * valid, valid.sum((1, 2)).clamp_min(1))


def encode_wave(patch: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Remove the common carrier phase using the mean inside the measured 64 px crop."""
    dc, rotation = carrier_alignment(patch, valid)
    aligned = torch.where(valid, patch, dc[:, None, None]) * rotation[:, None, None]
    image = torch.stack((aligned.real, aligned.imag), dim=1)
    return image.mul(120).round_().clamp_(-127, 127).add_(128).byte()


def candidate_features(conditions: torch.Tensor, score: torch.Tensor, log_size: torch.Tensor) -> torch.Tensor:
    """Compare the radial estimate with the measured ROI and detector box in log micrometres."""
    area, box = (conditions[:, :2] + math.log(140 / 120)).unbind(1)
    da, db = log_size - area, log_size - box
    extra = torch.stack(((score - 8) / 6, log_size, da, db, da.abs(), db.abs()), dim=1)
    return torch.cat((conditions, extra), dim=1)


def _block(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 2 + stride, stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class SpatialRefiner(nn.Module):
    """Score each candidate independently using its soft outline and measured centre offsets."""

    def __init__(self, *, scan: bool = False) -> None:
        super().__init__()
        if type(scan) is not bool:
            raise ValueError("The complex depth scan flag must be boolean")
        self.scan = scan
        self.input_kernels: CudaRadialReductions | None = None
        q = torch.arange(64) - 31.5
        radius = (q[:, None].square() + q[None, :].square()).sqrt()
        self.register_buffer("r", (radius / 16 - 1)[None, None])
        self.register_buffer("axis", torch.arange(16) * 4 - 30.0)
        self.stem = nn.Sequential(_block(4, 24, 2), _block(24, 24), _block(24, 32, 2), _block(32, 48))
        self.mask = nn.Sequential(_block(48, 32), nn.Conv2d(32, 1, 1))
        self.body = nn.Sequential(_block(48, 64, 2), _block(64, 64), _block(64, 64))
        self.numeric = nn.Sequential(nn.Linear(40 if scan else 27, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(176, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 4))

    def measure(
        self,
        encoded: torch.Tensor,
        variables: torch.Tensor,
        centres: torch.Tensor,
        sharpness: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return predictions, occupancy logits and centroids for optional spatial supervision."""
        if self.input_kernels is not None and not self.training and torch.is_inference_mode_enabled():
            inputs = self.input_kernels.cnn_inputs("spatial", encoded, self.r)
        else:
            real, imag = ((encoded.float() - 128) / 120).split(1, dim=1)
            intensity = real.square() + imag.square()
            radius = self.r.expand(len(real), 1, -1, -1)
            image = torch.cat(((real - 0.54) * 6, imag * 6, (intensity - 0.30) * 6, radius), dim=1)
            inputs = image.contiguous(memory_format=torch.channels_last)
        stem = self.stem(inputs)
        body = self.body(stem)
        logits = self.mask(stem).squeeze(1).float()
        occupancy = logits.sigmoid()
        mass = occupancy.sum((1, 2))
        cx = (occupancy.sum(1) * self.axis).sum(1) / mass.clamp_min(0.2)
        cy = (occupancy.sum(2) * self.axis).sum(1) / mass.clamp_min(0.2)
        # A mask cell spans four pixels, or 40 um. Diameter is normalized to 120 um.
        log_size = 0.5 * ((mass + 0.02) * ((80 / 120) ** 2 / math.pi)).log()
        bx, by, sx, sy = centres.unbind(1)
        dx, dy = cx / 4 - bx, cy / 4 - by
        roi_shift = ((sx - cx).square() + (sy - cy).square() + 0.01).sqrt() / 4
        box_shift = (dx.square() + dy.square() + 0.01).sqrt()
        delta = log_size - variables[:, 9]
        extra = torch.stack(
            (
                cx / 4,
                cy / 4,
                dx,
                dy,
                box_shift,
                roi_shift,
                log_size,
                delta,
                delta.abs(),
                occupancy.amax((1, 2)),
                log_size - variables[:, 0] - 0.15415,
                log_size - variables[:, 1] - 0.15415,
                occupancy.mean((1, 2)),
            ),
            dim=1,
        )
        values = torch.cat((variables, extra), dim=1)
        if self.scan:
            if sharpness is None or sharpness.shape != (len(encoded), 13):
                raise ValueError("This refiner requires five-plane sharpness measurements")
            values = torch.cat((values, sharpness), dim=1)
        pooled = torch.cat((body.mean((2, 3)), body[:, :, 2:6, 2:6].mean((2, 3))), dim=1)
        pred = self.head(torch.cat((pooled, self.numeric(values)), dim=1)).float()
        offset = pred[:, 1] * 400
        if self.scan:
            offset = offset + sharpness[:, 12] * 400
        result = torch.stack(
            (
                pred[:, 0] + variables[:, 8] * 2,
                offset.clamp(-MAX_OFFSET_UM, MAX_OFFSET_UM),
                pred[:, 2],
                pred[:, 3] + variables[:, 9],
            ),
            dim=1,
        )
        return result, logits, torch.stack((cx, cy), dim=1)

    def forward(
        self,
        encoded: torch.Tensor,
        variables: torch.Tensor,
        centres: torch.Tensor,
        sharpness: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.measure(encoded, variables, centres, sharpness)[0]


def _rank_digest(model: RadialRanker, step: int) -> str:
    """Detect an accidental mix of a refiner with a different embedded ranker."""
    digest = hashlib.sha256(json.dumps([model.architecture(), step], sort_keys=True).encode())
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _margin(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite, nonnegative complex depth score margin")
    return float(value)


def save_complex_checkpoint(
    path: Path, radial_path: Path, model: SpatialRefiner, *, expected_radial_sha256: str, margin: float
) -> None:
    """Bind the second stage to the exact checkpoint that generated its training candidates."""
    if sha256_file(radial_path) != expected_radial_sha256:
        raise ValueError("Radial checkpoint SHA-256 differs from the training parent")
    state = load_state_checkpoint(radial_path, map_location="cpu")
    step = state.get("slice_step")
    rank, _ = radial_from_state(state, torch.device("cpu"), slice_step=step, pixel_pitch_um=10, slice_spacing_um=100)
    if not rank.condition:
        raise ValueError("Complex depth needs a conditioned radial ranker")
    torch.save(
        dict(
            checkpoint_format=COMPLEX_FORMAT,
            radial={k: state[k] for k in ("checkpoint_format", "architecture", "slice_step", "state_dict")},
            radial_source_sha256=expected_radial_sha256,
            radial_digest=_rank_digest(rank, step),
            scan=model.scan,
            margin=_margin(margin),
            state_dict=model.state_dict(),
        ),
        path,
    )


def load_complex_checkpoint(
    path: Path,
    device: torch.device,
    *,
    slice_step: int,
    pixel_pitch_um: float,
    slice_spacing_um: float,
    wavelength_um: float,
) -> tuple[RadialRanker, SpatialRefiner, dict[str, Any]]:
    """Load both stages on CPU, validate sampling and weights, then move them together."""
    if not math.isclose(wavelength_um, 0.6328, rel_tol=1e-6):
        raise ValueError("Complex depth v1 requires a wavelength of 0.6328 um")
    state = load_state_checkpoint(path, map_location="cpu")
    if state.get("checkpoint_format") != COMPLEX_FORMAT or not isinstance(state.get("radial"), dict):
        raise ValueError(f"Expected a {COMPLEX_FORMAT} depth checkpoint")
    rank, info = radial_from_state(
        state["radial"],
        torch.device("cpu"),
        slice_step=slice_step,
        pixel_pitch_um=pixel_pitch_um,
        slice_spacing_um=slice_spacing_um,
    )
    if not rank.condition or state.get("radial_digest") != _rank_digest(rank, slice_step):
        raise ValueError("Mismatched radial ranker inside the complex depth checkpoint")
    refiner = SpatialRefiner(scan=state.get("scan"))
    refiner.load_state_dict(state["state_dict"], strict=True)
    if not all(torch.isfinite(v).all() for net in (rank, refiner) for v in net.state_dict().values()):
        raise ValueError("Non-finite complex depth weights")
    info.update(
        arch=COMPLEX_FORMAT,
        scan=refiner.scan,
        margin=_margin(state.get("margin")),
        radial_source_sha256=state["radial_source_sha256"],
    )
    return rank.to(device), refiner.eval().to(device, memory_format=torch.channels_last), info
