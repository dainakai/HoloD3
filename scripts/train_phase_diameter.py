"""Train a phase-aware area diameter head on disjoint, labelled simulation frames."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from holod3.artifacts import sha256_file
from scripts.train_radial_depth import read_manifests
from src.diam.model import AreaDiameterNet, PhaseAreaDiameterNet, load_model, save_model_checkpoint


@dataclass(frozen=True)
class PhaseSource:
    depth_sha256: str
    slice_step: int
    max_candidates: int
    fused_radial_reductions: int
    axial_sha256: str


def read_phase_sources(
    manifests: list[Path], exclude: list[Path]
) -> tuple[dict[str, list[tuple[Path, int]]], PhaseSource]:
    """Reject repeated cameras, reused parent frames and inconsistent depth settings before fitting."""
    seen = set()
    for path in exclude:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if len(row["primary_sha256"]) != 64:
                    raise ValueError("Missing parent image SHA-256")
                seen.add(row["primary_sha256"])
                if row.get("secondary_sha256"):
                    seen.add(row["secondary_sha256"])
    sources = set()
    parts = read_manifests(manifests)
    for path in manifests:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for column in ("primary_sha256", "secondary_sha256"):
                    value = row[column]
                    if len(value) != 64 or value in seen:
                        raise ValueError("Invalid or reused phase source image")
                    seen.add(value)
                if len(row["depth_sha256"]) != 64 or not 0 < int(row["rows"]) <= int(row["detections"]):
                    raise ValueError("Invalid depth digest or matched detection count")
                axial = row.get("axial_sha256", "")
                if axial and len(axial) != 64:
                    raise ValueError("Invalid axial correction digest")
                source = PhaseSource(
                    row["depth_sha256"], int(row["slice_step"]), int(row["max_candidates"]),
                    int(row["fused_radial_reductions"]), axial,
                )
                if source.slice_step < 1 or source.max_candidates not in (3, 9, 13) or source.fused_radial_reductions not in (0, 1):
                    raise ValueError("Invalid phase profile depth settings")
                sources.add(source)
    if len(sources) != 1:
        raise ValueError("All crops must use the same depth checkpoint and search settings")
    return parts, sources.pop()


def verify_sources(manifests: list[Path], exclude: list[Path]) -> tuple[dict[str, list[tuple[Path, int]]], str]:
    """Return the files and the parent digest for callers preparing diameter examples."""
    parts, source = read_phase_sources(manifests, exclude)
    return parts, source.depth_sha256


def load_examples(files: list[tuple[Path, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    count = sum(n for _, n in files)
    x = torch.empty((count, 3, 64, 64), dtype=torch.uint8)
    t = torch.empty((count, 4))
    start = 0
    for path, n in files:
        with np.load(path, allow_pickle=False) as data:
            raw, target, indices = data["x"], data["target"], data["detection_index"]
            if raw.shape != (n, 3, 64, 64) or raw.dtype != np.uint8 or (raw[:, 1:] == 0).any():
                raise ValueError(f"Invalid encoded phase crops in {path}")
            if target.shape != (n, 4) or not np.isfinite(target).all() or (target[:, 0] <= 0).any():
                raise ValueError(f"Invalid diameter, coordinates or residuals in {path}")
            if (
                indices.shape != (n,)
                or not np.issubdtype(indices.dtype, np.integer)
                or indices.min() < 0
                or len(np.unique(indices)) != n
            ):
                raise ValueError(f"Invalid detection indices in {path}")
            x[start : start + n].copy_(torch.from_numpy(raw))
            t[start : start + n].copy_(torch.from_numpy(target))
            start += n
    return x, t


def decode(raw: torch.Tensor) -> torch.Tensor:
    return torch.cat((raw[:, :1].float() / 255, (raw[:, 1:].float() - 128) / 120), dim=1)


def initialize(initial: Path | None) -> PhaseAreaDiameterNet:
    net = PhaseAreaDiameterNet()
    if initial is not None:
        parent, _, _, _ = load_model(initial.resolve(), torch.device("cpu"))
        if not isinstance(parent, AreaDiameterNet):
            raise ValueError("Initial weights must belong to an area or phase area model")
        state = parent.state_dict()
        if not isinstance(parent, PhaseAreaDiameterNet):
            # Zero weights on the extra field channels preserve the initial intensity estimate.
            state["stem.0.0.weight"] = F.pad(state["stem.0.0.weight"], (0, 0, 0, 0, 0, 2))
        net.load_state_dict(state, strict=True)
    return net


def augment(raw: torch.Tensor, target: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Move all three channels and the visible disk together. Apply gain before squaring intensity."""
    n = len(raw)
    axis = torch.arange(64, device=raw.device)
    sx, sy = torch.randint(-2, 3, (2, n, 1, 1), device=raw.device)
    u = axis[None, None, :] + sx
    v = axis[None, :, None] + sy
    rows = torch.arange(n, device=raw.device)[:, None, None]
    shifted = raw.permute(0, 2, 3, 1)[rows, v.clamp(0, 63), u.clamp(0, 63)]
    x = decode(shifted.permute(0, 3, 1, 2))
    distance = ((u - target[:, 1, None, None]).square() + (v - target[:, 2, None, None]).square()).sqrt()
    disk = F.avg_pool2d((target[:, 0, None, None] / 20 - distance + 0.5).clamp(0, 1), 4)
    if (step // 4) % 2:
        x, disk = x.flip(-1), disk.flip(-1)
    x = x.rot90(step % 4, (-2, -1))
    disk = disk.rot90(step % 4, (-2, -1))
    gain = 1 + 0.016 * torch.randn((n, 1, 1, 1), device=x.device)
    bias = 0.003 * torch.randn((n, 1, 1, 1), device=x.device)
    x = torch.cat((x[:, :1] * gain.square() + bias, x[:, 1:] * gain), dim=1)
    return x + 0.002 * torch.randn_like(x), disk


def objective(
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    target: torch.Tensor,
    disk: torch.Tensor,
) -> torch.Tensor:
    diameter, spread, logits = output
    error = (diameter - target[:, 0]).abs()
    weight = torch.where(target[:, 3].abs() > 800, 0.15, 1.0) * (1 + (1 - target[:, 0] / 150).clamp(0, 1))
    mask = F.binary_cross_entropy_with_logits(logits, disk, reduction="none").mean((1, 2))
    uncertainty = spread.log() + error.detach().clamp(max=40) / spread
    return (weight * (error + 10 * mask) + 0.4 * uncertainty).mean()


@torch.inference_mode()
def validate(
    net: PhaseAreaDiameterNet, examples: tuple[torch.Tensor, torch.Tensor], device: torch.device, batch: int
) -> dict[str, float]:
    """Report network errors in um before the optional pipeline fallback."""
    net.eval()
    x, t = examples
    predictions = []
    for part in x.split(batch):
        d, scale, _ = net.measurement(decode(part.to(device)))
        predictions.append(torch.stack((d, scale), 1).cpu())
    diameter, scale = torch.cat(predictions).double().unbind(1)
    truth = t[:, 0].cpu().double()
    if (
        not torch.isfinite(diameter).all()
        or not torch.isfinite(scale).all()
        or (diameter <= 0).any()
        or (scale <= 0).any()
    ):
        raise ValueError("Non-finite or nonpositive diameter or uncertainty")
    error = (diameter - truth).abs()
    residual = (diameter / truth).log().abs() * diameter / scale
    return dict(
        mae_um=error.mean().item(),
        median_um=error.quantile(0.5).item(),
        p95_um=error.quantile(0.95).item(),
        calibration_scale=max(1.0e-6, residual.quantile(0.6827).item()),
    )


def train(args: argparse.Namespace) -> None:
    if min(args.steps, args.batch, args.eval_every) < 1 or args.fp32_steps < 0 or not 0 < args.lr < math.inf:
        raise ValueError("Expected positive schedule, batch size and learning rate, and nonnegative FP32 tail")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    parts, source = read_phase_sources(args.manifests, args.exclude_manifests)
    x, t = load_examples(parts["train"])
    valid = load_examples(parts["valid"])
    net = initialize(args.initial).to(device, memory_format=torch.channels_last)
    if cuda and x.numel() + t.numel() * 4 < 0.6 * torch.cuda.mem_get_info(device)[0]:
        x, t = x.to(device), t.to(device)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    config = dict(
        manifests=[sha256_file(p) for p in args.manifests],
        exclude_manifests=[sha256_file(p) for p in args.exclude_manifests],
        initial_sha256=sha256_file(args.initial) if args.initial else None,
        depth_sha256=source.depth_sha256,
        axial_sha256=source.axial_sha256 or None,
        steps=args.steps,
        seed=args.seed,
        batch=args.batch,
        lr=args.lr,
        eval_every=args.eval_every,
        fp32_steps=args.fp32_steps,
        train_rows=len(x),
        valid_rows=len(valid[0]),
    )
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0002, fused=cuda)
    # Avoid the zero-length warmup singularity for very short smoke tests.
    schedule = (
        torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=args.lr,
            total_steps=args.steps,
            pct_start=max(0.10, 2 / args.steps),
            div_factor=5,
            final_div_factor=20,
        )
        if args.steps > 2
        else None
    )
    bf16 = cuda and torch.cuda.is_bf16_supported()
    norm = dict(log_diam_mean=math.log(net.reference_um), log_diam_std=1.0)
    metadata = dict(crop_size=64, pixel_pitch_um=10.0, wavelength_um=0.6328, slice_spacing_um=100.0)
    best = math.inf
    for step in range(args.steps + 1):
        if step:
            net.train()
            ix = torch.randint(len(x), (args.batch,), device=x.device)
            target = t[ix].to(device)
            images, disk = augment(x[ix].to(device), target, step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=bf16 and step <= args.steps - args.fp32_steps
            ):
                prediction = net.measurement(images)
            loss = objective(prediction, target, disk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            if schedule is not None:
                schedule.step()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = validate(net, valid, device, args.batch)
            record = dict(step=step, **metrics)
            print(json.dumps(record, allow_nan=False), flush=True)
            with (destination / "curve.jsonl").open("a", encoding="utf-8") as handle:
                print(json.dumps(record, allow_nan=False), file=handle)
            if metrics["mae_um"] < best:
                best = metrics["mae_um"]
                save_model_checkpoint(
                    destination / "best.pt", net, metadata, step, metrics, norm, metrics["calibration_scale"]
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--exclude-manifests", type=Path, nargs="*", default=[], help="Lists of camera images used by prior stages."
    )
    parser.add_argument("--initial", type=Path, help="Optional intensity area or phase area checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for logs and best.pt.")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--eval-every", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--fp32-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7191)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
