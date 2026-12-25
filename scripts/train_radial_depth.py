"""Fit a compact radial depth ranker on frame-disjoint training and validation profiles."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from holod3.artifacts import sha256_file
from src.depth.radial import PROFILE_SIZE, RadialRanker, save_radial_checkpoint


def read_manifests(
    paths: list[Path], *, frame_splits: dict[str, str] | None = None
) -> dict[str, list[tuple[Path, int]]]:
    splits = {"train": [], "valid": []}
    primary_ids: set[str] = set()
    profile_ids: set[str] = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                split = row["split"]
                if split not in splits:
                    raise ValueError(f"Unexpected split in {path}. Use only train and valid frames.")
                primary = row["primary_sha256"]
                profile = (path.parent / row["profile"]).resolve()
                digest = sha256_file(profile)
                if len(primary) != 64 or digest != row["profile_sha256"]:
                    raise ValueError(f"Invalid source digest or modified profile: {profile}")
                if primary in primary_ids or digest in profile_ids:
                    raise ValueError(f"Duplicate source frame or profile: {profile}")
                primary_ids.add(primary)
                if frame_splits is not None:
                    frame_splits[primary] = split
                profile_ids.add(digest)
                splits[split].append((profile, int(row["rows"])))
    if not all(splits.values()):
        raise ValueError("Both train and valid frames are required")
    return splits


def load_profiles(files: list[tuple[Path, int]], step: int) -> tuple[torch.Tensor, ...]:
    """Subsample the stored grid, always including the exact final plane."""
    if step < 4 or step % 4:
        raise ValueError("The coarse step must be a positive multiple of four")
    count = sum(n for _, n in files)
    if count < 1:
        raise ValueError("Missing profile rows")
    expected = None
    start = 0
    conditions = torch.empty((count, 8))
    target = torch.empty((count, 2))
    for path, n in files:
        with np.load(path, allow_pickle=False) as data:
            levels = data["planes"]
            if levels.ndim != 1 or len(levels) < 2 or levels[0] != 0 or not np.issubdtype(levels.dtype, np.integer):
                raise ValueError(f"Invalid profile grid: {path}")
            if not np.array_equal(levels[:-1], np.arange(0, int(levels[-1]), 4)):
                raise ValueError(f"Invalid profile spacing: {path}")
            if expected is None:
                expected = levels
                idx = np.flatnonzero((levels % step == 0) | (levels == levels[-1]))
                x = torch.empty((count, len(idx), PROFILE_SIZE), dtype=torch.float16)
            elif not np.array_equal(expected, levels):
                raise ValueError("Inconsistent axial grids across frames")
            desc, cond = data["x"], data["cond"]
            z, d = data["z"], data["d"]
            if n < 1 or desc.shape != (n, len(levels), PROFILE_SIZE) or cond.shape != (n, 8):
                raise ValueError(f"Unexpected radial profile dimensions: {path}")
            # Labels are continuous over the last slice interval too.
            if (
                z.shape != (n,)
                or d.shape != (n,)
                or (d <= 0).any()
                or (z < 0).any()
                or (z >= (int(levels[-1]) + 1) * 100).any()
            ):
                raise ValueError(f"Invalid z or diameter labels: {path}")
            if not all(np.isfinite(a).all() for a in (desc, cond, z, d)):
                raise ValueError(f"Non-finite profile or label: {path}")
            region = slice(start, start + n)
            x[region].copy_(torch.from_numpy(desc[:, idx]))
            conditions[region].copy_(torch.from_numpy(cond))
            target[region].copy_(torch.from_numpy(np.stack([z, d], axis=1)))
            start += n
    return x, conditions, target, torch.as_tensor(expected[idx] * 100, dtype=torch.float32)


def ranking_loss(
    prediction: torch.Tensor, z: torch.Tensor, diameter: torch.Tensor, planes: torch.Tensor, band_um: float
) -> torch.Tensor:
    """Combine a soft axial label, a penalty for distant peaks and an auxiliary size target."""
    score = prediction[:, :, 0]
    delta = planes[None, :] - z[:, None]
    near = torch.softmax(-0.5 * (delta / band_um).square(), dim=1)
    ranking = -(near * score.log_softmax(1)).sum(1)
    penalty = ((delta.abs() - 600) / 1500).clamp(0, 1)
    far = (score.softmax(1) * penalty).sum(1)
    size = (diameter / 120).log()[:, None].expand_as(score)
    auxiliary = F.smooth_l1_loss(prediction[:, :, 1], size, reduction="none", beta=0.12)
    return (ranking + 0.5 * far + (near * auxiliary).sum(1)).mean()


@torch.inference_mode()
def validate(model: RadialRanker, data: tuple[torch.Tensor, ...], device: torch.device) -> dict[str, float]:
    model.eval()
    x, cond, labels, planes = data
    choices = []
    for i in range(0, len(x), 128):
        pred = model(x[i : i + 128].to(device, torch.float32), cond[i : i + 128].to(device))
        if not torch.isfinite(pred).all():
            raise RuntimeError("Non-finite validation prediction")
        choices.append(pred[:, :, 0].argmax(1).cpu())
    err = (planes[torch.cat(choices)] - labels[:, 0]).abs().numpy()
    small = labels[:, 1].numpy() < 75
    mae = float(err.mean())
    risk = float((err > 800).mean())
    outliers = float((err > 5000).mean())
    cost = mae + 6000 * risk + 20000 * outliers + (0.25 * float(err[small].mean()) if small.any() else 0)
    return dict(coarse_mae_um=mae, outside_local_range=risk, over_5mm=outliers, selection_score=cost)


def train(args: argparse.Namespace) -> None:
    frames: dict[str, str] = {}
    parts = read_manifests(args.manifest, frame_splits=frames)
    valid = load_profiles(parts["valid"], args.slice_step)
    x, cond, targets, planes = load_profiles(parts["train"], args.slice_step)
    if not torch.equal(planes, valid[3]):
        raise ValueError("Inconsistent train and valid axial grids")
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        if x.nbytes < min(5 * 2**30, torch.cuda.mem_get_info(device)[0] // 2):
            x = x.to(device)
    cond, targets, planes = cond.to(device), targets.to(device), planes.to(device)
    model = RadialRanker(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0008, fused=use_cuda)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, total_steps=args.steps, pct_start=0.09, div_factor=8, final_div_factor=20
    )
    checkpoints = {max(1, round(args.steps * i / 8)) for i in range(1, 9)}
    best = math.inf
    args.output.mkdir(parents=True, exist_ok=False)
    run = {
        "manifest_sha256": [sha256_file(path) for path in args.manifest],
        "train_rows": len(x),
        "valid_rows": len(valid[0]),
        "steps": args.steps,
        "slice_step": args.slice_step,
        "seed": args.seed,
        "batch": args.batch,
        "model": model.architecture(),
        "bfloat16": use_cuda and torch.cuda.is_bf16_supported(),
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2))
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(len(x), (args.batch,), device=x.device)
        inputs = x[idx].to(device, torch.float32)
        idx = idx.to(device)
        c = cond[idx]
        z, diam = targets[idx].T
        gain = 1 + 0.05 * torch.randn((len(inputs), 1, 1), device=device)
        inputs = inputs * gain
        inputs[:, :, :16] += 0.01 * torch.randn((len(inputs), 1, 1), device=device)
        c[:, :3] += 0.07 * torch.randn_like(c[:, :3])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=run["bfloat16"]):
            prediction = model(inputs, c)
        loss = ranking_loss(prediction, z, diam, planes, 0.65 * args.slice_step * 100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        scheduler.step()
        if step in checkpoints:
            report = validate(model, valid, device)
            text = json.dumps({"step": step, **report}, allow_nan=False)
            print(text, flush=True)
            with (args.output / "validation.jsonl").open("a") as log:
                print(text, file=log)
            if report["selection_score"] < best:
                best = report["selection_score"]
                save_radial_checkpoint(args.output / "current.pt", model, args.slice_step)
                (args.output / "current.pt").replace(args.output / "best.pt")
                (args.output / "best.json").write_text(text)
    # Let subsequent complex-field training detect reuse without retaining the original profile files.
    digest = sha256_file(args.output / "best.pt")
    with (args.output / "best.frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["radial_sha256", "primary_sha256", "split"])
        writer.writerows((digest, primary, split) for primary, split in frames.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory.")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--slice-step", type=int, choices=[4, 8, 12, 16], default=8)
    parser.add_argument("--seed", type=int, default=613)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1:
        parser.error("steps and batch size must be positive")
    train(args)


if __name__ == "__main__":
    main()
