"""Train the compact area-based diameter estimator, or score a frozen checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from holod3.artifacts import sha256_file
from scripts.calibrate_diameter import metrics
from src.diam.model import AreaDiameterNet, load_model, save_model_checkpoint
from src.diam.train_slice_diammodel import DEFAULT_DATA_ROOT, CropRow, audit_frame_splits, load_rows, read_gray


def inputs(rows: list[CropRow], split: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    selected = [r for r in rows if r.split == split]
    if not selected:
        raise ValueError(f"Missing {split} rows")
    if not all(math.isclose(r.diameter_px * AreaDiameterNet.pitch_um, r.diameter_um, rel_tol=1e-4) for r in selected):
        raise ValueError("AreaDiameterNet requires labels at 10 um/px")
    images = np.stack([read_gray(r.resolved_image_path) for r in selected])
    if images.shape[1:] != (64, 64):
        raise ValueError("AreaDiameterNet requires 64 x 64 grayscale crops")
    x = torch.as_tensor(images, device=device, dtype=torch.float32) / 255
    y = torch.tensor([r.diameter_um for r in selected], device=device, dtype=torch.float32)
    return x, y


def augment(x: torch.Tensor, y: torch.Tensor, rotation: int, flip: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply identical geometric transforms to the image and a weak circular target."""
    n = len(x)
    grid = torch.arange(64, device=x.device)
    shifts = torch.randint(-4, 5, (2, n, 1, 1), device=x.device)
    u = grid.view(1, 1, -1) + shifts[0]
    v = grid.view(1, -1, 1) + shifts[1]
    x = x[torch.arange(n, device=x.device)[:, None, None], v.clamp(0, 63), u.clamp(0, 63)]
    radius = ((u - 31.5).square() + (v - 31.5).square()).sqrt()
    target = (y[:, None, None] / (2 * AreaDiameterNet.pitch_um) - radius + 0.5).clamp(0, 1)
    target = F.avg_pool2d(target, 4)
    if flip:
        x, target = x.flip(2), target.flip(2)
    x, target = x.rot90(rotation, (1, 2)), target.rot90(rotation, (1, 2))
    gain, offset = torch.randn((2, n, 1, 1), device=x.device)
    x = x * (1 + 0.06 * gain) + 0.012 * offset + 0.005 * torch.randn_like(x)
    return x[:, None], target


@torch.inference_mode()
def predict(model: AreaDiameterNet, x: torch.Tensor, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    parts = [model(batch[:, None]) for batch in x.split(batch_size)]
    log_relative, scale = (torch.cat(values).cpu().numpy() for values in zip(*parts, strict=True))
    return np.exp(log_relative) * model.reference_um, scale


def train(args: argparse.Namespace, rows: list[CropRow], device: torch.device) -> None:
    x, y = inputs(rows, "train", device)
    valid, truth = inputs(rows, "valid", device)
    truth = truth.cpu().numpy()
    steps = len(x) // args.batch_size
    if not steps:
        raise ValueError("Training split is smaller than one batch")
    model = AreaDiameterNet().to(device, memory_format=torch.channels_last)
    use_cuda = device.type == "cuda"
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0002, fused=use_cuda)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=args.epochs * steps, pct_start=0.12, div_factor=10, final_div_factor=20
    )
    best = math.inf
    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "manifest_sha256": sha256_file(args.data_root / "crops.csv"),
        "train_rows": len(x),
        "valid_rows": len(valid),
        "bfloat16": bf16,
    }
    print(json.dumps(config))
    norm = {"log_diam_mean": math.log(model.reference_um), "log_diam_std": 1.0}
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(x), device=device)[: steps * args.batch_size]
        for i, idx in enumerate(order.split(args.batch_size)):
            labels = y[idx]
            images, target = augment(x[idx], labels, (i + epoch) % 4, bool(i % 2))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                diameter, scale, logits = model.measurement(images)
            error = (diameter - labels).abs()
            # Fit the scale to detached errors so it cannot reduce the diameter loss.
            scale_loss = (scale.log() + error.detach().clamp(max=15) / scale).mean()
            loss = error.mean() + 0.5 * scale_loss + 12 * F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            schedule.step()
        pred, spread = predict(model, valid, args.batch_size)
        mae = float(np.abs(pred - truth).mean())
        if mae < best:
            best = mae
            factor = float(np.quantile(np.abs(np.log(pred / truth)) / spread, 0.6827))
            summary = metrics(pred, truth, spread * factor)
            save_model_checkpoint(args.output, model, config, epoch + 1, summary, norm, factor)
            print(json.dumps({"epoch": epoch + 1, "valid_mae_um": mae}))
    if not math.isfinite(best):
        raise RuntimeError("No finite validation result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=73)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New checkpoint to select by validation MAE.")
    mode.add_argument("--evaluate", type=Path, help="Evaluate a previously selected area checkpoint.")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.output and args.output.resolve().exists():
        parser.error("Output exists. Choose a new checkpoint path.")
    args.data_root = args.data_root.resolve()
    rows = load_rows(args.data_root / "crops.csv", data_root=args.data_root)
    audit_frame_splits(rows)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.output:
        args.output = args.output.resolve()
        train(args, rows, device)
        return
    model, _, scale, ckpt = load_model(args.evaluate.resolve(), device)
    if type(model) is not AreaDiameterNet:
        parser.error("Expected an AreaDiameterNet checkpoint")
    x, y = inputs(rows, args.split, device)
    pred, sigma = predict(model, x, args.batch_size)
    report = {"split": args.split, "count": len(y), "epoch": ckpt["epoch"], "sha256": sha256_file(args.evaluate)}
    print(json.dumps({**report, **metrics(pred, y.cpu().numpy(), sigma * scale)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
