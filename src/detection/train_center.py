"""Train or fine-tune a HoloD3 Center detector with the core dependencies."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim.swa_utils import get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from holod3.center_backend import CenterDetector
from src.detection.center_data import CenterCrops, collate_crops

ARCH = {"widths": [32, 64, 96, 144], "blocks": [2, 2, 2, 2], "quality": True}


def _box_loss(reg: Tensor, offsets: Tensor, sizes: Tensor) -> tuple[Tensor, Tensor]:
    """Regress subcell offsets and log sizes, with an additional generalized IoU penalty."""
    target = torch.cat((offsets, torch.log(sizes / 12)), 1)
    error = F.smooth_l1_loss(reg, target, reduction="none", beta=0.1)
    half = reg[:, 2:].clamp(-3, 3).exp() * 6
    distance = 2 * (reg[:, :2] - offsets).abs()
    overlap = torch.minimum(torch.minimum(sizes, half * 2), half + sizes * 0.5 - distance).clamp_min(0)
    union = sizes.prod(1) + 4 * half.prod(1) - overlap.prod(1)
    enclosing = torch.maximum(torch.maximum(sizes, 2 * half), distance + sizes * 0.5 + half).prod(1)
    iou = overlap.prod(1) / union
    penalty = (1 - iou) + (1 - union / enclosing)
    count = max(1, len(reg))
    loss = error[:, :2].sum() / count + 0.85 * (error[:, 2:].sum() / count) + 0.8 * (penalty.sum() / count)
    return loss, iou.detach()


@torch.no_grad()
def _negative_peaks(output: Tensor, boxes: Tensor, frame_ids: Tensor) -> tuple[Tensor, Tensor]:
    """Select strong unlabeled peaks while excluding crop borders and annotated particles."""
    n, _, h, w = output.shape
    heat = output[:, 0].sigmoid()
    score = heat * (0.4 + 0.6 * output[:, 5].sigmoid())
    ids = torch.arange(h * w, device=output.device)
    _, maxima = F.max_pool2d(score[:, None], 3, 1, 1, return_indices=True)
    values, loc = score.flatten(1).masked_fill(maxima.flatten(1) != ids, -1).topk(min(64, h * w))
    cells = torch.stack((loc % w, loc // w), dim=2)
    offsets = output[:, 1:3].flatten(2).gather(2, loc[:, None].expand(-1, 2, -1)).transpose(1, 2)
    pos = 2 * (cells.float() + 0.5 + offsets.clamp(-1, 1))
    # Training crops are square and the peak map has stride two.
    interior = torch.minimum(pos, 2 * w - pos).amin(2) > 4
    weight = (values > 0) * interior * ((heat.flatten(1).gather(1, loc) - 0.20) / 0.30).clamp(0, 1).square()
    if len(boxes):
        distances = torch.cdist(pos, boxes[:, :2].expand(n, -1, -1), compute_mode="donot_use_mm_for_euclid_dist")
        distances.masked_fill_(frame_ids[None, None] != torch.arange(n, device=output.device)[:, None, None], 1e5)
        center = (boxes[:, :2] / 2).long().clamp(0, w - 1)
        occupied = torch.zeros_like(score, dtype=torch.bool)
        occupied[frame_ids, center[:, 1], center[:, 0]] = True
        weight *= ~occupied.flatten(1).gather(1, loc)
        weight *= ((distances.amin(2) - 4) / 2).clamp(0, 1)
    return loc, weight


class CenterLoss:
    """Focal peak loss with a size-dependent tolerance, box regression and quality prediction."""

    def __init__(self, device: torch.device, heat_sigma: float = 0.072, negative_quality: float = 0) -> None:
        if not math.isfinite(heat_sigma) or heat_sigma <= 0:
            raise ValueError("Use a finite positive heatmap scale.")
        self.heat_sigma = heat_sigma
        if not math.isfinite(negative_quality) or negative_quality < 0:
            raise ValueError("Use a finite nonnegative weight for negative quality loss.")
        self.negative_quality = negative_quality
        radius = torch.arange(-10, 11, device=device)
        dy, dx = torch.meshgrid(radius, radius, indexing="ij")
        self.dx, self.dy = dx.flatten()[None], dy.flatten()[None]
        self.distance2 = (self.dx**2 + self.dy**2).float()

    def __call__(self, output: Tensor, boxes: Tensor, frame_ids: Tensor) -> Tensor:
        n, _, h, w = output.shape
        fields = output.permute(0, 2, 3, 1).reshape(-1, 6).float()
        xy = boxes[:, :2] / 2
        cell = xy.long().clamp(0, w - 1)
        ids = (frame_ids * h + cell[:, 1]) * w + cell[:, 0]
        sizes = boxes[:, 2:4].clamp(1, 128)
        side = sizes.mean(1)
        sigma = (side * self.heat_sigma).clamp(0.6, 3.7)
        x = (cell[:, :1] + self.dx).clamp(0, w - 1)
        y = (cell[:, 1:] + self.dy).clamp(0, h - 1)
        neighbors = (frame_ids[:, None] * h + y) * w + x
        gaussian = (-self.distance2 / (2 * sigma[:, None] ** 2)).exp()
        heat = fields.new_zeros(n * h * w)
        heat.scatter_reduce_(0, neighbors.flatten(), gaussian.flatten(), reduce="amax")
        logits = fields[:, 0]
        probability = logits.sigmoid()
        positive = F.softplus(-logits[ids]) * (1 - probability[ids]).square()
        negative = F.softplus(logits) * probability.square() * (1 - heat).pow(4)
        gain = torch.where(side < 7, 1.1, 1.0)
        if boxes.size(1) == 5:
            gain = gain * (1 + boxes[:, 4])
        count = max(1, len(ids))
        peaks = ((gain * positive).sum() + negative.sum()) / count
        regression, iou = _box_loss(fields[ids, 1:5], xy - cell.float() - 0.5, sizes)
        quality = ((iou - 0.4) * 1.6666667).clamp(0, 1)
        score = F.binary_cross_entropy_with_logits(fields[ids, 5], quality, reduction="sum") / count
        loss = peaks + regression + 0.6 * score
        if self.negative_quality:
            maps = output.float()
            loc, weight = _negative_peaks(maps, boxes, frame_ids)
            quality_logits = maps[:, 5].flatten(1).gather(1, loc)
            loss = loss + self.negative_quality * (F.softplus(quality_logits) * weight).sum() / count
        return loss


def _save(path: Path, model: CenterDetector, step: int, large_size_power: float = 0.18) -> None:
    state = {
        "schema": "holod3_center_v1",
        "arch": ARCH,
        "state": model.state_dict(),
        "step": step,
        "inference": {
            "bf16": True,
            "framewise": True,
            "size_power": 0.18,
            "large_size_power": large_size_power,
            "overlap_decay": 0.4,
        },
    }
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(path)


def _learning_rate(step: int, steps: int, peak: float = 0.0015) -> float:
    warm = min(400, steps // 10)
    fraction = max(0, (step - warm) / (steps - warm))
    return peak * min(1, step / max(warm, 1)) * (0.04 + 0.48 * (1 + math.cos(math.pi * fraction)))


def _initialize(model: CenterDetector, weights: Path | None) -> str | None:
    """Start a fresh optimizer and discard any calibration from the source model."""
    if weights is None:
        nn.init.constant_(model.center[-1].bias, -4)
        nn.init.zeros_(model.box[-1].bias)
        return None
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema") != "holod3_center_v1" or state.get("arch") != ARCH:
        raise ValueError("Expected a Center checkpoint with the same architecture.")
    model.load_state_dict(state["state"], strict=True)
    return hashlib.sha256(weights.read_bytes()).hexdigest()


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Choose cpu or cuda with an optional device index.")
    bf16 = use_cuda and torch.cuda.get_device_capability(device)[0] >= 8
    if args.steps < 1 or args.batch_size < 1 or args.workers < 0 or args.save_every < 0:
        raise ValueError("Use positive steps and batch size, nonnegative workers and save interval.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.large_size_power <= 1:
        raise ValueError("Use a finite positive learning rate and a large-size exponent in [0, 1].")
    if args.run_dir.exists():
        raise FileExistsError(f"Choose a new run directory. Already exists at {args.run_dir}")
    cv2.setNumThreads(1)
    criterion = CenterLoss(device, args.heat_sigma, args.negative_quality)
    torch.manual_seed(args.seed)
    model = CenterDetector(**ARCH).to(device=device, memory_format=torch.channels_last)
    source_sha256 = _initialize(model, args.initial_weights)
    data = CenterCrops(
        args.data,
        args.synthetic,
        count=args.steps * args.batch_size,
        crop_size=args.crop_size,
        seed=args.seed,
        annotation_bias=args.annotation_bias,
        faint_fraction=args.faint_fraction,
        faint_gain=args.faint_gain,
        level_probability=args.level_probability,
        veil_probability=args.veil_probability,
    )
    counts = [len(group) for group in data.sources]
    settings = dict(vars(args), arch=ARCH, frames=counts, data_sha256=data.sha256, torch=torch.__version__, bf16=bf16)
    settings["initial_sha256"] = source_sha256
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "training.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
    print(f"Unique experimental, synthetic and additional frames: {counts}", flush=True)
    loader = DataLoader(
        data, batch_size=args.batch_size, num_workers=args.workers, pin_memory=use_cuda, collate_fn=collate_crops
    )

    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    source = [t for t in model.state_dict().values() if t.is_floating_point()]
    shadow = [t for t in ema.state_dict().values() if t.is_floating_point()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.003, fused=use_cuda)
    for step, (images, boxes, frame_ids) in enumerate(loader, start=1):
        lr = _learning_rate(step, args.steps, args.lr)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        inputs = images.to(device=device, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            output = model(inputs)
        loss = criterion(output, boxes.to(device, non_blocking=True), frame_ids.to(device, non_blocking=True))
        loss.backward()
        save = args.save_every > 0 and step % args.save_every == 0
        report = step in (1, args.steps) or step % 200 == 0 or save
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True, error_if_nonfinite=report)
        optimizer.step()
        average = get_ema_multi_avg_fn(decay=1 - max(0.005, 2 / (2 + step)))
        average(shadow, source, step)
        if report:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Non-finite loss at step {step}.")
            print(f"Step {step}/{args.steps}  lr {lr:.6f}  loss {value:.5f}", flush=True)
        if step == args.steps:
            _save(args.run_dir / "center.pt", ema, step, args.large_size_power)
        elif save:
            _save(args.run_dir / f"step-{step:06d}.pt", ema, step, args.large_size_power)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/downloaded/detector-mixed"))
    parser.add_argument(
        "--synthetic",
        type=Path,
        action="append",
        default=[],
        help="Additional simulation folder. Repeat for each training set.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=416)
    parser.add_argument("--seed", type=int, default=26122253)
    parser.add_argument("--initial-weights", type=Path, help="Initialize from a Center checkpoint without calibration.")
    parser.add_argument("--lr", type=float, default=0.0015, help="Peak learning rate after warm-up.")
    parser.add_argument(
        "--annotation-bias",
        type=float,
        nargs=4,
        metavar=("DX", "DY", "SW", "SH"),
        help="Preserve the training set's measured center offsets (px) and size ratios under augmentation.",
    )
    parser.add_argument("--faint-fraction", type=float, default=0, help="Chance to target a faint simulated particle.")
    parser.add_argument("--faint-gain", type=float, default=0, help="Extra positive loss weight for faint particles.")
    parser.add_argument("--heat-sigma", type=float, default=0.072, help="Heatmap width relative to the box size.")
    parser.add_argument("--level-probability", type=float, default=0, help="Chance to shift the black level.")
    parser.add_argument("--veil-probability", type=float, default=0, help="Chance to reduce particle contrast.")
    parser.add_argument("--negative-quality", type=float, default=0, help="Weight for distant false peaks.")
    parser.add_argument("--large-size-power", type=float, default=0.18, help="Large-box score discount exponent.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Interval for intermediate inference checkpoints. Zero saves only the final model.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args(argv))


if __name__ == "__main__":
    main()
