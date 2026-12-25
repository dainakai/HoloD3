"""Train the complex-field refiner on candidates from a frozen radial depth model."""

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
from scripts.train_radial_depth import read_manifests
from src.depth.complex import SpatialRefiner, save_complex_checkpoint
from src.depth.radial import load_radial_checkpoint
from src.detection.complex_focus import EXCLUSION, PEAKS

MARGIN = 2.5


def verify_sources(
    manifests: list[Path], parent: Path, radial_sha256: str
) -> tuple[dict[str, list[tuple[Path, int]]], int, int]:
    """Reject training reuse across stages, including training on a prior validation image."""
    frames = {}
    with parent.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image, split = row["primary_sha256"], row["split"]
            if row["radial_sha256"] != radial_sha256 or len(image) != 64 or split not in ("train", "valid"):
                raise ValueError("Invalid radial frame record or checkpoint SHA-256")
            if image in frames:
                raise ValueError("Duplicate radial source image")
            frames[image] = split
    if "train" not in frames.values():
        raise ValueError("Missing radial training frame records")
    parts = read_manifests(manifests)
    sampling = set()
    for path in manifests:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["radial_sha256"] != radial_sha256:
                    raise ValueError("Complex profiles were extracted from a different radial checkpoint")
                prior = frames.get(row["primary_sha256"])
                if prior is not None and (prior, row["split"]) != ("valid", "valid"):
                    raise ValueError("Training frame reused across depth stages")
                sampling.add((int(row["slice_step"]), int(row["slice_count"])))
    if len(sampling) != 1:
        raise ValueError("Inconsistent complex depth grids")
    step, count = sampling.pop()
    if step not in (4, 8, 12, 16) or count <= 0:
        raise ValueError("Invalid complex depth grid")
    return parts, step, count


def load_examples(files: list[tuple[Path, int]], *, training: bool, step: int, count: int) -> dict[str, torch.Tensor]:
    """Use a fixed-width CPU buffer so the training set can exceed device memory."""
    shapes = {
        "x": (PEAKS, 2, 64, 64),
        "features": (PEAKS, 14),
        "centres": (4,),
        "scores": (PEAKS,),
        "coarse": (PEAKS,),
        "target": (2,),
    }
    if training:
        shapes["geometry"] = (PEAKS, 3)
    n = sum(rows for _, rows in files)
    if not files or any(rows <= 0 for _, rows in files):
        raise ValueError("Expected nonempty complex profiles")
    data = {
        name: torch.empty((n, *shape), dtype=torch.uint8 if name == "x" else torch.float32)
        for name, shape in shapes.items()
    }
    begin = 0
    for path, rows in files:
        with np.load(path, allow_pickle=False) as sample:
            if ("geometry" in sample) != training:
                raise ValueError("Geometry supervision must appear only on training frames")
            for name, shape in shapes.items():
                arr = sample[name]
                if arr.shape != (rows, *shape) or (name == "x" and arr.dtype != np.uint8):
                    raise ValueError(f"Invalid {name} dimensions or encoding in {path}")
                data[name][begin : begin + rows].copy_(torch.from_numpy(arr))
        begin += rows
    if not all(torch.isfinite(v).all() for k, v in data.items() if k != "x"):
        raise ValueError("Non-finite complex input or label")
    z, d = data["target"].T
    coarse = data["coarse"]
    grid_ok = ((coarse % (step * 100) == 0) | (coarse == (count - 1) * 100)) & (coarse >= 0)
    separated = coarse.sort(dim=1).values.diff(dim=1) > EXCLUSION * 100
    if not grid_ok.all() or (coarse > (count - 1) * 100).any() or not separated.all():
        raise ValueError("Expected separated candidates on the acquisition grid")
    if (z < 0).any() or (z >= count * 100).any() or (d <= 0).any():
        raise ValueError("Depth or diameter label outside the acquisition")
    if training and (data["geometry"][..., 2] < 0).any():
        raise ValueError("Negative mask diameter")
    if (data["scores"].diff(dim=1) > 0).any() or not torch.allclose((data["scores"] - 8) / 6, data["features"][..., 8]):
        raise ValueError("Invalid complex candidate scores or ordering")
    return data


def transform(
    x: torch.Tensor, features: torch.Tensor, centres: torch.Tensor, geometry: torch.Tensor, step: int
) -> tuple[torch.Tensor, ...]:
    """Apply the same rotation and reflection to the field, boxes, segmentation centres and mask labels."""
    turns = (step // 2) % 4

    def rotate(pair: torch.Tensor) -> torch.Tensor:
        u, v = pair.unbind(-1)
        if step % 2:
            v = -v
        for _ in range(turns):
            u, v = v, -u
        return torch.stack((u, v), dim=-1)

    if step % 2:
        x = x.flip(-2)
    x = x.rot90(turns, (-2, -1))
    features = features.clone()
    if turns % 2:
        features[..., 2].neg_()
    centres = rotate(centres.reshape(-1, 2, 2)).reshape(-1, 4)
    geometry = torch.cat((rotate(geometry[..., :2]), geometry[..., 2:]), dim=-1)
    return x, features, centres, geometry


def spatial_loss(
    output: tuple[torch.Tensor, ...], geometry: torch.Tensor, delta: torch.Tensor, diameter: torch.Tensor
) -> torch.Tensor:
    """Combine focus ranking, axial and size regression, and auxiliary occupancy and centroid supervision."""
    prediction, logits, centres = output
    score, dz, quality, log_d = prediction.reshape(*delta.shape, 4).unbind(-1)
    distance = delta.abs()
    eligible = distance <= 1500
    good = eligible.any(dim=1)
    weight = eligible.float() * (1 - (distance - 900).clamp(0, 600) / 900)
    ce = F.cross_entropy(score, distance.argmin(1), reduction="none")
    ranking = (ce * good).sum() / good.sum().clamp_min(1)
    depth = F.smooth_l1_loss(dz / 100, delta / 100, beta=0.15, reduction="none")
    expected_size = (diameter / 120).log()[:, None].expand_as(log_d)
    size = F.smooth_l1_loss(log_d, expected_size, beta=0.03, reduction="none")
    regression = ((depth + 2 * size) * weight).sum() / weight.sum().clamp_min(1)
    confidence = F.binary_cross_entropy_with_logits(quality, eligible.float())

    target = geometry.reshape(-1, 3)
    x, y, d = target.unbind(1)
    axis = torch.arange(64, device=x.device) - 31.5
    radius = (
        (axis[None, None, :] - x[:, None, None]).square() + (axis[None, :, None] - y[:, None, None]).square()
    ).sqrt()
    coverage = F.avg_pool2d((d[:, None, None] / 20 - radius + 0.5).clamp(0, 1), 4)
    present = (d > 0).float()
    w = 0.18 + present
    seg = F.binary_cross_entropy_with_logits(logits, coverage, reduction="none").mean((1, 2))
    offset = F.smooth_l1_loss(centres, target[:, :2], beta=0.5, reduction="none").mean(1)
    # Tiny and truncated targets have less reliable centroids.
    loc = present * (d / 60).clamp(max=1) * (target[:, :2].abs().amax(1) + d / 20 <= 32)
    return (
        3 * ranking
        + regression
        + 0.3 * confidence
        + 5 * (seg * w).sum() / w.sum()
        + 0.1 * (offset * loc).sum() / loc.sum().clamp_min(1)
    )


def inputs(x: torch.Tensor, features: torch.Tensor, centres: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return x.flatten(0, 1), features.flatten(0, 1), centres.repeat_interleave(PEAKS, dim=0)


@torch.inference_mode()
def validate(
    model: SpatialRefiner, data: dict[str, torch.Tensor], device: torch.device, count: int, margin: float = MARGIN
) -> dict[str, float]:
    model.eval()
    parts = []
    for start in range(0, len(data["x"]), 192):
        images = [data[name][start : start + 192].to(device) for name in ("x", "features", "centres")]
        parts.append(model(*inputs(*images)).view(-1, PEAKS, 4).cpu())
    result = torch.cat(parts)
    if not torch.isfinite(result).all():
        raise RuntimeError("Non-finite complex depth prediction")
    gap = data["scores"][:, 0] - data["scores"][:, 1]
    pick = torch.where(gap < margin, result[..., 0].argmax(1), 0)
    z = (data["coarse"] + result[..., 1]).clamp(0, (count - 1) * 100)
    err = (z[torch.arange(len(pick)), pick] - data["target"][:, 0]).abs().numpy()
    small = data["target"][:, 1].numpy() < 75
    mae = float(err.mean())
    median = float(np.median(err))
    p95 = float(np.percentile(err, 95))
    outliers = float((err > 5000).mean())
    cost = mae + 15000 * outliers + 3 * median + 0.3 * p95 + (0.2 * float(err[small].mean()) if small.any() else 0)
    return dict(mae_um=mae, median_um=median, p95_um=p95, over_5mm=outliers, selection_score=cost)


def train(args: argparse.Namespace) -> None:
    if args.steps < 1 or args.batch < 1:
        raise ValueError("Expected a positive training duration and batch size")
    if not math.isfinite(args.margin) or args.margin < 0:
        raise ValueError("Expected a finite nonnegative candidate margin")
    digest = sha256_file(args.radial)
    parent = args.radial.with_suffix(".frames.csv")
    parts, step, count = verify_sources(args.manifest, parent, digest)
    ranker, _ = load_radial_checkpoint(
        args.radial, torch.device("cpu"), slice_step=step, pixel_pitch_um=10, slice_spacing_um=100
    )
    if not ranker.condition:
        raise ValueError("Complex depth needs a conditioned radial ranker")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    data = load_examples(parts["train"], training=True, step=step, count=count)
    valid = load_examples(parts["valid"], training=False, step=step, count=count)
    gap = data["scores"][:, 0] - data["scores"][:, 1]
    ambiguous = (gap < args.margin).nonzero().flatten()
    n = len(gap)
    run = dict(
        steps=args.steps,
        batch=args.batch,
        seed=args.seed,
        margin=args.margin,
        slice_step=step,
        slice_count=count,
        train_rows=n,
        valid_rows=len(valid["x"]),
        ambiguous_rows=len(ambiguous),
        radial_sha256=digest,
        radial_frames_sha256=sha256_file(parent),
        manifest_sha256=[sha256_file(p) for p in args.manifest],
        bfloat16=cuda and torch.cuda.is_bf16_supported(),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(run, indent=2))
    if cuda and sum(t.nbytes for t in data.values()) < torch.cuda.mem_get_info(device)[0] * 0.65:
        data = {k: t.to(device) for k, t in data.items()}
        ambiguous = ambiguous.to(device)
    sample_device = data["x"].device
    model = SpatialRefiner().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001, fused=cuda)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.002, total_steps=args.steps, pct_start=0.08, div_factor=8, final_div_factor=25
    )
    checkpoints = {max(1, round(args.steps * i / 10)) for i in range(1, 11)}
    best = math.inf
    for i in range(1, args.steps + 1):
        model.train()
        rows = torch.randint(n, (args.batch,), device=sample_device)
        if len(ambiguous):
            k = args.batch // 3
            rows[:k] = ambiguous[torch.randint(len(ambiguous), (k,), device=sample_device)]
        batch = {name: t[rows].to(device) for name, t in data.items() if name != "scores"}
        x, features, centres, geometry = transform(
            batch["x"], batch["features"], batch["centres"], batch["geometry"], i
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=run["bfloat16"]):
            out = model.measure(*inputs(x, features, centres))
        loss = spatial_loss(out, geometry, batch["target"][:, :1] - batch["coarse"], batch["target"][:, 1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        schedule.step()
        if i in checkpoints:
            report = validate(model, valid, device, count, args.margin)
            text = json.dumps({"step": i, **report}, allow_nan=False)
            print(text, flush=True)
            with (args.output / "validation.jsonl").open("a") as log:
                print(text, file=log)
            if report["selection_score"] < best:
                best = report["selection_score"]
                tmp = args.output / "current.pt"
                save_complex_checkpoint(tmp, args.radial, model, expected_radial_sha256=digest, margin=args.margin)
                tmp.replace(args.output / "best.pt")
                (args.output / "best.json").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--radial", type=Path, required=True, help="Radial checkpoint with adjacent .frames.csv.")
    parser.add_argument("--output", type=Path, required=True, help="New training directory.")
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument(
        "--margin", type=float, default=MARGIN, help="Rescore alternatives below this radial score gap."
    )
    parser.add_argument("--seed", type=int, default=9981)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
