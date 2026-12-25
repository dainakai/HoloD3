"""Train an optional bounded depth correction on uncorrected phase crops from a frozen depth model."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from holod3.artifacts import sha256_file
from scripts.train_phase_diameter import decode, load_examples, read_phase_sources
from src.depth.axial import MAX_SHIFT_UM, AxialRefiner, save_axial_checkpoint


def load_axial_examples(files: list[tuple[Path, int]]) -> tuple[torch.Tensor, ...]:
    """The diameter preparer stores predicted minus true depth. The network learns the opposite sign."""
    raw, target = load_examples(files)
    features = torch.empty(len(raw), 4)
    limits = torch.empty(len(raw), 2)
    start = 0
    for path, n in files:
        with np.load(path, allow_pickle=False) as data:
            if "axial_features" not in data or "shift_bounds_um" not in data:
                raise ValueError("Prepare fresh phase profiles without axial correction")
            info, bounds = data["axial_features"], data["shift_bounds_um"]
            if (
                info.shape != (n, 4)
                or bounds.shape != (n, 2)
                or not np.isfinite(info).all()
                or not np.isfinite(bounds).all()
                or (bounds[:, 0] > 0).any()
                or (bounds[:, 1] < 0).any()
            ):
                raise ValueError(f"Invalid axial features or shift bounds in {path}")
            features[start : start + n].copy_(torch.from_numpy(info))
            limits[start : start + n].copy_(torch.from_numpy(bounds))
            start += n
    labels = torch.stack((-target[:, 3], (target[:, 0] / 140).log()), dim=1)
    return raw, features, labels, limits


def phase_kernel(device: torch.device) -> torch.Tensor:
    """Angular spectrum of a 64-pixel field at 10 µm sampling, with the common phase removed."""
    f = torch.fft.fftfreq(64, d=10.0, device=device)
    q = 0.6328**2 * (f[:, None].square() + f[None, :].square())
    return ((2 * math.pi / 0.6328) * q) / (1 + torch.sqrt(1 - q))


def augment(
    raw: torch.Tensor, info: torch.Tensor, target: torch.Tensor, step: int, phase: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate a known defocus on every third update. Adjust both the input offset and the residual."""
    image = decode(raw)
    if step % 3 == 1:
        shift = (torch.rand(len(raw), device=raw.device) * 2 - 1) * 160
        field = torch.complex(image[:, 1], image[:, 2])
        local = torch.fft.ifft2(torch.fft.fft2(field) * torch.exp(1j * shift[:, None, None] * phase))
        image = torch.stack((local.abs().square().clamp(0, 1), local.real, local.imag), dim=1)
        target, info = target.clone(), info.clone()
        target[:, 0] -= shift
        info[:, 0] += shift / 800
    if step % 8 >= 4:
        image = image.flip(-1)
    return image.rot90(step % 4, (-2, -1)), info, target


def objective(prediction: tuple[torch.Tensor, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    shift, log_size = prediction
    truth = target[:, 0]
    residual = shift - truth.clamp(-MAX_SHIFT_UM, MAX_SHIFT_UM)
    near = truth.abs() <= 800
    depth_loss = (residual.square() + 36).sqrt() / 60
    auxiliary = (log_size - target[:, 1]).abs()
    return ((depth_loss + 0.18 * auxiliary) * near).sum() / near.sum().clamp_min(1)


@torch.inference_mode()
def validate(
    model: AxialRefiner, examples: tuple[torch.Tensor, ...], device: torch.device, counts: list[int]
) -> dict[str, float]:
    """Use every validation match, including distant errors. Average the selection score over datasets."""
    raw, features, labels, bounds = examples
    model.eval()
    shifts = [
        model(decode(x.to(device)), info.to(device))[0].cpu()
        for x, info in zip(raw.split(384), features.split(384), strict=True)
    ]
    shift = torch.cat(shifts).clamp(bounds[:, 0], bounds[:, 1])
    error = (shift.double() - labels[:, 0].double()).abs()
    if not torch.isfinite(error).all():
        raise ValueError("Non-finite axial prediction or target")
    scores = []
    for e in error.split(counts):
        scores.append(0.55 * e.clamp_max(800).mean() + 0.25 * e.quantile(0.5) + 0.20 * e.quantile(0.95) / 3)
    return dict(
        score=torch.stack(scores).mean().item(),
        mae_um=error.mean().item(),
        median_um=error.quantile(0.5).item(),
        p95_um=error.quantile(0.95).item(),
        over_5mm=int((error > 5000).sum()),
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
        torch.backends.cudnn.benchmark = False
    parts, source = read_phase_sources(args.manifests, args.exclude_manifests)
    if source.axial_sha256:
        raise ValueError("Axial fitting requires uncorrected phase crops")
    counts = []
    for path in args.manifests:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = sum(int(r["rows"]) for r in csv.DictReader(handle) if r["split"] == "valid")
            if rows:
                counts.append(rows)
    model = AxialRefiner().to(device, memory_format=torch.channels_last)
    raw, info, targets, _ = load_axial_examples(parts["train"])
    valid = load_axial_examples(parts["valid"])
    if cuda and raw.nbytes + info.nbytes + targets.nbytes < 0.6 * torch.cuda.mem_get_info(device)[0]:
        raw, info, targets = raw.to(device), info.to(device), targets.to(device)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    parent = dict(depth_sha256=source.depth_sha256, slice_step=source.slice_step, max_candidates=source.max_candidates)
    config = dict(
        **parent,
        manifests=[sha256_file(p) for p in args.manifests],
        exclude_manifests=[sha256_file(p) for p in args.exclude_manifests],
        fused_radial_reductions=source.fused_radial_reductions,
        seed=args.seed,
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        eval_every=args.eval_every,
        fp32_steps=args.fp32_steps,
        train_rows=len(raw),
        valid_rows=sum(counts),
        valid_groups=counts,
    )
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001, fused=cuda)
    schedule = None
    if args.steps > 2:
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=args.steps, pct_start=max(0.10, 2 / args.steps),
            div_factor=8, final_div_factor=30,
        )
    phase = phase_kernel(device)
    bf16 = cuda and torch.cuda.is_bf16_supported()
    best = math.inf
    for step in range(args.steps + 1):
        if step:
            model.train()
            idx = torch.randint(len(raw), (args.batch,), device=raw.device)
            image, features, labels = augment(raw[idx].to(device), info[idx].to(device), targets[idx].to(device), step, phase)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and step <= args.steps - args.fp32_steps):
                prediction = model(image, features)
            loss = objective(prediction, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            if schedule is not None:
                schedule.step()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = validate(model, valid, device, counts)
            record = json.dumps(dict(step=step, **metrics), allow_nan=False)
            print(record, flush=True)
            with (destination / "curve.jsonl").open("a", encoding="utf-8") as handle:
                print(record, file=handle)
            if metrics["score"] < best:
                best = metrics["score"]
                save_axial_checkpoint(destination / "best.pt", model, **parent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude-manifests", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.0014)
    parser.add_argument("--fp32-steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=631925)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
