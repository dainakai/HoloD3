"""Fit bounded per-frame residuals on all detections, with losses restricted to matched particles."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from holod3.artifacts import sha256_file
from scripts.prepare_frame_correction import parents
from scripts.train_phase_diameter import read_phase_sources
from src.detection.frame_correction import FEATURES, FORMAT, LIMITS, MAX_Z_UM, FrameCorrection, FrameNet

TARGETS = ("depth", "diameter")
SCALES = (40.0, 1.0)
MIN_GAIN = (0.15, 0.004)
TAIL = (5000.0, 20.0)


def sources(manifests: list[Path], exclude: list[Path], comparison: Path):
    """Verify both cameras, the paired models and all saved profiles before loading any labels."""
    parts, source = read_phase_sources(manifests, exclude)
    digest = sha256_file(comparison)
    depth, axial, diameter = parents(comparison)
    if (source.depth_sha256, source.axial_sha256, source.slice_step, source.max_candidates) != (depth, axial, 16, 13):
        raise ValueError("Depth search settings or parent models disagree with the focus comparison checkpoint")
    counts = []
    for path in manifests:
        count = 0
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if (
                    row.get("diameter_sha256") != diameter or row.get("comparison_sha256") != digest
                    or int(row["rows"]) != int(row["detections"])
                ):
                    raise ValueError("Use complete detection tables from the original focus comparison model")
                if row["split"] == "valid":
                    count += int(row["rows"])
        if count:
            counts.append(count)
    return parts, counts


@dataclass
class Frames:
    x: np.ndarray
    base: np.ndarray
    truth: np.ndarray
    counts: np.ndarray

    @property
    def fallback(self) -> np.ndarray:
        return self.x[:, FEATURES.index("fallback")].astype(bool)


def load_frames(files: list[tuple[Path, int]]) -> Frames:
    data = []
    for path, n in files:
        with np.load(path, allow_pickle=False) as a:
            x, ids, base, truth = a["x"], a["row_id"], a["base"], a["truth"]
            if (
                n <= 0 or ids.shape != (n,) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != n or (ids < 0).any()
                or a["columns"].tolist() != list(FEATURES) or x.shape != (n, len(FEATURES)) or x.dtype != np.float32
                or not np.isfinite(x).all() or not np.isin(x[:, FEATURES.index("fallback")], [0., 1.]).all()
            ):
                raise ValueError(f"Invalid detections or feature order in {path}")
            if (
                base.shape != (n, 2) or base.dtype.kind != "f" or not np.isfinite(base).all()
                or (base[:, 0] < 0).any() or (base[:, 0] > MAX_Z_UM).any() or (base[:, 1] <= 0).any()
                or not np.array_equal(base[:, 0].astype(np.float32), x[:, FEATURES.index("depth")])
                or truth.shape != (n, 2) or truth.dtype.kind != "f" or np.isinf(truth).any()
                or not np.array_equal(np.isnan(truth[:, 0]), np.isnan(truth[:, 1])) or (truth[:, 1] <= 0).any()
            ):
                raise ValueError(f"Invalid measurements or labels in {path}")
            data.append((x, base, truth))
    return Frames(*(np.concatenate(v) for v in zip(*data, strict=True)), np.array([n for _, n in files]))


class Batch:
    def __init__(self, frames: Frames, device: torch.device) -> None:
        counts = frames.counts
        self.size = len(counts)
        # Use the detector's default capacity for reproducibility. Never truncate larger groups.
        width = max(600, int(counts.max()))
        mask = np.arange(width)[None] < counts[:, None]

        def pack(values: np.ndarray) -> torch.Tensor:
            result = np.zeros((*mask.shape, values.shape[1]), dtype=np.float32)
            result[mask] = values
            return torch.as_tensor(result, device=device)

        self.x = pack(frames.x)
        self.valid = torch.as_tensor(mask, device=device)
        residual = frames.truth - frames.base
        use = np.isfinite(residual)
        use[:, 1] &= ~frames.fallback
        if not use.any(axis=0).all():
            raise ValueError("Each split needs matches for both depth and non-fallback diameter")
        self.target = pack(np.nan_to_num(residual).clip(-np.asarray(LIMITS), LIMITS))
        self.supervised = pack(use)


def loss(model: FrameNet, batch: Batch, index: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    delta = model(batch.x[index], batch.valid[index])
    error = (delta - batch.target[index]) / scales
    weight = batch.supervised[index]
    return ((error.square() + 0.04**2).sqrt() * weight).sum((0, 1)) / weight.sum((0, 1)).clamp_min(1)


@torch.inference_mode()
def predict(model: FrameNet, batch: Batch) -> np.ndarray:
    blocks = [model(x, mask) for x, mask in zip(batch.x.split(16), batch.valid.split(16), strict=True)]
    delta = torch.cat(blocks)[batch.valid].cpu().numpy().astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite frame correction")
    return delta


def interval(change: np.ndarray, counts: np.ndarray) -> list[float]:
    """Paired bootstrap of particle MAE, resampling whole images including those with no matches."""
    offsets = counts.cumsum() - counts
    sums = np.add.reduceat(np.nan_to_num(change), offsets)
    n = np.add.reduceat(np.isfinite(change).astype(int), offsets)
    rng = np.random.default_rng(133)
    values = []
    for start in range(0, 5000, 128):
        idx = rng.integers(len(counts), size=(min(5000 - start, 128), len(counts)))
        denom = n[idx].sum(axis=1)
        good = denom > 0
        values.append(sums[idx].sum(axis=1)[good] / denom[good])
    return np.quantile(np.concatenate(values), [0.025, 0.975]).tolist()


def evaluate(frames: Frames, delta: np.ndarray, groups: list[int], target: int) -> dict:
    """Require improvement across the pooled images and check each validation manifest separately."""
    p = frames.base[:, target]
    truth = frames.truth[:, target]
    corrected = p + delta[:, target]
    if target == 0:
        corrected = corrected.clip(0.0, MAX_Z_UM)
    else:
        corrected = np.where(frames.fallback, p, np.maximum(corrected, 0.1))
    before, after = abs(p - truth), abs(corrected - truth)
    change = after - before
    lo, hi = interval(change, frames.counts)
    by_group = []
    start = 0
    for count in groups:
        sl = slice(start, start + count)
        if not np.isfinite(change[sl]).any():
            raise ValueError("Each validation manifest needs at least one match")
        by_group.append(dict(
            matches=int(np.isfinite(change[sl]).sum()), change_um=float(np.nanmean(change[sl])),
            tail_before=int((before[sl] > TAIL[target]).sum()), tail_after=int((after[sl] > TAIL[target]).sum()),
        ))
        start += count
    gain = float(np.nanmean(change))
    safe = gain <= -MIN_GAIN[target] and hi < 0 and all(
        r["change_um"] <= 0 and r["tail_after"] <= r["tail_before"] for r in by_group
    )
    return dict(
        before_um=float(np.nanmean(before)), after_um=float(np.nanmean(after)), change_um=gain,
        change_ci95_um=[lo, hi], groups=by_group, eligible=safe,
    )


def export(path: Path, comparison: Path, states: dict[str, dict]) -> None:
    """Reload the inference arrays on CPU before making a checkpoint available."""
    pending = path.with_suffix(".partial")
    torch.save(dict(format=FORMAT, columns=list(FEATURES), comparison_sha256=sha256_file(comparison), **states), pending)
    model = FrameCorrection(pending, comparison)
    for key in TARGETS:
        for name, tensor in getattr(model, key).state_dict().items():
            torch.testing.assert_close(tensor, states[key][name], rtol=0, atol=0)
    pending.rename(path)


def train(args: argparse.Namespace) -> None:
    if min(args.steps, args.batch, args.eval_every) < 1 or not 0 < args.lr < math.inf:
        raise ValueError("Expected positive schedule, batch size and learning rate")
    parts, groups = sources(args.manifests, args.exclude_manifests, args.focus_comparison)
    fit, valid = (load_frames(parts[key]) for key in ("train", "valid"))
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    training, validation = Batch(fit, device), Batch(valid, device)
    model = FrameNet()
    x = fit.x.astype(np.float64)
    model.mu.copy_(torch.from_numpy(x.mean(0)))
    model.sigma.copy_(torch.from_numpy(np.maximum(x.std(0), 0.001)))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * 0.08)
    sequence = torch.randint(
        training.size, (args.steps, args.batch), device=device,
        generator=torch.Generator(device=device).manual_seed(args.seed + 1),
    )
    scales = training.x.new_tensor(SCALES)
    args.output.mkdir(parents=True, exist_ok=False)
    best, states = {}, {}
    with (args.output / "curve.jsonl").open("w", encoding="utf-8") as log:
        for step, index in enumerate(sequence.unbind(0), 1):
            costs = loss(model, training, index, scales)
            optimizer.zero_grad(set_to_none=True)
            costs.sum().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step % args.eval_every and step != args.steps:
                continue
            raw = predict(model.eval(), validation)
            model.train()
            metrics = {}
            for j, key in enumerate(TARGETS):
                result = evaluate(valid, raw, groups, j)
                metrics[key] = result
                if result["eligible"] and (key not in best or result["change_um"] < best[key]["change_um"]):
                    best[key] = dict(step=step, **result)
                    states[key] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(json.dumps(dict(step=step, **metrics), allow_nan=False), file=log, flush=True)
            print(step, *(f"{key}={metrics[key]['change_um']:+.6f}" for key in TARGETS), flush=True)
    checkpoint = None
    if len(states) == len(TARGETS):
        path = args.output / "best.pt"
        export(path, args.focus_comparison, states)
        checkpoint = sha256_file(path)
    else:
        print("Both targets must pass validation to export the joint correction. See curve.jsonl.")
    report = dict(
        comparison_sha256=sha256_file(args.focus_comparison), seed=args.seed, steps=args.steps, lr=args.lr,
        batch=args.batch, eval_every=args.eval_every, train_frames=training.size, valid_frames=validation.size,
        train_rows=len(fit.x), valid_rows=len(valid.x), selected=best, checkpoint_sha256=checkpoint,
        manifests=[sha256_file(path) for path in args.manifests],
        exclusions=[sha256_file(path) for path in args.exclude_manifests],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, nargs="+", required=True)
    p.add_argument("--exclude-manifests", type=Path, nargs="+", default=[])
    p.add_argument("--focus-comparison", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=832193)
    p.add_argument("--lr", type=float, default=0.0014)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())


if __name__ == "__main__":
    main()
