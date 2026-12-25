"""Train bounded optical residuals from frozen axial crops and their original detections."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from holod3.artifacts import sha256_file
from scripts.prepare_frame_correction import parents
from scripts.train_frame_correction import TAIL, TARGETS, interval
from scripts.train_phase_diameter import decode, load_examples, read_phase_sources
from src.diam.model import PhaseAreaDiameterNet, load_model
from src.diam.rim import (
    DCT_FORMAT,
    ENSEMBLE_FORMAT,
    FEATURES,
    FORMAT,
    OFFSETS,
    RIM_START,
    SHAPE_FEATURES,
    SHAPE_FORMAT,
    RimCorrection,
    RimCosineEnsemble,
    RimEnsemble,
    RimNet,
    RimSampler,
    RimShapeEnsemble,
    cosine_basis,
)

MIN_GAIN = (0.5, 0.01)


@dataclass
class Samples:
    x: np.ndarray
    error: np.ndarray
    eligible: np.ndarray
    small: np.ndarray
    counts: np.ndarray


def sources(manifests: list[Path], rois: list[Path], exclude: list[Path], comparison: Path, diameter: Path):
    """Check both camera identities, source hashes, parent models and detector rows first."""
    if len(manifests) != len(rois):
        raise ValueError("Supply one ROI table per phase manifest, in the same order")
    _, source = read_phase_sources(manifests, exclude)
    depth, axial, area = parents(comparison)
    if (
        (depth, axial, area) != (source.depth_sha256, source.axial_sha256, sha256_file(diameter))
        or (source.slice_step, source.max_candidates) != (16, 13)
    ):
        raise ValueError("Expected axial crops and phase weights from the same focus comparison pipeline")
    parts = {"train": [], "valid": []}
    for path, csv_path in zip(manifests, rois, strict=True):
        table = pd.read_csv(path)
        if table.empty or not table.frame.is_unique or not table.roi_sha256.eq(sha256_file(csv_path)).all():
            raise ValueError(f"Invalid frames or ROI hash in {path}")
        for split, rows in table.groupby("split", sort=False):
            parts[split].append((path.parent, csv_path, rows))
    return parts


def matched_rows(folder: Path, roi: Path, table: pd.DataFrame) -> pd.DataFrame:
    detections = pd.read_csv(roi, usecols=["frame", "w", "h", "diameter_um", "diameter_px"])
    values = detections[["w", "h", "diameter_um", "diameter_px"]].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid ROI dimensions")
    groups = detections.groupby("frame", sort=False).indices
    matched = []
    for row in table.itertuples():
        indices = groups.get(row.frame)
        with np.load(folder / row.profile, allow_pickle=False) as a:
            ids = a["detection_index"]
        if (
            indices is None or len(indices) != row.detections or ids.dtype.kind not in "iu"
            or ids.shape != (row.rows,) or (ids < 0).any() or (ids >= len(indices)).any() or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Invalid detection indices or incomplete ROI frame")
        matched.append(detections.iloc[indices[ids]])
    return pd.concat(matched, ignore_index=True)


@torch.inference_mode()
def measure(
    model: PhaseAreaDiameterNet, scale: float, sampler: RimSampler, device: torch.device,
    folder: Path, roi: Path, table: pd.DataFrame,
) -> Samples:
    """Only pass image channels and the model's own measurements to the sampler."""
    rows = matched_rows(folder, roi, table)
    images, target = load_examples([(folder / r.profile, r.rows) for r in table.itertuples()])
    blocks = []
    for raw in images.split(256):
        pixels = decode(raw.to(device))
        d, sigma, mask = model.measurement(pixels)
        x, eligible = sampler(pixels, d, sigma * scale, mask)
        blocks.append((x.cpu(), d.cpu(), eligible.cpu()))
    features, diameter, use = [torch.cat(t).numpy() for t in zip(*blocks, strict=True)]
    if not np.isfinite(features).all() or not np.isfinite(diameter).all() or (diameter <= 0).any():
        raise ValueError("Invalid frozen phase model measurements")
    pitch = rows.diameter_um / rows.diameter_px
    box = (rows.w + rows.h).to_numpy() * 0.5 * pitch.to_numpy()
    fallback = (box >= 250.0) & (diameter < 0.35 * box)
    base = np.where(fallback, rows.diameter_um, diameter)
    error = np.column_stack((target[:, 3].numpy(), base - target[:, 0].numpy()))
    return Samples(features, error, use & ~fallback, target[:, 0].numpy() < 75, table.rows.to_numpy(int))


def combine(parts: list[Samples]) -> Samples:
    return Samples(*(np.concatenate([getattr(p, name) for p in parts]) for name in Samples.__annotations__))


@torch.inference_mode()
def predict(
    model: RimNet | RimEnsemble | RimCosineEnsemble | RimShapeEnsemble, data: Samples, device: torch.device,
) -> np.ndarray:
    x = torch.from_numpy(data.x)
    delta = torch.cat([model(v.to(device)).cpu() for v in x.split(1024)]).numpy()
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite rim correction")
    delta[~data.eligible] = 0
    return delta


def evaluate(data: Samples, delta: np.ndarray, groups: list[int], target: int) -> dict:
    """Check tails and small particles in each validation acquisition without changing any matches."""
    residual = data.error[:, target]
    before, after = abs(residual), abs(residual + delta[:, target])
    change = after - before
    lo, hi = interval(change, data.counts)
    reports = []
    start = 0
    for n in groups:
        sl = slice(start, start + n)
        small = data.small[sl]
        reports.append(dict(
            matches=n, change_um=float(change[sl].mean()), small=int(small.sum()),
            small_change_um=float(change[sl][small].mean()) if small.any() else None,
            tail_before=int((before[sl] > TAIL[target]).sum()), tail_after=int((after[sl] > TAIL[target]).sum()),
        ))
        start += n
    if start != len(change) or not reports:
        raise ValueError("Invalid validation groups")
    eligible = float(change.mean()) <= -MIN_GAIN[target] and hi < 0 and all(
        r["change_um"] < 0 and r["tail_after"] <= r["tail_before"]
        and (r["small_change_um"] is None or r["small_change_um"] <= 0) for r in reports
    )
    return dict(
        before_um=float(before.mean()), after_um=float(after.mean()), change_um=float(change.mean()),
        change_ci95_um=[lo, hi], groups=reports, eligible=eligible,
    )


def export(path: Path, comparison: Path, states: dict) -> None:
    pending = path.with_suffix(".partial")
    kind = ENSEMBLE_FORMAT if "members" in states else FORMAT
    if "cosine_members" in states:
        kind = DCT_FORMAT
    if "shape_members" in states:
        kind = SHAPE_FORMAT
    columns = SHAPE_FEATURES if kind == SHAPE_FORMAT else FEATURES
    torch.save(dict(format=kind, columns=list(columns), comparison_sha256=sha256_file(comparison), **states), pending)
    check = RimCorrection(pending, comparison, torch.device("cpu"))
    if kind in (DCT_FORMAT, ENSEMBLE_FORMAT, SHAPE_FORMAT):
        pairs = {"members": check.depth}
        if kind == DCT_FORMAT:
            pairs = {"members": check.depth.radial, "cosine_members": check.depth.cosine}
        elif kind == SHAPE_FORMAT:
            pairs = {"members": check.depth.radial, "shape_members": check.depth.shape}
        for key, pair in pairs.items():
            for member, state in zip(pair.members, states[key], strict=True):
                torch.testing.assert_close(member.state_dict(), state, rtol=0, atol=0)
    else:
        for key in TARGETS:
            torch.testing.assert_close(getattr(check, key).state_dict(), states[key], rtol=0, atol=0)
    pending.rename(path)


def updates(args: argparse.Namespace, training: Samples, seed: int, every: int) -> Iterator[tuple[int, RimNet]]:
    """Yield the current model for validation. Callers retaining a checkpoint must copy its tensors."""
    device = torch.device(args.device)
    torch.manual_seed(seed)
    x = torch.from_numpy(training.x[training.eligible].copy())
    error = torch.from_numpy(training.error[training.eligible].astype(np.float32)).to(device)
    if x.ndim != 2 or x.shape[1] not in (len(FEATURES), len(SHAPE_FEATURES)):
        raise ValueError("Unexpected number of rim training features")
    model = RimNet(shape=x.shape[1] == len(SHAPE_FEATURES))
    model.mu.copy_(x.mean(0))
    model.sd.copy_(x.std(0).clamp_min(1e-5))
    model.to(device)
    x = x.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * 0.015)
    rng = torch.Generator().manual_seed(seed + 1)
    scales = error.new_tensor([35., 1.1])
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(x), (args.batch,), generator=rng).to(device)
        optimizer.zero_grad(set_to_none=True)
        residual = (model(x[ids]) + error[ids]) / scales
        loss = (residual.square() + 0.001).sqrt().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % every == 0 or step == args.steps:
            yield step, model.eval()
            model.train()


def snapshot(model: RimNet) -> dict[str, torch.Tensor]:
    return {name: v.detach().cpu().clone() for name, v in model.state_dict().items()}


def cosine_samples(data: Samples) -> Samples:
    """Transform the six or fifteen radial curves and leave the measured mask fields intact."""
    if data.x.ndim != 2 or data.x.shape[1] not in (len(FEATURES), len(SHAPE_FEATURES)):
        raise ValueError("Unexpected number of measured rim features")
    # Match the original six-curve fit and the three groups of three angular
    # curves. Flattening all 15 together can change the matrix multiply's rounding.
    widths = (6, 3, 3, 3) if data.x.shape[1] == len(SHAPE_FEATURES) else (6,)
    blocks = [data.x[:, :RIM_START]]
    start = RIM_START
    basis = cosine_basis()
    for count in widths:
        width = count * len(OFFSETS)
        curves = data.x[:, start:start + width].reshape(len(data.x), count, len(OFFSETS))
        blocks.append((curves @ basis).reshape(len(data.x), width))
        start += width
    return replace(data, x=np.concatenate(blocks, axis=1))


def fit_members(args: argparse.Namespace, training: Samples) -> list[dict]:
    members = []
    for seed in (args.seed, args.ensemble_seed):
        for _, model in updates(args, training, seed, args.steps):
            members.append(snapshot(model))
    return members


def fit(args: argparse.Namespace, training: Samples, valid: Samples, groups: list[int]) -> tuple[dict, dict]:
    if training.eligible.sum() < 2 or not valid.eligible.any():
        raise ValueError("Insufficient eligible training or validation particles")
    device = torch.device(args.device)
    best, states = {}, {}
    with (args.output / "curve.jsonl").open("x", encoding="utf-8") as log:
        if args.ensemble_seed is not None:
            # Validate the bounded mean only after all members have completed their schedules.
            shape = getattr(args, "shape_ensemble", False)
            original = replace(training, x=training.x[:, :len(FEATURES)]) if shape else training
            candidate = {"members": fit_members(args, original)}
            if shape:
                candidate["shape_members"] = fit_members(args, cosine_samples(training))
                ensemble = RimShapeEnsemble(**candidate)
            elif getattr(args, "cosine_ensemble", False):
                candidate["cosine_members"] = fit_members(args, cosine_samples(training))
                ensemble = RimCosineEnsemble(**candidate)
            else:
                ensemble = RimEnsemble(candidate["members"])
            delta = predict(ensemble.eval().to(device), valid, device)
            metrics = {key: evaluate(valid, delta, groups, j) for j, key in enumerate(TARGETS)}
            print(json.dumps(dict(step=args.steps, **metrics), allow_nan=False), file=log)
            if all(v["eligible"] for v in metrics.values()):
                best = {key: dict(step=args.steps, **result) for key, result in metrics.items()}
                states = candidate
            return best, states
        for step, model in updates(args, training, args.seed, args.eval_every):
            delta = predict(model, valid, device)
            metrics = {}
            for j, key in enumerate(TARGETS):
                result = evaluate(valid, delta, groups, j)
                metrics[key] = result
                if result["eligible"] and (key not in best or result["change_um"] < best[key]["change_um"]):
                    best[key] = dict(step=step, **result)
                    states[key] = snapshot(model)
            print(json.dumps(dict(step=step, **metrics), allow_nan=False), file=log, flush=True)
            print(step, *(f"{key}={metrics[key]['change_um']:+.6f}" for key in TARGETS), flush=True)
    return best, states


def train(args: argparse.Namespace) -> None:
    if min(args.steps, args.batch, args.eval_every) < 1 or not 0 < args.lr < math.inf:
        raise ValueError("Expected positive training schedule and learning rate")
    cosine, shape = getattr(args, "cosine_ensemble", False), getattr(args, "shape_ensemble", False)
    if shape and cosine:
        raise ValueError("Choose either --cosine-ensemble or --shape-ensemble")
    if (shape or cosine) and args.ensemble_seed is None:
        option = "--shape-ensemble" if shape else "--cosine-ensemble"
        raise ValueError(f"{option} requires --ensemble-seed")
    if args.ensemble_seed is not None and (
        args.seed == args.ensemble_seed or not all(0 <= value < 2**32 for value in (args.seed, args.ensemble_seed))
    ):
        raise ValueError("Use distinct 32-bit seeds for the two rim networks")
    if args.fit_threads is not None and args.fit_threads <= 0:
        raise ValueError("Expected a positive fit thread count")
    parts = sources(args.manifests, args.rois, args.exclude_manifests, args.focus_comparison, args.diameter)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model, _, scale, _ = load_model(args.diameter.resolve(), device)
    if not isinstance(model, PhaseAreaDiameterNet) or not 0 < scale < math.inf:
        raise ValueError("Expected a calibrated phase area model")
    model.to(memory_format=torch.channels_last)
    sampler = RimSampler(device, shape=shape)
    args.output.mkdir(parents=True, exist_ok=False)
    datasets = {}
    for split, sources_by_file in parts.items():
        blocks = [measure(model, scale, sampler, device, *item) for item in sources_by_file]
        datasets[split] = combine(blocks)
        if split == "valid":
            groups = [len(b.x) for b in blocks]
    threads = torch.get_num_threads()
    try:
        if args.fit_threads is not None:
            torch.set_num_threads(args.fit_threads)
        best, states = fit(args, datasets["train"], datasets["valid"], groups)
    finally:
        if args.fit_threads is not None:
            torch.set_num_threads(threads)
    checkpoint = None
    if set(best) == set(TARGETS):
        path = args.output / "best.pt"
        export(path, args.focus_comparison, states)
        checkpoint = sha256_file(path)
    else:
        print("No checkpoint written. Both targets must pass validation.")
    report = dict(
        seed=args.seed, steps=args.steps, batch=args.batch, lr=args.lr, eval_every=args.eval_every,
        device=str(device), threads=threads, fit_threads=args.fit_threads or threads, ensemble_seed=args.ensemble_seed,
        cosine_ensemble=cosine, shape_ensemble=shape,
        comparison_sha256=sha256_file(args.focus_comparison),
        diameter_sha256=sha256_file(args.diameter), manifests=[sha256_file(p) for p in args.manifests],
        rois=[sha256_file(p) for p in args.rois], exclusions=[sha256_file(p) for p in args.exclude_manifests],
        selected=best, checkpoint_sha256=checkpoint,
        splits={k: dict(rows=len(v.x), eligible=int(v.eligible.sum()), frames=len(v.counts)) for k, v in datasets.items()},
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, nargs="+", required=True, help="Phase profiles prepared with axial correction")
    p.add_argument("--rois", type=Path, nargs="+", required=True, help="Matching detector tables in manifest order")
    p.add_argument("--exclude-manifests", type=Path, nargs="*", default=[])
    p.add_argument("--focus-comparison", type=Path, required=True)
    p.add_argument("--diameter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--seed", type=int, default=164320)
    p.add_argument("--ensemble-seed", type=int, help="Train a second network and validate only the final mean")
    views = p.add_mutually_exclusive_group()
    views.add_argument(
        "--cosine-ensemble", action="store_true",
        help="Use both seeds on the radial curves and their full DCT-II, then validate the mean of four corrections",
    )
    views.add_argument(
        "--shape-ensemble", action="store_true",
        help="Average two original networks with two trained on radial and angular features",
    )
    p.add_argument("--fit-threads", type=int, help="Override CPU threads for optimization and validation after measurement")
    p.add_argument("--lr", type=float, default=0.002)
    train(p.parse_args())


if __name__ == "__main__":
    main()
