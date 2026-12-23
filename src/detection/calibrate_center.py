"""Fit a lightweight box and ranking correction to a trained HoloD3 Center checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holod3.center_backend import CenterBackend, _BoxRefinement, _peaks, _refinement_features
from src.detection.center_data import SIDE, load_training_frames

SEED = 26122353


def _nearest(labels: np.ndarray, rows: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep reciprocal nearest neighbors inside the specified radius."""
    if not len(labels) or not len(rows):
        return labels[:0], rows[:0]
    distances = np.linalg.norm(labels[:, None, :2] - rows[None, :, :2], axis=2)
    i = np.arange(len(labels))
    j = distances.argmin(axis=1)
    keep = (distances.argmin(axis=0)[j] == i) & (distances[i, j] <= radius)
    return labels[keep], rows[j[keep]]


def _pairs(labels: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep reciprocal nearest centers within five pixels and exclude truncated boxes."""
    labels, boxes = _nearest(labels, rows, 5)
    xy, size = boxes[:, :2], boxes[:, 2:4]
    intact = (xy - size / 2 > 0.5) & (xy + size / 2 < SIDE - 0.5) & (size > 1) & (labels[:, 2:4] > 1)
    keep = intact.all(axis=1)
    return labels[keep], boxes[keep]


@torch.inference_mode()
def _estimate_correction(backend: CenterBackend, frames: list) -> tuple[np.ndarray, int]:
    """Estimate median offsets and size ratios from raw detector peaks on experimental training images."""
    residuals = []
    for start in range(0, len(frames), 4):
        batch = frames[start : start + 4]
        images = np.stack([image for image, _ in batch])
        x = torch.as_tensor(images[:, None], dtype=torch.float32, device=backend.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=backend.bf16):
            output = backend.model(x.contiguous(memory_format=torch.channels_last))
        for (_, target), rows in zip(batch, _peaks(output, 600), strict=True):
            valid = (rows[:, 4] >= 0.30) & (rows[:, 2:4].min(axis=1) > 0.5) & np.isfinite(rows).all(axis=1)
            labels, boxes = _nearest(target, rows[valid], 4)
            keep = labels[:, 2:4].min(axis=1) >= 2
            if keep.any():
                shift = labels[keep, :2] - boxes[keep, :2]
                ratio = labels[keep, 2:4] / boxes[keep, 2:4]
                residuals.append(np.column_stack((shift, ratio)))
    if not residuals:
        raise ValueError("No experimental training particles matched the uncorrected detector peaks.")
    values = np.concatenate(residuals)
    return np.median(values, axis=0), len(values)


def _examples(backend: CenterBackend, groups: list) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build one unmodified view and three lightly perturbed views of each matched box."""
    rng = np.random.default_rng(SEED + 100)
    patches, proposals, targets, simulated = [], [], [], []
    for group, frames in enumerate(groups):
        for image, labels in frames:
            if not len(labels):
                continue
            (rows,) = backend.predict([image], image_size=SIDE, confidence=0.25, max_detections=600)
            truth, raw = _pairs(labels, rows)
            if not len(raw):
                continue
            views = [raw]
            for _ in range(3):
                boxes = raw.copy()
                boxes[:, :2] += rng.normal(0, 0.14, (len(raw), 2)).clip(-0.38, 0.38)
                boxes[:, 2:4] *= np.exp(rng.normal(0, 0.022, (len(raw), 2)).clip(-0.06, 0.06))
                views.append(boxes)
            patches.append(np.stack([_refinement_features(image, b, edge_quality=True) for b in views]))
            proposals.append(np.stack(views))
            targets.append(truth)
            simulated.append(np.full(len(raw), bool(group)))
    mask = np.concatenate(simulated) if simulated else np.empty(0, dtype=bool)
    if not mask.any() or mask.all():
        raise ValueError("Calibration needs matched particles in both experimental and simulated training images.")
    return (
        torch.from_numpy(np.concatenate(patches, axis=1)),
        torch.from_numpy(np.concatenate(proposals, axis=1)),
        torch.from_numpy(np.concatenate(targets)),
        torch.from_numpy(mask),
    )


def _overlaps(boxes: Tensor, truth: Tensor, delta: Tensor) -> Tensor:
    xy = boxes[:, :2] + delta[:, :2]
    size = boxes[:, 2:4] * delta[:, 2:4].exp()
    low = torch.maximum(xy - size / 2, truth[:, :2] - truth[:, 2:] / 2)
    high = torch.minimum(xy + size / 2, truth[:, :2] + truth[:, 2:] / 2)
    overlap = (high - low).clamp_min(0).prod(1)
    return overlap / (size.prod(1) + truth[:, 2:].prod(1) - overlap).clamp_min(0.01)


def _fit_one(features: Tensor, proposals: Tensor, truth: Tensor, simulated: Tensor, seed: int, width: int) -> dict:
    """Fit the five refinement outputs on CPU. Keep the detector frozen."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 200)
    stats = features.flatten(0, 1).double()
    mean = stats.mean(0).float()
    std = stats.std(0, correction=0).float().clamp_min(0.02)
    inputs = ((features - mean) / std).clamp(-5, 5)
    scale = torch.tensor(_BoxRefinement.SCALE)
    limit = torch.tensor(_BoxRefinement.LIMIT)
    synthetic_share = simulated.float().mean()
    weights = torch.where(simulated, 0.5 / synthetic_share, 0.5 / (1 - synthetic_share))
    target = torch.cat((truth[:, :2] - proposals[:, :, :2], (truth[:, 2:] / proposals[:, :, 2:4]).log()), dim=2)
    target = (target / scale).clamp(-12, 12)
    model = nn.Sequential(
        nn.Linear(60, width), nn.ReLU(), nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, 5)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=36, eta_min=0.0002)
    for _ in range(36):
        view = torch.from_numpy(rng.choice(4, size=len(truth), p=[0.5, 1 / 6, 1 / 6, 1 / 6]))
        for i in torch.randperm(len(truth)).split(768):
            v = view[i]
            optimizer.zero_grad(set_to_none=True)
            pred = model(inputs[v, i])
            error = F.smooth_l1_loss(pred[:, :4], target[v, i], reduction="none", beta=0.5)
            # Simulations provide continuous physical centers, even for particles only a few pixels wide.
            location = error.mean(1) + 0.8 * error[:, :2].mean(1) * simulated[i]
            delta = (pred[:, :4] * scale).clamp(-limit, limit)
            iou = _overlaps(proposals[v, i], truth[i], delta)
            quality = ((iou.detach() - 0.475) * 2).clamp(0, 1)
            ranking = F.binary_cross_entropy_with_logits(pred[:, 4], quality, reduction="none")
            loss = ((location + 9 * (1 - iou) + 0.6 * ranking) * weights[i]).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
    return {
        "edge_quality": True,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": [[m.weight.tolist(), m.bias.tolist()] for m in model if isinstance(m, nn.Linear)],
    }


def _fit(features: Tensor, proposals: Tensor, truth: Tensor, simulated: Tensor, *, paired: bool = False) -> dict:
    """Use the same matched patches for both fits so one feature pass suffices at inference."""
    data = features, proposals, truth, simulated
    state = _fit_one(*data, SEED, 96 if paired else 48)
    if paired:
        other = _fit_one(*data, SEED + 1, 96)
        state["second_layers"] = other["layers"]
    _BoxRefinement(state)
    return state


def calibrate(
    weights: Path,
    data: Path,
    synthetic: list[Path],
    run_dir: Path,
    device: str,
    correction: list[float] | None = None,
    estimate_correction: bool = False,
    shifted: bool = False,
    quality_blend: float = 0.55,
    paired_refinement: bool = False,
) -> None:
    if not isinstance(paired_refinement, bool):
        raise ValueError("Use a boolean for paired refinement.")
    if type(quality_blend) not in (float, int) or not 0 <= quality_blend <= 1:
        raise ValueError("The box quality weight must be in [0, 1].")
    if run_dir.exists():
        raise FileExistsError(f"Choose a new run directory. Already exists at {run_dir}")
    backend = CenterBackend(weights, device)
    if backend.refiner is not None or backend.pixel_alignment or backend.refine_after_shift:
        raise ValueError("Use a base Center checkpoint without box refinement, shifting or pixel alignment.")
    if estimate_correction and correction is not None:
        raise ValueError("Specify a correction or estimate it, but not both.")
    if correction is not None:
        offsets = np.asarray(correction, dtype=np.float64)
        if offsets.shape != (4,) or not np.isfinite(offsets).all() or (offsets[2:] <= 0).any():
            raise ValueError("Expected center offsets in pixels and positive width and height ratios.")
        backend.correction = offsets
    frames, digest = load_training_frames(data, synthetic, precise_experimental=estimate_correction)
    groups = [frames[0], frames[2] if synthetic else frames[1]]
    if not all(groups):
        raise ValueError("Provide experimental and simulated training frames for calibration.")
    matches = None
    if estimate_correction:
        # Keep subpixel precision for the median, then fit the local regressor in float32.
        backend.correction, matches = _estimate_correction(backend, groups[0])
        groups[0] = [(im, target.astype(np.float32)) for im, target in groups[0]]
    backend.framewise = True
    backend.refine_after_shift = shifted
    features, boxes, labels, sim = _examples(backend, groups)
    report = {
        "source_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "data_sha256": digest,
        "device": device,
        "bf16": backend.bf16,
        "seed": SEED,
        "frames": [len(g) for g in groups],
        "experimental_matches": int((~sim).sum()),
        "synthetic_matches": int(sim.sum()),
        "correction": backend.correction.tolist(),
        "correction_matches": matches,
        "shifted": shifted,
        "quality_blend": quality_blend,
        "paired_refinement": paired_refinement,
    }
    print(json.dumps(report), flush=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state["box_refinement"] = _fit(features, boxes, labels, sim, paired=paired_refinement)
    state["box_refinement"]["quality_blend"] = quality_blend
    state.setdefault("inference", {})["framewise"] = True
    if shifted:
        state["inference"]["refine_after_shift"] = True
    if correction is not None or estimate_correction:
        state["inference"]["correction"] = backend.correction.tolist()
    run_dir.mkdir(parents=True, exist_ok=False)
    tmp = run_dir / "center.part"
    torch.save(state, tmp)
    report["sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
    (run_dir / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(run_dir / "center.pt")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--paired-refinement",
        action="store_true",
        help="Fit two independent 96 by 48 patch regressors and average their predictions at inference.",
    )
    parser.add_argument(
        "--quality-blend",
        type=float,
        default=0.55,
        help="Maximum box quality weight in [0, 1] when ranking detections above 0.25 confidence.",
    )
    parser.add_argument(
        "--shifted",
        action="store_true",
        help="Combine two predictions one pixel apart, then fit the local correction. Inference runs twice per frame.",
    )
    bias = parser.add_mutually_exclusive_group()
    bias.add_argument(
        "--estimate-correction",
        action="store_true",
        help="Estimate a global offset and size ratios from experimental training labels before fitting local corrections.",
    )
    bias.add_argument(
        "--correction",
        type=float,
        nargs=4,
        metavar=("DX", "DY", "SW", "SH"),
        help="Set a global offset (px) and size ratios before fitting the patch correction.",
    )
    parser.add_argument("--data", type=Path, default=Path("data/downloaded/detector-mixed"))
    parser.add_argument(
        "--synthetic",
        type=Path,
        action="append",
        default=[],
        help="Use additional calibration simulations in place of text-label simulations.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    calibrate(**vars(args))


if __name__ == "__main__":
    main()
