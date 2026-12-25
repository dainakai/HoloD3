"""Collect three refocused candidates per eligible detection using the frozen first comparison."""

from __future__ import annotations

import argparse
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from holod3.artifacts import sha256_file
from scripts.prepare_phase_diameter import capture_with_features, prepare
from src.depth.pair_geometry import COLUMNS, OVERLAP_COLUMNS, GeometryInputs
from src.depth.pairwise import PairRanker
from src.detection.pair_focus import PairFocus
from src.diam.model import PhaseAreaDiameterNet, load_model
from src.evaluation.evaluate_pipeline import load_truth, match_frame


def replay_centres(
    rows: pd.DataFrame, indices: np.ndarray, data: GeometryInputs,
) -> tuple[pd.DataFrame, GeometryInputs]:
    """Recover the detector centres used by experiments that reread the first-pass particle CSV."""
    # One CSV round trip can change a coordinate by an ulp. Near zero the difference
    # between the box and mask centres is still sensitive to this after a float32 cast.
    centres = pd.read_csv(StringIO(rows[["xc", "yc"]].to_csv(index=False))).to_numpy(np.float64)
    return rows.assign(xc=centres[:, 0], yc=centres[:, 1]), replace(data, centre=centres[indices])


def labelled(
    rows: pd.DataFrame, truth: pd.DataFrame, indices: np.ndarray, data: GeometryInputs, depth_um: np.ndarray,
    *, overlap: bool = False,
) -> dict[str, np.ndarray] | None:
    """Match the complete frame in XY before selecting measured rows. Labels never enter the model inputs."""
    if (
        indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices >= len(rows))
        or np.any(indices < 0) or np.any(indices[1:] <= indices[:-1])
        or depth_um.shape != (len(indices), 3) or len(data.winner) != len(indices)
    ):
        raise ValueError("Invalid focus geometry detection indices or depth table")
    target = np.full(len(rows), np.nan)
    for t, i, _ in match_frame(truth, rows, 8.0):
        target[i] = truth.z_um.iloc[t]
    z = target[indices]
    matched = np.isfinite(z)
    if not matched.any():
        return None
    width = len(OVERLAP_COLUMNS if overlap else COLUMNS)
    directions = np.stack(
        [data.matrix(reverse, overlap=overlap).reshape(-1, 2, width) for reverse in (False, True)], axis=1,
    )
    if not np.isfinite(depth_um).all() or not np.isfinite(directions).all():
        raise ValueError("Non-finite measurements in the focus geometry training data")
    return {
        "features": directions[matched],
        "winner": data.winner[matched],
        "depth_um": depth_um[matched],
        "truth_um": z[matched],
        "detection_index": indices[matched],
    }


@torch.inference_mode()
def extract(args: argparse.Namespace) -> None:
    if torch.device(args.device).type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
    engine = prepare(args)
    if (args.slice_step, args.max_candidates, engine.setup.slice_count) != (16, 13, 1024) or engine.axial is None:
        raise ValueError("Expected the full 1024-plane search with 16-slice spacing, 13 peaks and axial correction")
    device = engine.setup.initial_transfer.device
    ranker = PairRanker(
        args.focus_comparison, device, depth=args.depth_checkpoint, axial=args.axial_correction,
        diameter=args.diameter_checkpoint,
    )
    if ranker.geometry is not None:
        raise ValueError("Use the standalone first comparison as the parent for geometry training")
    model, _, scale, _ = load_model(args.diameter_checkpoint.resolve(), device)
    if not isinstance(model, PhaseAreaDiameterNet):
        raise ValueError("Expected a phase area diameter checkpoint")
    model.eval().to(memory_format=torch.channels_last)
    captured = []

    def observe(indices, data, depth):
        captured.append((indices, data, depth))

    engine.focus.pair = PairFocus(ranker, engine.axial, model, scale, observe=observe)
    truth = load_truth(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    comparison_sha = sha256_file(args.focus_comparison)
    diameter_sha = sha256_file(args.diameter_checkpoint)
    for frame, role, record, rows, frequency in engine.frames(args.rois):
        captured.clear()
        capture_with_features(rows, engine.focus, frequency, engine.gaps, engine.transfers)
        if not captured:
            continue
        if len(captured) != 1:
            raise RuntimeError("Expected a single set of comparisons per measured frame")
        indices, data, depth = captured[0]
        if args.replay_csv_centres:
            rows, data = replay_centres(rows, indices, data)
        sample = labelled(rows, truth[truth.frame == frame], indices, data, depth, overlap=args.mask_overlap)
        if sample is None:
            continue
        path = args.output / f"{frame:06d}.npz"
        np.savez(path, columns=np.asarray(OVERLAP_COLUMNS if args.mask_overlap else COLUMNS), **sample)
        manifest.append(dict(
            **engine.source, comparison_sha256=comparison_sha, diameter_sha256=diameter_sha,
            centre_mode="particle_csv" if args.replay_csv_centres else "direct",
            frame=frame, split=role, profile=path.name, profile_sha256=sha256_file(path),
            rows=len(sample["winner"]), detections=len(rows), eligible=len(captured[0][0]),
            primary_sha256=sha256_file(record.primary), secondary_sha256=sha256_file(record.secondary),
        ))
    if not manifest:
        raise ValueError("No matched detections with three measured foci")
    pd.DataFrame(manifest).to_csv(args.output / "manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rois", type=Path, required=True, help="Measured ROI CSV in original detector order.")
    parser.add_argument("--splits", type=Path, required=True, help="CSV with frame and split (train or valid).")
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--axial-correction", type=Path, required=True)
    parser.add_argument("--diameter-checkpoint", type=Path, required=True)
    parser.add_argument("--focus-comparison", type=Path, required=True)
    parser.add_argument(
        "--replay-csv-centres", action="store_true",
        help="Reproduce detector centres from the original training run that reread the first-pass particle CSV.",
    )
    parser.add_argument("--cache-mib", type=int, default=1024)
    parser.add_argument("--fused-radial-reductions", action="store_true")
    parser.add_argument(
        "--mask-overlap", action="store_true",
        help="Use the 204-feature comparison with overlap of the three measured phase masks.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(slice_step=16, max_candidates=13)
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
