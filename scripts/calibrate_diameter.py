"""Fit the rotation-averaged diameter correction on training rows or audit a frozen table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from holod3.artifacts import sha256_file
from src.diam.calibration import METHOD, DiameterCalibration, predict_views
from src.diam.model import load_model
from src.diam.train_slice_diammodel import DEFAULT_DATA_ROOT, audit_frame_splits, load_rows, read_gray


def fit_calibration(pred: np.ndarray, truth: np.ndarray) -> DiameterCalibration:
    """Estimate the median residual in 25 um prediction bins, including tails in the end bins."""
    groups = np.digitize(pred, np.arange(50, 500, 25))
    bins = [groups == k for k in np.unique(groups)]
    centers = np.array([np.median(pred[mask]) for mask in bins])
    bias = np.array([np.median((pred - truth)[mask]) for mask in bins])
    return DiameterCalibration(centers.round(4), bias.round(4))


def metrics(pred: np.ndarray, truth: np.ndarray, sigma_log: np.ndarray) -> dict[str, float]:
    error = np.abs(pred - truth)
    return {
        "mae_um": float(error.mean()),
        "median_ae_um": float(np.median(error)),
        "p95_ae_um": float(np.percentile(error, 95)),
        "bias_um": float(np.mean(pred - truth)),
        "within_one_log_sigma": float(np.mean(np.abs(np.log(pred / truth)) <= sigma_log)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights", type=Path, default=Path("models/production/diameter.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=384)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", type=Path, help="Create a new JSON calibration using only train rows.")
    mode.add_argument("--evaluate", type=Path, help="Read a frozen calibration and evaluate valid or test rows.")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    manifest = args.data_root / "crops.csv"
    rows = load_rows(manifest, data_root=args.data_root)
    audit_frame_splits(rows)
    split = "train" if args.fit else args.split
    rows = [r for r in rows if r.split == split]
    if not rows:
        raise ValueError(f"No {split} rows")
    if args.evaluate:
        calibration = DiameterCalibration.load(args.evaluate, args.weights)
    device = torch.device(args.device)
    model, norm, scale, _ = load_model(args.weights, device)
    batches = []
    for start in range(0, len(rows), args.batch_size):
        images = np.stack([read_gray(r.resolved_image_path) for r in rows[start : start + args.batch_size]])
        inputs = torch.from_numpy(images).to(device, torch.float32)[:, None] / 255
        batches.append(predict_views(model, inputs, norm, scale))
    views, spread, single_sigma = (np.concatenate(arrays, axis=-1) for arrays in zip(*batches, strict=True))
    pred = views.mean(0)
    truth = np.array([r.diameter_um for r in rows])
    if args.fit:
        calibration = fit_calibration(pred, truth)
        payload = {
            "method": METHOD,
            "weights_sha256": sha256_file(args.weights),
            "manifest_sha256": sha256_file(manifest),
            "train_rows": len(rows),
            "centers_um": calibration.centers_um.astype(float).round(4).tolist(),
            "bias_um": calibration.bias_um.tolist(),
        }
        args.fit.parent.mkdir(exist_ok=True, parents=True)
        with args.fit.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(
        json.dumps(
            {
                "split": split,
                "count": len(rows),
                "single": metrics(views[0], truth, single_sigma),
                "rot4": metrics(pred, truth, spread),
                "corrected": metrics(calibration.correct(pred), truth, spread),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
