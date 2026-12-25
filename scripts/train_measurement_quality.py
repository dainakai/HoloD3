"""Learn an advisory review score from paired-focus runs with independent labelled acquisitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from holod3.acquisition import AcquisitionConfig
from holod3.artifacts import sha256_file
from src.detection.measurement_quality import (
    COLUMNS, DEPTH, EVENT, FORMAT, TREES, MeasurementQuality, features, load_run, validate_parents,
)
from src.evaluation.evaluate_pipeline import load_truth, match_frame

SETTINGS = dict(
    max_iter=TREES, max_depth=DEPTH, max_leaf_nodes=14, min_samples_leaf=48, learning_rate=0.095,
    l2_regularization=2.0, random_state=2612230617, early_stopping=False,
)


def targets(rows: pd.DataFrame, truth: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Use detector coordinates, and compare only matched rows with their own assigned truth."""
    matched = np.zeros(len(rows), dtype=bool)
    good = matched.copy()
    for frame, indices in rows.groupby("frame", sort=False).indices.items():
        t = truth[truth["frame"] == frame]
        pairs = match_frame(t, rows.iloc[indices], EVENT["center_gate_px"])
        if not pairs:
            continue
        ti, pi, _ = map(np.asarray, zip(*pairs, strict=True))
        selected = indices[pi]
        dz = rows["rim_z_um"].to_numpy()[selected] - t["z_um"].to_numpy()[ti]
        dd = rows["rim_diameter_um"].to_numpy()[selected] - t["diameter_um"].to_numpy()[ti]
        matched[selected] = True
        good[selected] = (abs(dz) <= EVENT["max_z_error_um"]) & (abs(dd) <= EVENT["max_diameter_error_um"])
    return good, matched


def export(model: HistGradientBoostingClassifier, parents: dict[str, str], cutoff: float) -> dict:
    """Expand short branches to a fixed depth. Store only the values needed for CPU inference."""
    width = 2**DEPTH
    feature = np.zeros((TREES, width - 1), dtype=np.int64)
    threshold = np.zeros((TREES, width - 1))
    leaves = np.zeros((TREES, width))
    for i, (tree,) in enumerate(model._predictors):
        active = [0]
        for level in range(DEPTH):
            children = []
            for pos, node in enumerate(active, start=2**level - 1):
                entry = tree.nodes[node]
                if entry["is_leaf"]:
                    children.extend((node, node))
                else:
                    feature[i, pos] = entry["feature_idx"]
                    threshold[i, pos] = entry["num_threshold"]
                    children.extend((entry["left"], entry["right"]))
            active = children
        if not tree.nodes["is_leaf"][active].all():
            raise ValueError("Tree exceeds the supported depth")
        leaves[i] = tree.nodes["value"][active]
    return dict(
        format=FORMAT, columns=list(COLUMNS), event=EVENT, parents=parents, cutoff=cutoff,
        bias=model._baseline_prediction.item(), feature=feature.tolist(),
        threshold=threshold.tolist(), leaves=leaves.tolist(),
    )


def fit(training: list[tuple], calibration: list[tuple], parents: dict[str, str]) -> dict:
    validate_parents(parents)
    if not training or not calibration:
        raise ValueError("Provide separate training and calibration acquisitions")
    x = np.concatenate([v[0] for v in training])
    y = np.concatenate([v[1] for v in training])
    if len(np.unique(y)) != 2:
        raise ValueError("Expected both successful and unsuccessful measurements")
    model = HistGradientBoostingClassifier(**SETTINGS).fit(x, y)
    cuts = []
    for values, _, matched in calibration:
        if not matched.any():
            raise ValueError("Each calibration acquisition needs matched detections")
        logits = model.decision_function(values[matched])
        scores = 1 / (1 + np.exp(-logits.clip(-700, 700)))
        cuts.append(float(np.quantile(scores, 0.01, method="lower")))
    return export(model, parents, min(cuts))


def load_samples(pairs: list[tuple[Path, Path]]) -> tuple[list[tuple], dict]:
    seen = set()
    samples = []
    parents = None
    for run, dataset in pairs:
        rows, model_digests = load_run(run)
        if parents is not None and parents != model_digests:
            raise ValueError("All acquisitions must use the same models")
        parents = model_digests
        config = dataset / "acquisition.yaml"
        summary = json.loads((run / "pipeline_summary.json").read_text(encoding="utf-8"))
        if sha256_file(config) != summary["acquisition_config_sha256"]:
            raise ValueError("Labelled acquisition does not match the run")
        frames = AcquisitionConfig.load(config).frame_records()
        stats = pd.read_csv(run / "frame_stats.csv").sort_values("frame")
        if stats["frame"].tolist() != list(range(len(frames))):
            raise ValueError("Training needs complete frame sequences")
        if [Path(f).stem for f in stats["file"]] != [record.stem for record in frames]:
            raise ValueError("Training frame names disagree with the acquisition")
        for record in frames:
            for path in (record.primary, record.secondary, record.minip):
                if path is None:
                    continue
                digest = sha256_file(path)
                if digest in seen:
                    raise ValueError("Repeated camera image in training or calibration")
                seen.add(digest)
        if not len(rows):
            raise ValueError("Training requires detections")
        truth = load_truth(dataset)
        if not len(truth) or not np.isfinite(truth[["x_px", "y_px", "z_um", "diameter_um"]]).all(axis=None):
            raise ValueError("Expected finite particle labels")
        if not truth["frame"].isin(stats["frame"]).all() or (truth["diameter_um"] <= 0).any():
            raise ValueError("Invalid particle frames or diameters")
        samples.append((features(rows), *targets(rows, truth)))
    return samples, parents


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--train", "--calibrate"):
        parser.add_argument(flag, type=Path, nargs=2, action="append", metavar=("RUN", "DATASET"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    samples, parents = load_samples(args.train + args.calibrate)
    result = fit(samples[:len(args.train)], samples[len(args.train):], parents)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, separators=(",", ":"))
    model = MeasurementQuality(args.out, parents)
    print(f"Review threshold {model.cutoff:.8g}")


if __name__ == "__main__":
    main()
