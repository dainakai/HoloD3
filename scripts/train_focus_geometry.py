"""Learn a relative mask comparison on simulated training frames and export a two-stage JSON model."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from holod3.artifacts import sha256_file
from scripts.train_focus_pairs import verify_sources
from src.depth.pair_geometry import COLUMNS, DEPTH, OVERLAP_COLUMNS, OVERLAP_POLICY, POLICY, TREES, GeometryRanker
from src.depth.pairwise import GEOMETRY_FORMAT, OVERLAP_FORMAT, PairRanker

SEED = 230953
TOLERANCE_UM = 800.0


@dataclass(frozen=True)
class Comparisons:
    forward: np.ndarray
    reverse: np.ndarray
    challenger_wins: np.ndarray
    matched: int


def sources(
    paths: list[Path], exclude: list[Path], parents: tuple[Path, Path, Path], comparison: Path,
) -> dict[str, list[tuple[Path, int]]]:
    """Verify camera disjointness and all four checkpoint identities before opening profiles."""
    depth, axial, diameter = parents
    base = PairRanker(comparison, torch.device("cpu"), depth=depth, axial=axial, diameter=diameter)
    if base.geometry is not None:
        raise ValueError("Use the standalone first comparison as the parent for geometry training")
    parts = verify_sources(paths, exclude, parents)
    expected = sha256_file(comparison)
    modes = set()
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                modes.add(row.get("centre_mode"))
                if (
                    row.get("comparison_sha256") != expected
                    or not 0 < int(row["rows"]) <= int(row["eligible"]) <= int(row["detections"])
                ):
                    raise ValueError("Invalid geometry profile counts or first comparison checkpoint")
    if len(modes) != 1 or not modes <= {"direct", "particle_csv"}:
        raise ValueError("Use a single detector centre mode for all geometry profiles")
    return parts


def load_examples(files: list[tuple[Path, int]], *, overlap: bool = False) -> Comparisons:
    """Retain pairs in which exactly one measured candidate lies within 800 µm of the matched particle."""
    columns = OVERLAP_COLUMNS if overlap else COLUMNS
    left, right, labels = [], [], []
    matched = 0
    for path, n in files:
        with np.load(path, allow_pickle=False) as data:
            x, prior = data["features"], data["winner"]
            z, truth, ix = data["depth_um"], data["truth_um"], data["detection_index"]
            if (
                n < 1 or data["columns"].tolist() != list(columns) or x.shape != (n, 2, 2, len(columns))
                or x.dtype != np.float32 or prior.shape != (n,) or prior.dtype.kind not in "iu"
                or not np.isin(prior, [0, 1, 2]).all() or z.shape != (n, 3) or truth.shape != (n,)
                or ix.shape != (n,) or ix.dtype.kind not in "iu" or np.any(ix < 0) or np.any(ix[1:] <= ix[:-1])
                or any(not np.isfinite(a).all() for a in (x, z, truth))
            ):
                raise ValueError(f"Invalid geometry profile or feature order in {path}")
            row = np.arange(n)[:, None]
            rivals = (prior.astype(np.int64)[:, None] + np.array([1, 2])) % 3
            correct = np.abs(z - truth[:, None]) <= TOLERANCE_UM
            win = correct[row, rivals]
            keep = win != correct[row, prior[:, None]]
            left.append(x[:, 0][keep])
            right.append(x[:, 1][keep])
            labels.append(win[keep])
            matched += n
    if not matched or not any(len(y) for y in labels):
        raise ValueError("Expected at least one informative focus comparison")
    return Comparisons(np.concatenate(left), np.concatenate(right), np.concatenate(labels), matched)


def fit(batch: Comparisons) -> HistGradientBoostingClassifier:
    y = batch.challenger_wins
    if len(y) < 50 or not y.any() or y.all():
        raise ValueError("Need at least 50 informative pairs including wins and losses by the first comparison")
    estimator = HistGradientBoostingClassifier(
        max_iter=TREES, max_leaf_nodes=14, max_depth=DEPTH, learning_rate=0.09, min_samples_leaf=48,
        l2_regularization=2.0, random_state=SEED, early_stopping=False,
    )
    x = np.concatenate((batch.forward, batch.reverse))
    estimator.fit(x, np.concatenate((y, ~y)), sample_weight=np.ones(len(x)))
    return estimator


def export(estimator: HistGradientBoostingClassifier, comparison: Path, *, overlap: bool = False) -> dict:
    """Keep only numeric tree data. The original comparison retains its three parent digests."""
    columns = OVERLAP_COLUMNS if overlap else COLUMNS
    if estimator.n_features_in_ != len(columns):
        raise ValueError("Geometry training columns disagree with the requested checkpoint format")
    trees = []
    for stage in estimator._predictors:
        predictor, = stage
        tree = []
        for i, node in enumerate(predictor.nodes):
            if node["is_leaf"]:
                tree.append([-1, 0.0, i, i, float(node["value"])])
            else:
                tree.append([int(node["feature_idx"]), float(node["num_threshold"]),
                             int(node["left"]), int(node["right"]), 0.0])
        trees.append(tree)
    geometry = dict(
        kind="classifier", columns=list(columns), trees=trees,
        bias=float(estimator._baseline_prediction.item()), depth=estimator.max_depth,
    )
    GeometryRanker(geometry, overlap=overlap)
    return dict(
        format=OVERLAP_FORMAT if overlap else GEOMETRY_FORMAT,
        policy=dict(OVERLAP_POLICY if overlap else POLICY), geometry=geometry,
        comparison=json.loads(comparison.read_text(encoding="utf-8")),
    )


def validate(batch: Comparisons, estimator: HistGradientBoostingClassifier, ranker: GeometryRanker) -> dict:
    """Check the portable scores in both directions before publishing the local checkpoint."""
    scores = []
    for x in (batch.forward, batch.reverse):
        actual = np.concatenate([ranker.scores(x[i : i + 4096]) for i in range(0, len(x), 4096)])
        expected = estimator.decision_function(x)
        if not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=1e-11, rtol=0):
            raise ValueError("Exported geometry ensemble disagrees with fitted classifier")
        scores.append(actual)
    win = batch.challenger_wins
    margin = (scores[0] - scores[1]) * 0.5
    return dict(
        matched=batch.matched, pairs=len(win), challenger_wins=int(win.sum()),
        correct_sign=int(((margin > 0) == win).sum()),
    )


def train(args: argparse.Namespace) -> None:
    parents = (args.depth_checkpoint, args.axial_correction, args.diameter_checkpoint)
    parts = sources(args.manifests, args.exclude_manifests, parents, args.focus_comparison)
    training = load_examples(parts["train"], overlap=args.mask_overlap)
    estimator = fit(training)
    obj = export(estimator, args.focus_comparison, overlap=args.mask_overlap)
    args.output.mkdir(parents=True, exist_ok=False)
    pending = args.output / "geometry.json.pending"
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    model = PairRanker(pending, torch.device("cpu"), depth=parents[0], axial=parents[1], diameter=parents[2])
    train_stats = validate(training, estimator, model.geometry)
    valid_stats = validate(load_examples(parts["valid"], overlap=args.mask_overlap), estimator, model.geometry)
    checkpoint = args.output / "geometry.json"
    pending.replace(checkpoint)
    report = dict(
        format=obj["format"], policy=obj["policy"],
        seed=SEED, tolerance_um=TOLERANCE_UM, train=train_stats, valid=valid_stats,
        parent=sha256_file(args.focus_comparison), checkpoint_sha256=sha256_file(checkpoint),
        manifests=[sha256_file(f) for f in args.manifests],
        exclusions=[sha256_file(f) for f in args.exclude_manifests],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude-manifests", type=Path, nargs="+", default=[])
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--axial-correction", type=Path, required=True)
    parser.add_argument("--diameter-checkpoint", type=Path, required=True)
    parser.add_argument("--focus-comparison", type=Path, required=True)
    parser.add_argument(
        "--mask-overlap", action="store_true",
        help="Use the 204-feature comparison with overlap of the three measured phase masks.",
    )
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
