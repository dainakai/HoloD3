"""Fit the symmetric focus comparator and export only its inference arrays as JSON."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from holod3.artifacts import sha256_file
from scripts.prepare_focus_pairs import ALTERNATIVES
from scripts.train_phase_diameter import read_phase_sources
from src.depth.axial import load_axial_checkpoint
from src.depth.complex import load_complex_checkpoint
from src.depth.pairwise import COLUMNS, FEATURES, N_TREES, PAIR_FORMAT, TREE_DEPTH, PairRanker
from src.diam.model import PhaseAreaDiameterNet, load_model

CPU = torch.device("cpu")
SEED = 15599
PEAKS = ALTERNATIVES + 1


@dataclass(frozen=True)
class Examples:
    values: np.ndarray
    planes: np.ndarray
    attributes: np.ndarray
    depth_um: np.ndarray
    truth_um: np.ndarray


def verify_sources(
    paths: list[Path], exclude: list[Path], parents: tuple[Path, Path, Path],
) -> dict[str, list[tuple[Path, int]]]:
    """Require the same model identities and reject reused frames, including the secondary camera."""
    files, source = read_phase_sources(paths, exclude)
    depth, axial, diameter = parents
    if (
        source.slice_step != 16 or source.max_candidates != 13
        or source.depth_sha256 != sha256_file(depth) or source.axial_sha256 != sha256_file(axial)
    ):
        raise ValueError("Pair profiles require the original depth and axial checkpoints, step 16 and 13 peaks")
    digest = sha256_file(diameter)
    for manifest in paths:
        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("diameter_sha256") != digest:
                    raise ValueError("Pair profiles require their original diameter checkpoint")
    load_complex_checkpoint(depth, CPU, slice_step=16, pixel_pitch_um=10, slice_spacing_um=100, wavelength_um=0.6328)
    load_axial_checkpoint(axial, CPU, depth_path=depth, slice_step=16, max_candidates=13)
    model, _, _, _ = load_model(diameter.resolve(), CPU)
    if not isinstance(model, PhaseAreaDiameterNet):
        raise ValueError("Expected a phase area diameter checkpoint")
    return files


def load_examples(files: list[tuple[Path, int]]) -> Examples:
    shapes = {
        "values": (PEAKS, len(FEATURES)), "planes": (PEAKS,), "attributes": (3,),
        "depth_um": (PEAKS,), "truth_um": (2,),
    }
    parts: dict[str, list[np.ndarray]] = {name: [] for name in shapes}
    for path, n in files:
        with np.load(path, allow_pickle=False) as data:
            index = data["detection_index"]
            if (
                n < 1 or index.shape != (n,) or not np.issubdtype(index.dtype, np.integer)
                or (index < 0).any() or (index[1:] <= index[:-1]).any()
            ):
                raise ValueError(f"Invalid detection order in {path}")
            for name, shape in shapes.items():
                x = data[name]
                if x.shape != (n, *shape) or x.dtype.kind != "f" or not np.isfinite(x).all():
                    raise ValueError(f"Invalid {name} in {path}")
                parts[name].append(x)
    batch = Examples(**{name: np.concatenate(values) for name, values in parts.items()})
    scores = batch.values[:, 1:, FEATURES.index("model")]
    if (
        (np.diff(np.sort(batch.planes, axis=1), axis=1) <= 16).any()
        or (batch.planes < 1).any() or (batch.planes != np.floor(batch.planes)).any()
        or (batch.depth_um < 0).any() or (np.abs(batch.depth_um - 100 * (batch.planes - 1)) > 1960.1).any()
        or (batch.truth_um[:, 1] <= 0).any() or (batch.values[:, :, FEATURES.index("diameter")] <= 0).any()
        or (batch.values[:, 0, FEATURES.index("quality")] >= 6).any()
        or (np.diff(scores, axis=1) > 0).any()
    ):
        raise ValueError("Invalid peak spacing, focus order, depth or diameter measurements")
    return batch


def comparisons(batch: Examples, reverse: bool = False) -> pd.DataFrame:
    """Use the inference feature order for each of the four challengers and its reversed example."""
    left = batch.values[:, 1:]
    right = np.broadcast_to(batch.values[:, :1], left.shape)
    if reverse:
        left, right = right, left
    gap = np.abs(batch.planes[:, 1:] - batch.planes[:, :1])
    meta = np.broadcast_to(batch.attributes[:, None], (*gap.shape, 3))
    x = np.concatenate((left - right, left, right, gap[:, :, None], meta), axis=2)
    return pd.DataFrame(x.reshape(-1, len(COLUMNS)), columns=COLUMNS)


def fit(batch: Examples) -> tuple[HistGradientBoostingClassifier, int]:
    hit = np.abs(batch.depth_um - batch.truth_um[:, :1]) <= 800
    use = (hit[:, 1:] != hit[:, :1]).ravel()
    target = hit[:, 1:].ravel()[use]
    if len(target) < 50:
        raise ValueError("Need at least 50 comparisons with exactly one peak within 800 µm")
    x = pd.concat([comparisons(batch, rev).loc[use] for rev in (False, True)], ignore_index=True)
    estimator = HistGradientBoostingClassifier(
        max_iter=N_TREES, learning_rate=0.095, max_depth=TREE_DEPTH, max_leaf_nodes=14,
        min_samples_leaf=50, random_state=SEED, l2_regularization=2.0, early_stopping=False,
    )
    estimator.fit(x, np.concatenate((target, ~target)))
    return estimator, len(target)


def arrays(estimator: HistGradientBoostingClassifier, parents: tuple[Path, Path, Path]) -> dict:
    """Expand short leaves to fixed depth. Both children of a completed branch have the same value."""
    if (
        list(estimator.feature_names_in_) != list(COLUMNS) or estimator.n_iter_ != N_TREES
        or estimator._baseline_prediction.item() != 0.0
    ):
        raise ValueError("Expected a balanced binary focus comparison model")
    width = 2**TREE_DEPTH
    feature = np.zeros((N_TREES, width - 1), dtype=np.int64)
    threshold = np.zeros((N_TREES, width - 1))
    leaves = np.zeros((N_TREES, width))
    # The training extra pins the scikit-learn version for this internal tree representation.
    for i, (tree,) in enumerate(estimator._predictors):
        active = [0]
        for level in range(TREE_DEPTH):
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
            raise ValueError("Focus comparison tree exceeds the inference depth")
        leaves[i] = tree.nodes["value"][active]
    return dict(
        format=PAIR_FORMAT, columns=list(COLUMNS), parents=[sha256_file(p) for p in parents],
        policy=dict(quality_gate=6, alternatives=2, margin=0),
        feature=feature.tolist(), threshold=threshold.tolist(), leaves=leaves.tolist(),
    )


@torch.inference_mode()
def validate(batch: Examples, estimator: HistGradientBoostingClassifier, model: PairRanker) -> dict:
    """Report only matched, eligible validation rows. Test the exported tree decisions in both directions."""
    for reverse in (False, True):
        inputs = comparisons(batch, reverse)
        expected = estimator.decision_function(inputs)
        x = torch.from_numpy(inputs.to_numpy(copy=True))
        actual = torch.cat([model.scores(part) for part in x.split(1024)]).numpy()
        if not np.allclose(expected, actual, rtol=0, atol=1e-10):
            raise ValueError("Exported focus scores disagree with the fitted model")
    margins = []
    for start in range(0, len(batch.values), 512):
        part = slice(start, start + 512)
        margins.append(model.margins(
            torch.from_numpy(batch.values[part, :3]), torch.from_numpy(batch.planes[part, :3]),
            torch.from_numpy(batch.attributes[part]),
        ))
    margin = torch.cat(margins).numpy()
    pick = np.where(margin.max(1) > 0, margin.argmax(1) + 1, 0)
    z = np.abs(batch.depth_um - batch.truth_um[:, :1])
    d = np.abs(batch.values[:, :, FEATURES.index("diameter")] - batch.truth_um[:, 1:])
    i = np.arange(len(pick))
    before, after = z[:, 0] > 5000, z[i, pick] > 5000
    return dict(
        matched_eligible=len(pick), changed=int((pick > 0).sum()),
        depth_mae_before_um=float(z[:, 0].mean()), depth_mae_after_um=float(z[i, pick].mean()),
        mask_diameter_mae_before_um=float(d[:, 0].mean()), mask_diameter_mae_after_um=float(d[i, pick].mean()),
        recovered_over_5mm=int((before & ~after).sum()), introduced_over_5mm=int((~before & after).sum()),
    )


def train(args: argparse.Namespace) -> None:
    parents = (args.depth_checkpoint, args.axial_correction, args.diameter_checkpoint)
    files = verify_sources(args.manifests, args.exclude_manifests, parents)
    train_data = load_examples(files["train"])
    estimator, count = fit(train_data)
    validation = load_examples(files["valid"])
    args.output.mkdir(parents=True, exist_ok=False)
    pending = args.output / "pair.partial"
    pending.write_text(json.dumps(arrays(estimator, parents), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    model = PairRanker(pending, CPU, depth=parents[0], axial=parents[1], diameter=parents[2])
    report = dict(
        seed=SEED, comparisons_before_reversal=count, train_rows=len(train_data.values),
        train_frames=len(files["train"]), validation_frames=len(files["valid"]),
        validation=validate(validation, estimator, model),
        inputs=[sha256_file(p) for p in args.manifests],
        exclusions=[sha256_file(p) for p in args.exclude_manifests],
        checkpoint_sha256=sha256_file(pending),
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
    pending.rename(args.output / "pair.json")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--exclude-manifests", nargs="+", type=Path, default=[])
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--axial-correction", type=Path, required=True)
    parser.add_argument("--diameter-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
