"""Make per-image training tables from a frozen focus comparison run on labelled simulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from holod3.acquisition import AcquisitionConfig
from holod3.artifacts import sha256_file
from src.depth.pair_geometry import POLICY
from src.depth.pairwise import read_comparison
from src.detection.frame_correction import FEATURES, OUTPUTS, features
from src.evaluation.evaluate_pipeline import load_truth, match_frame


def comparison_info(comparison: Path) -> tuple[tuple[str, str, str], str]:
    obj, geometry = read_comparison(comparison)
    digests = obj.get("parents")
    if (
        not isinstance(digests, list) or len(digests) != 3
        or not all(isinstance(x, str) and len(x) == 64 for x in digests)
    ):
        raise ValueError("Invalid focus comparison parent information")
    method = "radial_complex_pair_geometry_axial" if geometry is not None else "radial_complex_pair_axial"
    return tuple(digests), method


def parents(comparison: Path) -> tuple[str, str, str]:
    return comparison_info(comparison)[0]


def measurements(run: Path, comparison: Path, frame_stats: Path) -> tuple[pd.DataFrame, dict]:
    """Reject incompatible models and partial tables before joining to truth."""
    table = run / "particles_3d.csv"
    rows = pd.read_csv(table, converters={"geometry_margin": float})
    meta = json.loads((run / "fused_depth_slice_metrics.json").read_text(encoding="utf-8"))
    (depth, axial, diameter), method = comparison_info(comparison)
    digest = sha256_file(comparison)
    required = dict(
        phase_centroids=True, slice_start=1, slice_end=1024, slice_step=16, complex_max_candidates=13,
        processed_rows=len(rows), axial_correction_sha256=axial, focus_comparison_sha256=digest,
    )
    if any(meta.get(k) != value for k, value in required.items()) or meta.get("frame_correction_sha256"):
        raise ValueError("Use a full sweep with the original focus comparison and phase centroids before frame correction")
    recorded = {
        "depth_primary": depth, "depth_correction": axial, "diameter": diameter, "focus_comparison": digest,
    }
    for name, expected in recorded.items():
        column = f"{name}_checkpoint_sha256"
        if column in rows and not rows[column].eq(expected).all():
            raise ValueError(f"Inconsistent {name} fingerprint")
    if rows.empty or any(k in rows for k in OUTPUTS) or not rows.depth_method.eq(method).all():
        raise ValueError("Expected uncorrected particles from the paired focus model")
    if method == "radial_complex_pair_geometry_axial":
        required_columns = {"rank_before_geometry", "geometry_compared", "geometry_margin", "focus_compared"}
        if not required_columns.issubset(rows):
            raise ValueError("Missing focus geometry measurements")
        changed = rows.depth_candidate_rank != rows.rank_before_geometry
        if (
            rows.geometry_compared.dtype != bool or rows.focus_compared.dtype != bool
            or (rows.geometry_compared & ~rows.focus_compared).any()
            or not rows.rank_before_geometry.isin(range(1, 14)).all()
            or not np.isfinite(rows.geometry_margin).all()
            or (rows.geometry_margin[~rows.geometry_compared] != 0).any()
            or not np.array_equal(changed, rows.geometry_margin > POLICY["margin"])
            or meta.get("focus_geometry_reviews") != rows.geometry_compared.sum()
            or meta.get("focus_geometry_switches") != changed.sum()
        ):
            raise ValueError("Inconsistent focus geometry measurements")
    counts = pd.read_csv(frame_stats, usecols=["frame", "file", "n_detections"])
    if (
        not counts.frame.is_unique or not rows.row_id.is_unique or rows.row_id.dtype.kind not in "iu"
        or (rows.row_id < 0).any() or rows[["file", "frame"]].isna().any(axis=None)
        or not rows.frame.isin(counts.frame).all()
    ):
        raise ValueError("Missing or ambiguous detection identifiers")
    observed = rows.groupby("frame").size().reindex(counts.frame, fill_value=0)
    if not np.array_equal(observed, counts.n_detections):
        raise ValueError("Frame correction requires the complete set of detections in every image")
    filenames = counts.set_index("frame").file.map(lambda path: Path(path).stem)
    if not rows.file.map(lambda path: Path(path).stem).eq(rows.frame.map(filenames)).all():
        raise ValueError("Particle and detector filenames disagree")
    source = dict(
        depth_sha256=depth, axial_sha256=axial, diameter_sha256=diameter, comparison_sha256=digest,
        particles_sha256=sha256_file(table), frame_stats_sha256=sha256_file(frame_stats),
        fused_radial_reductions=int(meta["fused_radial_reductions"]), slice_step=16, max_candidates=13,
    )
    return rows, source


def examples(rows: pd.DataFrame, truth: pd.DataFrame) -> dict[str, np.ndarray]:
    x = features(rows)
    base = rows[["z_um", "final_diameter_um"]].to_numpy(dtype=np.float64)
    if not np.isfinite(base).all() or (base[:, 1] <= 0).any():
        raise ValueError("Invalid uncorrected particle measurements")
    target = np.full_like(base, np.nan)
    pairs = match_frame(truth, rows, 8.0)
    if pairs:
        labels, indices, _ = zip(*pairs, strict=True)
        values = truth.iloc[list(labels)][["z_um", "diameter_um"]].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values[:, 1] <= 0).any():
            raise ValueError("Invalid matched particle labels")
        target[list(indices)] = values
    return dict(x=x, columns=np.asarray(FEATURES), row_id=rows.row_id.to_numpy(), base=base, truth=target)


def prepare(args: argparse.Namespace) -> None:
    acquisition = args.dataset / "acquisition.yaml"
    cfg = AcquisitionConfig.load(acquisition)
    optics = cfg.optics
    if (
        cfg.mode != "dual_phase_retrieval" or optics.image_size_px != 1024 or optics.slice_count != 1024
        or optics.pixel_pitch_um != 10 or optics.slice_spacing_um != 100 or optics.wavelength_um != 0.6328
    ):
        raise ValueError("Use the dual-camera geometry of the paired 1024-plane model")
    records = cfg.frame_records()
    split = pd.read_csv(args.splits, usecols=["frame", "split"])
    if (
        split.empty or not split.frame.is_unique or not split.frame.isin(range(len(records))).all()
        or not split.split.isin(["train", "valid"]).all()
    ):
        raise ValueError("Expected distinct zero-based frames with a train or valid split")
    stats = args.frame_stats or args.run_dir / "frame_stats.csv"
    rows, source = measurements(args.run_dir, args.focus_comparison, stats)
    source["acquisition_sha256"] = sha256_file(acquisition)
    truth = load_truth(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for frame, role in split.sort_values("frame")[["frame", "split"]].itertuples(index=False, name=None):
        frame = int(frame)
        record = records[frame]
        detections = rows[rows.frame == frame]
        if detections.empty or record.secondary is None or any(Path(s).stem != record.stem for s in detections.file.unique()):
            raise ValueError(f"Missing detections or mismatched camera files at frame {frame}")
        data = examples(detections, truth[truth.frame == frame])
        path = args.output / f"{frame:06d}.npz"
        np.savez(path, **data)
        manifest.append(dict(
            **source, frame=frame, split=role, rows=len(detections), detections=len(detections),
            matched=int(np.isfinite(data["truth"][:, 0]).sum()), profile=path.name, profile_sha256=sha256_file(path),
            primary_sha256=sha256_file(record.primary), secondary_sha256=sha256_file(record.secondary),
        ))
    pd.DataFrame(manifest).to_csv(args.output / "manifest.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True, help="Complete paired-focus run, with phase centroids.")
    p.add_argument("--frame-stats", type=Path, help="Detector counts. Defaults to frame_stats.csv in the run directory.")
    p.add_argument("--splits", type=Path, required=True, help="CSV of frame and split (train or valid).")
    p.add_argument("--focus-comparison", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
