"""Advisory checks for a completed paired-focus and rim-correction run."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.measurement_features import FEATURES as FRAME_FEATURES
from src.detection.measurement_features import features as frame_features

FORMAT = "rim_quality_v1"
TREES = 96
DEPTH = 5
PARENTS = ("detector", "depth_primary", "diameter", "depth_correction", "focus_comparison", "rim_correction")
EVENT = {"center_gate_px": 8.0, "max_z_error_um": 800.0, "max_diameter_error_um": 5.0}
COLUMNS = FRAME_FEATURES[:35] + (
    "rim_applied", "rim_shift", "abs_rim_shift", "rim_resize", "abs_rim_resize", "scaled_resize", "abs_scaled_resize",
)
KEYS = ["frame", "file", "row_id"]
INPUTS = {
    "xc", "yc", "seg_xc", "seg_yc", "phase_x_px", "phase_y_px", "img_w", "img_h", "phase_mask_softness",
    "diameter_um", "slice_diam_pred_um", "slice_diam_sigma_um", "w", "h", "conf", "z_um", "coarse_slice",
    "axial_correction_um", "depth_candidate_rank", "rank_before_comparison", "depth_quality_score",
    "focus_comparison_margin", "bbox_avg_side_um", "diameter_method", "diameter_fallback_to_contrast_area",
    "model_score", "coarse_score", "final_diameter_um", "rim_diameter_um", "rim_applied", "rim_z_um",
}


def features(rows: pd.DataFrame) -> np.ndarray:
    """Compute each row independently. Measured shifts are relative to the uncorrected estimates."""
    if not pd.api.types.is_bool_dtype(rows["rim_applied"]) or rows["rim_applied"].isna().any():
        raise ValueError("Expected a boolean rim application flag")
    numeric = sorted(INPUTS - {"diameter_method", "rim_applied"})
    if not np.isfinite(rows[numeric].to_numpy(float)).all() or rows["diameter_method"].isna().any():
        raise ValueError("Invalid rim measurement inputs")
    z = rows["rim_z_um"].to_numpy(float)
    d = rows["rim_diameter_um"].to_numpy(float)
    if not (np.isfinite(d).all() and (d > 0).all() and ((0 <= z) & (z <= 102300)).all()):
        raise ValueError("Invalid rim depth or diameter")
    dz = z - rows["z_um"].to_numpy(float)
    dd = d - rows["final_diameter_um"].to_numpy(float)
    scaled = dd / rows["slice_diam_sigma_um"].to_numpy(float).clip(0.1)
    x = np.column_stack((
        frame_features(rows)[:, :35], rows["rim_applied"].to_numpy(float),
        dz, abs(dz), dd, abs(dd), scaled, abs(scaled),
    )).astype(np.float32)
    if x.shape != (len(rows), len(COLUMNS)) or not np.isfinite(x).all():
        raise ValueError("Invalid measurement quality inputs")
    return x


def validate_parents(hashes: dict) -> None:
    if not isinstance(hashes, dict) or set(hashes) != set(PARENTS) or not all(
        isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes.values()
    ):
        raise ValueError("Invalid measurement quality model identities")


def load_run(directory: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Reject missing rows, different checkpoint identities and incompatible depth grids."""
    summary = json.loads((directory / "pipeline_summary.json").read_text(encoding="utf-8"))
    optics = summary["optics"]
    options = summary["performance_options"]
    fallbacks = summary["fallbacks"]
    if (
        summary["holography_mode"] != "dual_phase_retrieval" or summary["depth_scorer"] != "complex"
        or summary["depth_slice_step"] != 16 or optics["pixel_pitch_um"] != 10
        or optics["slice_spacing_um"] != 100 or optics["wavelength_um"] != 0.6328 or optics["slice_count"] != 1024
        or optics["reconstruction_start_um"] != 80200 or summary["recenter_on_slice"] is not False
        or summary["local_refinement"] is not True or summary["diameter_calibration"] is not None
        or options["complex_max_candidates"] != 13 or options["phase_centroids"] is not True
        or options["fft_padding_side"] != 1536 or options["yolo_image_size"] != 1024
        or fallbacks["depth_router"] is not False or fallbacks["minip_bbox"] is not True
        or fallbacks["diameter_underprediction"] is not True or fallbacks["diameter_ratio_threshold"] != 0.35
        or fallbacks["diameter_min_bbox_side_um"] != 250
    ):
        raise ValueError("Measurement quality requires the 16-slice paired dual-camera configuration")
    artifacts = summary["model_artifacts"]
    if not all(isinstance(artifacts.get(k), dict) and "sha256" in artifacts[k] for k in PARENTS):
        raise ValueError("Expected a complete rim-corrected run")
    hashes = {k: artifacts[k]["sha256"] for k in PARENTS}
    validate_parents(hashes)
    # Preserve leading zeros, including the rare case where a digest has only digits.
    digests = {name + "_checkpoint_sha256": str for name in hashes}
    columns = sorted(INPUTS.union(KEYS, digests))
    rows = pd.read_csv(directory / "particles_3d.csv", usecols=columns, dtype=digests)
    stats = pd.read_csv(directory / "frame_stats.csv")
    counts = rows.groupby("frame").size()
    if (
        stats["frame"].duplicated().any() or stats[["frame", "file", "n_detections"]].isna().any(axis=None)
        or len(stats) != summary["selected_frames"] or not len(stats)
        or any(not pd.api.types.is_integer_dtype(stats[c]) for c in ("frame", "n_detections"))
        or (len(rows) and any(not pd.api.types.is_integer_dtype(rows[c]) for c in ("frame", "row_id")))
        or rows[KEYS].isna().any(axis=None) or rows["row_id"].duplicated().any()
        or not rows["frame"].isin(stats["frame"]).all()
        or not np.array_equal(counts.reindex(stats["frame"], fill_value=0), stats["n_detections"])
        or not rows["file"].eq(rows["frame"].map(stats.set_index("frame")["file"])).all()
    ):
        raise ValueError("Particle rows disagree with detector frame statistics")
    for name, digest in hashes.items():
        key = name + "_checkpoint_sha256"
        if rows[key].isna().any() or not rows[key].eq(digest).all():
            raise ValueError(f"Unexpected {name} checkpoint in particle rows")
    return rows, hashes


class MeasurementQuality:
    """Evaluate a fixed-depth tree ensemble without a training dependency."""

    def __init__(self, path: Path, parents: dict[str, str]):
        validate_parents(parents)
        if path.stat().st_size > 1024**2:
            raise ValueError("Measurement quality checkpoint too large")
        obj = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(obj, dict) or obj.get("format") != FORMAT or obj.get("columns") != list(COLUMNS)
            or obj.get("event") != EVENT or obj.get("parents") != parents
        ):
            raise ValueError("Incompatible measurement quality checkpoint or parent models")

        def scalar(name: str, low: float, high: float) -> float:
            value = obj.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid measurement quality {name}")
            return float(value)

        self.bias = scalar("bias", -100, 100)
        self.cutoff = scalar("cutoff", 0, 1)
        width = 2**DEPTH

        def matrix(key: str, size: int, integer: bool = False):
            x = np.asarray(obj.get(key))
            if (
                x.shape != (TREES, size) or x.dtype.kind not in ("iu" if integer else "fiu")
                or not np.isfinite(x).all()
            ):
                raise ValueError(f"Invalid measurement quality {key}")
            return x

        col = matrix("feature", width - 1, True)
        if (col < 0).any() or (col >= len(COLUMNS)).any():
            raise ValueError("Invalid measurement quality feature index")
        self.feature = col.astype(np.intp).reshape(-1)
        self.threshold = matrix("threshold", width - 1).astype(float).reshape(-1)
        self.leaves = matrix("leaves", width).astype(float)
        if (abs(self.leaves) > 100).any():
            raise ValueError("Invalid measurement quality leaf weight")

    def score(self, x: np.ndarray) -> np.ndarray:
        if x.shape != (len(x), len(COLUMNS)) or not np.isfinite(x).all():
            raise ValueError("Expected a finite measurement quality feature matrix")
        values = np.full(len(x), self.bias, dtype=np.float64)
        # A tree at a time keeps memory proportional to the number of rows.
        split_count = 2**DEPTH - 1
        for start in range(0, len(x), 32768):
            part = slice(start, start + 32768)
            batch = x[part]
            idx = np.arange(len(batch))
            for i, leaf in enumerate(self.leaves):
                offset = i * split_count
                node = np.zeros(len(batch), dtype=np.intp)
                for _ in range(DEPTH):
                    pos = node + offset
                    right = batch[idx, self.feature[pos]] > self.threshold[pos]
                    node = 2 * node + 1 + right
                values[part] += leaf[node - split_count]
        return 1 / (1 + np.exp(-values.clip(-700, 700)))

    def review(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = rows[KEYS].copy()
        score = self.score(features(rows)) if len(rows) else np.empty(0)
        out["measurement_quality"] = score
        out["review_recommended"] = score < self.cutoff
        return out
