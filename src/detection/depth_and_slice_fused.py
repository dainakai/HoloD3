#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

cv2.setNumThreads(1)
try:
    cv2.ocl.setUseOpenCL(False)
except AttributeError:
    pass


def find_repo_root(start: Path) -> Path:
    for path in [start, *start.parents]:
        if (path / "pyproject.toml").is_file() and (path / "src").is_dir():
            return path
    raise RuntimeError(f"Could not find repo root from {start}")


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = find_repo_root(SCRIPT_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from holod3.config import (  # noqa: E402
    validate_complex_options,
    validate_focus_comparison,
    validate_frame_correction,
    validate_rim_correction,
)
from holod3.acquisition import AcquisitionConfig, FrameRecord  # noqa: E402
from holod3.phase_grid import PhaseGrid, REFERENCE_PITCH, REFERENCE_SPACING, REFERENCE_WAVELENGTH, model_domain_warning
from holod3.reconstruction import (  # noqa: E402
    PropagationSetup,
    WavefrontCache,
    build_propagation_setup,
    load_frame_arrays,
    wavefront_from_arrays,
)
from src.detection.depth_runtime import (  # noqa: E402
    CudaRoiAbs2Cropper,
    TransferSetup,
    centered_crops_with_mean_padding,
    crop_start_tensors,
    crop_start_xy_tensors,
    fft2,
    ifft2,
    load_model as load_depth_model,
    normalized_image_name,
    optimize_model_backend,
    run_model_batches,
    FrameTensorRTScore,
    retain_winning_crops,
    slice_values,
)
from src.common.cuda_graph import CudaGraphScorer  # noqa: E402
from src.common.cuda_fft import ReconstructionIFFT  # noqa: E402
from src.diam.inference import (  # noqa: E402
    convert_diameter_pitch,
    optimize_slice_model_backend,
    predict_diameter_batch,
    training_pitch_um,
)
from src.diam.model import AreaDiameterNet, PhaseAreaDiameterNet, load_model as load_slice_model  # noqa: E402
from src.diam.calibration import DiameterCalibration, METHOD as CALIBRATION_METHOD
from src.detection.local_focus import LocalFocus, CROP, RADIUS, local_phase
from src.depth.radial import PROFILE_SIZE, load_radial_checkpoint
from src.depth.axial import axial_features, load_axial_checkpoint
from src.depth.pairwise import PairRanker
from src.detection.pair_focus import PairFocus
from src.depth.complex import load_complex_checkpoint
from src.detection.complex_focus import ComplexFocus
from src.detection.radial_focus import RadialFocus
from holod3.artifacts import sha256_file


DEFAULT_DEPTH_CHECKPOINT = REPO_ROOT / "models/production/depth-primary.pt"
DEFAULT_DEPTH_FALLBACK_CHECKPOINT = REPO_ROOT / "models/production/depth-fallback.pt"
DEFAULT_SLICE_WEIGHTS = REPO_ROOT / "models/production/diameter.pt"

CONTRAST_AREA_FRACTION = 0.70
CONTRAST_AREA_BG_PERCENTILE = 90.0
CONTRAST_AREA_PEAK_PERCENTILE = 95.0
CONTRAST_AREA_CORE_RADIUS_SCALE = 0.30
CONTRAST_AREA_ROI_SCALE = 1.8
CONTRAST_AREA_ROI_MARGIN_PX = 4.0
CONTRAST_AREA_MIN_ROI_RADIUS_PX = 7.0
CONTRAST_AREA_FULL_GATE_PX = 2.0


def portable_model_id(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return f"external:{path.name}"


def repo_path(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Estimate depth and SliceDiamModel diameter in one per-frame pass."
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--acquisition-config", type=Path, required=True)
    p.add_argument("--input", type=Path, default=None, help="Default: <run-dir>/tracks_with_diameter.csv")
    p.add_argument("--depth-output", type=Path, default=None, help="Default: <run-dir>/tracks_with_diam_depth.csv")
    p.add_argument("--slice-output", type=Path, default=None, help="Default: <run-dir>/tracks_with_estdepth_slice_diameter.csv")
    p.add_argument("--final-output", type=Path, default=None, help="Optional final particles_3d.csv with hybrid diameter columns.")
    p.add_argument("--metrics-output", type=Path, default=None, help="Default: <run-dir>/fused_depth_slice_metrics.json")
    p.add_argument("--hybrid-metrics-output", type=Path, default=None, help="Optional hybrid diameter metrics when --final-output is used.")
    p.add_argument("--depth-checkpoint", type=Path, default=DEFAULT_DEPTH_CHECKPOINT)
    p.add_argument("--depth-fallback-checkpoint", type=Path, default=DEFAULT_DEPTH_FALLBACK_CHECKPOINT)
    p.add_argument(
        "--depth-router",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Route small bbox-fallback measurements to the baseline DepthModel.",
    )
    p.add_argument("--depth-router-max-diameter-um", type=float, default=75.0)
    p.add_argument("--slice-diam-weights", type=Path, default=DEFAULT_SLICE_WEIGHTS)
    p.add_argument("--diameter-calibration", type=Path, help="Checkpoint-specific four-view calibration JSON.")
    p.add_argument("--local-refinement", action="store_true", help="Refocus complex crops around a coarse axial peak.")
    p.add_argument("--depth-scorer", choices=["focus", "radial", "complex"], default="focus")
    p.add_argument("--complex-field-cache-mib", type=int, default=0, help="Field stack limit in MiB (0 streams).")
    p.add_argument("--complex-max-candidates", type=int, choices=[3, 9, 13], default=3)
    p.add_argument("--scale-phase-overlap", action="store_true", help="Use physical optics with reference model units.")
    p.add_argument("--phase-centroids", action="store_true", help="Append phase mask centres without replacing ROI positions.")
    p.add_argument("--rim-correction", type=Path, help="Append estimates from the measured phase mask rim.")
    p.add_argument("--frame-correction", type=Path, help="Append depth and diameter estimates using all detections per image.")
    p.add_argument("--focus-comparison", type=Path, help="Compare uncertain foci with a paired phase-mask model.")
    p.add_argument("--axial-correction", type=Path, help="Optional complex depth residual checkpoint.")
    p.add_argument(
        "--fused-radial-reductions", action="store_true",
        help="Use the experimental CUDA annulus and local gradient reductions for radial depth.",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--crop-size", type=int, default=64)
    p.add_argument("--frames", type=int, default=0, help="0 means all frames.")
    p.add_argument("--row-limit", type=int, default=0, help="0 means all rows.")
    p.add_argument("--only-file", default="")
    p.add_argument("--slices", type=int, default=0, help="0 means the acquisition slice count.")
    p.add_argument("--slice-start", type=int, default=1)
    p.add_argument("--slice-end", type=int, default=0, help="0 means final slice.")
    p.add_argument("--slice-step", type=int, default=1)
    p.add_argument("--slice-block", type=int, default=8)
    p.add_argument(
        "--padlen",
        type=int,
        default=0,
        help="Optional FFT-side override; 0 uses acquisition.reconstruction.fft_padding_side.",
    )
    p.add_argument("--depth-batch-size", type=int, default=256)
    p.add_argument("--depth-cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse-depth-crops", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-input-reuse", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fuse-ifft-normalization", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--diam-batch-size", type=int, default=512)
    p.add_argument("--diam-model-backend", choices=["tensorrt", "torch"], default="tensorrt")
    p.add_argument("--amp", action="store_true", help="Deprecated for TensorRT backend; kept for torch fallback.")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile-model", action="store_true", help="Only used with --model-backend torch.")
    p.add_argument("--model-backend", choices=["tensorrt", "torch"], default="tensorrt")
    p.add_argument("--fft-backend", choices=["torch"], default="torch")
    p.add_argument("--mask-radius-diam-scale", type=float, default=None)
    p.add_argument("--mask-min-radius-px", type=float, default=None)
    p.add_argument("--mask-softness-px", type=float, default=None)
    p.add_argument("--stream-csv-writes", action="store_true", help="Write output CSV chunks from a background thread.")
    p.add_argument("--particle-csv-backend", choices=("pandas", "polars"), default="pandas")
    p.add_argument("--stream-write-chunk-frames", type=int, default=50)
    p.add_argument("--stream-write-queue-size", type=int, default=4)
    p.add_argument("--prefetch-holo-workers", type=int, default=0)
    p.add_argument("--prefetch-holo-frames", type=int, default=4)
    p.add_argument(
        "--slice-diam-frame-batch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Accumulate reconstructed crops for one frame and run SliceDiam in large batches.",
    )
    p.add_argument(
        "--depth-buffer-reuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse per-frame padded/crop/diameter buffers and avoid block torch.cat.",
    )
    p.add_argument(
        "--depth-inplace-propagation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clone base frequency once and propagate with in-place multiply.",
    )
    p.add_argument(
        "--recenter-on-slice",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Refine seg_xc/seg_yc with contrast-area centroid on the estimated reconstructed slice crop.",
    )
    p.add_argument("--hybrid-ratio-threshold", type=float, default=0.35)
    p.add_argument("--hybrid-min-bbox-side-um", type=float, default=250.0)
    p.add_argument(
        "--diameter-underprediction-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the MinIP diameter for large boxes with severe SliceDiam underprediction.",
    )
    p.add_argument("--final-only", action="store_true", help="Write only the final particle CSV and metrics.")
    args = p.parse_args(argv)
    if args.scale_phase_overlap and (not args.rim_correction or args.frame_correction or args.slice_end or args.slices):
        p.error("--scale-phase-overlap requires full-range rim correction and no frame correction")
    if args.rim_correction and (not args.final_output or 0 < args.slices < 1024):
        p.error("--rim-correction requires a full sweep and --final-output")
    if args.frame_correction and (args.row_limit > 0 or not args.final_output or 0 < args.slices < 1024):
        p.error("--frame-correction requires complete frames, a full sweep and --final-output")
    if args.particle_csv_backend != "pandas" and not args.final_output:
        p.error("--particle-csv-backend polars requires --final-output")
    if args.final_only and not args.final_output:
        p.error("--final-only requires --final-output")
    return args


def transfer_setup_for_padlen(
    acquisition: AcquisitionConfig,
    device: torch.device,
    requested_slices: int,
    requested_padlen: int,
) -> tuple[TransferSetup, PropagationSetup, int]:
    propagation = build_propagation_setup(acquisition, device)
    slices = (
        min(int(requested_slices), propagation.slice_count)
        if int(requested_slices) > 0
        else propagation.slice_count
    )
    padlen = int(requested_padlen) if int(requested_padlen) > 0 else propagation.padding_side
    if padlen < propagation.image_size:
        raise ValueError(f"padlen must be >= image size: {padlen} < {propagation.image_size}")
    if (padlen - propagation.image_size) % 2 != 0:
        raise ValueError(f"padlen - image size must be even: {padlen} - {propagation.image_size}")
    if padlen != propagation.padding_side:
        raise ValueError(
            "--padlen must match acquisition.reconstruction.fft_padding_side; edit acquisition.yaml to change it."
        )
    placeholder = torch.empty(0, device=device, dtype=torch.complex64)
    setup = TransferSetup(
        variables={
            "lambda": float(acquisition.optics.wavelength_um),
            "dx": float(acquisition.optics.pixel_pitch_um),
            "dz": float(acquisition.optics.slice_spacing_um),
            "datlen": float(acquisition.optics.image_side),
            "slices": float(slices),
        },
        coeffs=(
            propagation.distortion_coefficients
            if propagation.distortion_coefficients is not None
            else np.empty((0,), dtype=np.float64)
        ),
        dz_um=float(propagation.slice_spacing_um),
        datlen=int(propagation.image_size),
        slices=int(slices),
        z0_um=float(propagation.reconstruction_start_um),
        d_pr=propagation.phase_forward if propagation.phase_forward is not None else placeholder,
        d_pr_inv=propagation.phase_inverse if propagation.phase_inverse is not None else placeholder,
        d_tf_unshifted=propagation.initial_transfer,
        d_slice_unshifted=propagation.slice_transfer,
    )
    return setup, propagation, padlen


def frame_groups(df: pd.DataFrame, frames: int, only_file: str) -> list[tuple[str, np.ndarray]]:
    groups: list[tuple[str, np.ndarray]] = []
    for file_name, group in df.groupby("file", sort=True):
        norm = normalized_image_name(file_name)
        if only_file and norm != normalized_image_name(only_file):
            continue
        groups.append((norm, group.index.to_numpy(np.int64)))
        if frames > 0 and len(groups) >= frames:
            break
    return groups


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def component_for_particle(
    binary: np.ndarray,
    center_x: float,
    center_y: float,
    *,
    max_area_fraction: float = 0.70,
):
    nlabels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if nlabels <= 1:
        return None

    cx = int(round(center_x))
    cy = int(round(center_y))
    if 0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1]:
        label = int(labels[cy, cx])
        if label > 0:
            area = float(stats[label, cv2.CC_STAT_AREA])
            if 2 <= area <= binary.size * max_area_fraction:
                return label, stats[label], centroids[label]

    best = None
    best_score = None
    roi_area = binary.shape[0] * binary.shape[1]
    for label in range(1, nlabels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < 2 or area > roi_area * max_area_fraction:
            continue
        mx, my = centroids[label]
        dist2 = (mx - center_x) ** 2 + (my - center_y) ** 2
        score = dist2 / max(area, 1.0)
        if best_score is None or score < best_score:
            best = (label, stats[label], centroids[label])
            best_score = score
    return best


def recenter_particle_on_crop(
    crop: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    xc: float,
    yc: float,
) -> tuple[float, float, str, int]:
    h, w = crop.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    bbox_diameter_px = max(bw, bh)
    radius = max(
        CONTRAST_AREA_MIN_ROI_RADIUS_PX,
        0.5 * bbox_diameter_px * CONTRAST_AREA_ROI_SCALE + CONTRAST_AREA_ROI_MARGIN_PX,
    )
    crop_radius = int(math.ceil(radius))

    rx1 = max(0, int(math.floor(xc)) - crop_radius)
    ry1 = max(0, int(math.floor(yc)) - crop_radius)
    rx2 = min(w, int(math.floor(xc)) + crop_radius + 1)
    ry2 = min(h, int(math.floor(yc)) + crop_radius + 1)

    roi = crop[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return xc, yc, "recenter_fallback_empty_roi", 0

    blur = cv2.GaussianBlur(roi.astype(np.float32, copy=False), (3, 3), 0)
    local_cx = xc - rx1
    local_cy = yc - ry1

    yy, xx = np.indices(blur.shape)
    rr = np.hypot(xx - local_cx, yy - local_cy)
    background = float(np.percentile(blur, CONTRAST_AREA_BG_PERCENTILE))
    darkness = np.clip(background - blur.astype(np.float32), 0.0, None)
    core = darkness[rr <= max(2.0, bbox_diameter_px * CONTRAST_AREA_CORE_RADIUS_SCALE)]
    if core.size == 0:
        return xc, yc, "recenter_fallback_no_core", 0

    peak = float(np.percentile(core, CONTRAST_AREA_PEAK_PERCENTILE))
    if peak <= 1e-6:
        return xc, yc, "recenter_fallback_no_contrast", 0

    binary = (darkness >= CONTRAST_AREA_FRACTION * peak).astype(np.uint8) * 255
    selected = component_for_particle(binary, local_cx, local_cy)
    if selected is None:
        return xc, yc, "recenter_fallback_no_component", 0

    _label, stats, centroid = selected
    seg_x = rx1 + float(centroid[0])
    seg_y = ry1 + float(centroid[1])
    if math.hypot(seg_x - xc, seg_y - yc) > CONTRAST_AREA_FULL_GATE_PX:
        return xc, yc, "recenter_fallback_gate2px", 0
    return seg_x, seg_y, "reconstructed_contrast_area_f70_bg90_component", int(stats[cv2.CC_STAT_AREA])


def add_recenter_columns(
    frame: pd.DataFrame,
    indices: np.ndarray,
    recenter_x: np.ndarray,
    recenter_y: np.ndarray,
    recenter_method: list[str],
    recenter_area: np.ndarray,
) -> pd.DataFrame:
    out = frame.copy()
    out["orig_seg_xc"] = out["seg_xc"]
    out["orig_seg_yc"] = out["seg_yc"]
    out["recenter_x"] = recenter_x[indices]
    out["recenter_y"] = recenter_y[indices]
    out["recenter_method"] = [recenter_method[int(i)] for i in indices]
    out["recenter_area_px"] = recenter_area[indices]
    out["recenter_applied"] = (
        out["recenter_method"].to_numpy() == "reconstructed_contrast_area_f70_bg90_component"
    ).astype(np.int8)
    out["seg_xc"] = out["recenter_x"]
    out["seg_yc"] = out["recenter_y"]
    return out


class AsyncCsvWriter:
    def __init__(self, paths: dict[str, Path], *, max_queue: int, particle_csv_backend: str = "pandas") -> None:
        self.particle_csv_backend = particle_csv_backend
        self.polars_rows = 0
        self.paths = paths
        self.queue: queue.Queue[dict[str, pd.DataFrame] | None] = queue.Queue(maxsize=max(1, max_queue))
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="fused-csv-writer", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            if self.particle_csv_backend == "polars":
                from src.detection.particle_csv import write_particle_csv

            files = {}
            wrote_header = {name: False for name in self.paths}
            try:
                for name, path in self.paths.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    files[name] = path.open("w", encoding="utf-8", newline="")
                while True:
                    item = self.queue.get()
                    try:
                        if item is None:
                            break
                        for name, frame in item.items():
                            if frame.empty:
                                continue
                            if name == "final" and self.particle_csv_backend == "polars":
                                self.polars_rows += write_particle_csv(frame, files[name], header=not wrote_header[name])
                            else:
                                frame.to_csv(files[name], index=False, header=not wrote_header[name])
                            wrote_header[name] = True
                    finally:
                        self.queue.task_done()
            finally:
                for f in files.values():
                    f.close()
        except BaseException as exc:  # noqa: BLE001
            self.error = exc

    def _enqueue(self, item: dict[str, pd.DataFrame] | None) -> None:
        # A failed writer can leave a full queue behind. Check again while
        # waiting, including when sending the final sentinel.
        while self.error is None:
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue
        raise RuntimeError("CSV writer thread failed") from self.error

    def write(self, item: dict[str, pd.DataFrame]) -> None:
        self._enqueue(item)

    def close(self) -> float:
        started = time.perf_counter()
        self._enqueue(None)
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("CSV writer thread failed") from self.error
        return time.perf_counter() - started


class HoloPrefetcher:
    def __init__(
        self,
        groups: list[tuple[str, np.ndarray]],
        acquisition: AcquisitionConfig,
        records: dict[str, FrameRecord],
        propagation: PropagationSetup,
        *,
        workers: int,
        lookahead: int,
    ) -> None:
        self.groups = groups
        self.acquisition = acquisition
        self.records = records
        self.propagation = propagation
        self.executor = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="holo-prefetch")
        self.lookahead = max(1, lookahead)
        self.next_submit = 0
        self.futures: dict[int, Future[tuple[np.ndarray, np.ndarray | None]]] = {}
        self._submit_until(0)

    def _load_frame(self, file_name: str) -> tuple[np.ndarray, np.ndarray | None]:
        stem = Path(file_name).stem
        try:
            record = self.records[stem]
        except KeyError as exc:
            raise FileNotFoundError(f"No raw hologram matches detected MinIP frame {file_name!r}.") from exc
        return load_frame_arrays(self.acquisition, record, self.propagation)

    def _submit_until(self, current_index: int) -> None:
        target = min(len(self.groups), current_index + self.lookahead)
        while self.next_submit < target:
            file_name, _ = self.groups[self.next_submit]
            self.futures[self.next_submit] = self.executor.submit(self._load_frame, file_name)
            self.next_submit += 1

    def get(self, index: int) -> tuple[np.ndarray, np.ndarray | None]:
        self._submit_until(index + 1)
        future = self.futures.pop(index)
        return future.result()

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=False)


def compute_holo_from_arrays(
    primary_np: np.ndarray,
    secondary_np: np.ndarray | None,
    acquisition: AcquisitionConfig,
    propagation: PropagationSetup,
    device: torch.device,
) -> torch.Tensor:
    return wavefront_from_arrays(acquisition, primary_np, secondary_np, propagation, device)


def add_hybrid_columns(
    slice_frame: pd.DataFrame,
    *,
    ratio_threshold: float,
    min_bbox_side_um: float,
    pixel_pitch_um: float,
    reconstruction_start_um: float,
    slice_spacing_um: float,
    enabled: bool = True,
) -> tuple[pd.DataFrame, int]:
    if "diameter_px" in slice_frame.columns:
        diam_px = slice_frame["diameter_px"].to_numpy(float)
        pitch = np.where(diam_px > 0, slice_frame["diameter_um"].to_numpy(float) / diam_px, pixel_pitch_um)
    else:
        pitch = np.full(len(slice_frame), pixel_pitch_um, dtype=np.float64)
    bbox_avg_um = 0.5 * (slice_frame["w"].to_numpy(float) + slice_frame["h"].to_numpy(float)) * pitch
    slice_pred = slice_frame["slice_diam_pred_um"].to_numpy(float)
    current = slice_frame["diameter_um"].to_numpy(float)
    fallback = enabled & (bbox_avg_um >= min_bbox_side_um) & (slice_pred < ratio_threshold * bbox_avg_um)
    final = np.where(fallback, current, slice_pred)

    out = slice_frame.copy()
    out["bbox_avg_side_um"] = bbox_avg_um
    out["diameter_fallback_to_contrast_area"] = fallback.astype(np.int8)
    out["final_diameter_um"] = final
    out["final_diameter_source"] = np.where(fallback, "contrast_area_fallback", "slice_diammodel")
    out["final_diameter_rule"] = (
        (
            f"bbox_avg_side_um >= {min_bbox_side_um:g} and "
            f"slice_pred < {ratio_threshold:g} * bbox_avg_side_um"
        )
        if enabled
        else "disabled"
    )
    out["x_um"] = out["seg_xc"].astype(float) * pixel_pitch_um
    out["y_um"] = out["seg_yc"].astype(float) * pixel_pitch_um
    position = out.get("slice_refined", out["slice"])
    out["z_um"] = (position.astype(float) - 1.0) * slice_spacing_um
    out["depth_um"] = reconstruction_start_um + out["z_um"]
    return out, int(fallback.sum())


def main(argv: list[str] | None = None, *, wavefront_cache: WavefrontCache | None = None) -> None:
    args = parse_args(argv)
    run_dir = repo_path(args.run_dir)
    acquisition = AcquisitionConfig.load(repo_path(args.acquisition_config))
    grid = PhaseGrid(acquisition.optics) if args.scale_phase_overlap else None
    frame_record_list = acquisition.frame_records()
    frame_records_by_stem = {record.stem: record for record in frame_record_list}
    input_path = repo_path(args.input) if args.input else run_dir / "tracks_with_diameter.csv"
    depth_output = repo_path(args.depth_output) if args.depth_output else run_dir / "tracks_with_diam_depth.csv"
    slice_output = repo_path(args.slice_output) if args.slice_output else run_dir / "tracks_with_estdepth_slice_diameter.csv"
    final_output = repo_path(args.final_output) if args.final_output else None
    metrics_output = repo_path(args.metrics_output) if args.metrics_output else run_dir / "fused_depth_slice_metrics.json"
    hybrid_metrics_output = (
        repo_path(args.hybrid_metrics_output)
        if args.hybrid_metrics_output
        else (run_dir / "hybrid_diameter_metrics.json" if final_output is not None else None)
    )
    depth_checkpoint = repo_path(args.depth_checkpoint)
    depth_fallback_checkpoint = repo_path(args.depth_fallback_checkpoint)
    slice_weights = repo_path(args.slice_diam_weights)
    use_radial = args.depth_scorer in ("radial", "complex")
    if use_radial:
        if not args.local_refinement or args.depth_router:
            raise ValueError("Radial depth requires --local-refinement and --no-depth-router")
        if args.model_backend != "torch" or args.depth_cuda_graphs:
            raise ValueError("Radial depth requires --model-backend torch and --no-depth-cuda-graphs")
    if args.local_refinement and (args.crop_size != CROP or not args.slice_diam_frame_batch):
        raise ValueError("Local focus refinement requires 64 px crops and frame-batched diameter inference")
    calibration_path = repo_path(args.diameter_calibration) if args.diameter_calibration else None
    axial_path = repo_path(args.axial_correction) if args.axial_correction is not None else None
    pair_path = repo_path(args.focus_comparison) if args.focus_comparison is not None else None
    if pair_path:
        validate_focus_comparison(
            axial_path is not None, args.complex_field_cache_mib, args.complex_max_candidates, args.slice_step,
        )
    rim_path = repo_path(args.rim_correction) if args.rim_correction is not None else None
    if rim_path:
        validate_rim_correction(
            pair_path is not None, args.diam_model_backend, args.slice_start, args.slice_end,
        )
        if not grid and (acquisition.optics.slice_count != 1024 or acquisition.optics.image_size_px != 1024):
            raise ValueError("Rim correction requires 1024 px images and 1024 slices")
    frame_path = repo_path(args.frame_correction) if args.frame_correction is not None else None
    if frame_path:
        validate_frame_correction(
            pair_path is not None, args.phase_centroids, args.slice_start, args.slice_end,
        )
        if acquisition.optics.slice_count != 1024 or acquisition.optics.image_size_px != 1024:
            raise ValueError("Frame correction requires 1024 px images and 1024 slices")
    if axial_path and (args.depth_scorer != "complex" or calibration_path):
        raise ValueError("Axial correction requires complex depth without four-view calibration")
    if frame_path and acquisition.mode == "single_gabor":
        raise ValueError("Frame correction requires dual-camera phase retrieval")
    calibration = DiameterCalibration.load(calibration_path, slice_weights) if calibration_path else None
    calibration_hash = sha256_file(calibration_path) if calibration_path else None
    depth_checkpoint_id = portable_model_id(depth_checkpoint)
    depth_fallback_checkpoint_id = portable_model_id(depth_fallback_checkpoint)
    slice_weights_id = portable_model_id(slice_weights)

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    validate_complex_options(args.depth_scorer, args.complex_field_cache_mib, args.complex_max_candidates)
    if args.fused_radial_reductions and (not use_radial or device.type != "cuda"):
        raise ValueError("--fused-radial-reductions requires radial or complex depth on a CUDA device")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        # Refined inference sees a different tail batch on almost every frame.
        # Exhaustive convolution tuning for these one-off shapes costs more than it saves.
        torch.backends.cudnn.benchmark = not (
            args.local_refinement and "torch" in (args.model_backend, args.diam_model_backend)
        )
        # Variance estimates in the annular descriptors subtract two nearly equal moments.
        torch.backends.cuda.matmul.allow_tf32 = not use_radial
        torch.backends.cudnn.allow_tf32 = True

    setup, propagation, padlen = transfer_setup_for_padlen(acquisition, device, args.slices, args.padlen)
    image_shape = acquisition.optics.image_shape
    local_focus = None
    if grid:
        grid.check_cache(padlen, args.complex_field_cache_mib)
    if args.local_refinement:
        local_focus = LocalFocus(
            replace(propagation, slice_spacing_um=grid.spacing_um) if grid else propagation,
            acquisition.optics.wavelength_um, acquisition.optics.pixel_pitch_um,
            args.slice_block + int(use_radial), retain_fields=not args.complex_field_cache_mib, image_shape=image_shape,
        )
        if device.type == "cuda" and args.model_backend == "torch":
            args.channels_last = True

    slices = grid.planes() if grid else slice_values(setup, args)
    args.batch_size = int(args.depth_batch_size)
    radial = None
    complex_focus = None
    axial_model = None
    if use_radial:
        depth_compile_sec = 0.0
        assert local_focus is not None
        sampling = dict(
            slice_step=args.slice_step, pixel_pitch_um=acquisition.optics.pixel_pitch_um, slice_spacing_um=setup.dz_um,
        )
        if grid:
            # The ranker and its heads run entirely in training units, including pair features.
            sampling.update(pixel_pitch_um=REFERENCE_PITCH, slice_spacing_um=REFERENCE_SPACING)
        if args.depth_scorer == "complex":
            depth_model, refiner, depth_info = load_complex_checkpoint(
                depth_checkpoint, device, wavelength_um=REFERENCE_WAVELENGTH if grid else acquisition.optics.wavelength_um, **sampling,
            )
            if axial_path:
                axial_model = load_axial_checkpoint(
                    axial_path, device, depth_path=depth_checkpoint, slice_step=args.slice_step,
                    max_candidates=args.complex_max_candidates,
                )
            complex_focus = ComplexFocus(
                depth_model, local_focus, slices, refiner, depth_info["margin"],
                cache_mib=args.complex_field_cache_mib, max_candidates=args.complex_max_candidates,
            )
            radial = complex_focus
        else:
            depth_model, depth_info = load_radial_checkpoint(depth_checkpoint, device, **sampling)
            radial = RadialFocus(depth_model, local_focus, slices)
    else:
        depth_model, depth_info = load_depth_model(depth_checkpoint, device, False, args.channels_last)
        if args.mask_radius_diam_scale is not None:
            depth_info["mask_radius_diam_scale"] = float(args.mask_radius_diam_scale)
        if args.mask_min_radius_px is not None:
            depth_info["mask_min_radius_px"] = float(args.mask_min_radius_px)
        if args.mask_softness_px is not None:
            depth_info["mask_softness_px"] = float(args.mask_softness_px)
        depth_model, depth_compile_sec = optimize_model_backend(depth_model, depth_info, args, device)
    depth_fallback_model = None
    depth_fallback_info: dict[str, Any] = {
        "model_backend": "disabled",
        "inference_precision": "disabled",
    }
    depth_fallback_compile_sec = 0.0
    if args.depth_router:
        depth_fallback_model, depth_fallback_info = load_depth_model(
            depth_fallback_checkpoint, device, False, args.channels_last
        )
        depth_fallback_model, depth_fallback_compile_sec = optimize_model_backend(
            depth_fallback_model, depth_fallback_info, args, device
        )

    slice_model, slice_norm, slice_calibration_scale, slice_ckpt = load_slice_model(slice_weights, device)
    slice_model.eval()
    area_model = isinstance(slice_model, AreaDiameterNet)
    if grid and not isinstance(slice_model, PhaseAreaDiameterNet):
        raise ValueError("Scaled phase overlap requires the phase area diameter checkpoint")
    if area_model and (args.crop_size != CROP or (not grid and not math.isclose(acquisition.optics.pixel_pitch_um, slice_model.pitch_um))):
        raise ValueError("AreaDiameterNet requires 64 px crops at 10 um/px")
    training_pitch = training_pitch_um(slice_model, slice_norm)
    diameter_scale = acquisition.optics.pixel_pitch_um / training_pitch if grid or not area_model else 1.0
    phase_diameter = isinstance(slice_model, PhaseAreaDiameterNet)
    if args.phase_centroids and not phase_diameter:
        raise ValueError("--phase-centroids requires the phase diameter checkpoint")
    if phase_diameter and (complex_focus is None or calibration is not None):
        raise ValueError("Phase diameter requires complex depth without four-view calibration")
    estimator = CALIBRATION_METHOD if calibration else (slice_model.checkpoint_format if area_model else "single")
    if (calibration or area_model) and device.type == "cuda" and args.diam_model_backend == "torch":
        slice_model.to(memory_format=torch.channels_last)
    slice_model, slice_backend_info, slice_compile_sec = optimize_slice_model_backend(
        slice_model,
        backend=args.diam_model_backend,
        device=device,
        batch_size=int(args.diam_batch_size),
        crop_size=int(args.crop_size),
    )

    pair = None
    if pair_path:
        if axial_model is None or complex_focus is None or not phase_diameter or not axial_path:
            raise ValueError("Focus comparison requires axial and phase diameter models")
        ranker = PairRanker(pair_path, device, depth=depth_checkpoint, axial=axial_path, diameter=slice_weights)
        pair = PairFocus(ranker, axial_model, slice_model, slice_calibration_scale)
        complex_focus.pair = pair

    rim_model = None
    if rim_path and pair_path:
        from src.diam.rim import RimCorrection, append_rim_estimates

        rim_model = RimCorrection(rim_path, pair_path, device)

    frame_model = None
    frame_correction_sec = 0.0
    if frame_path and pair_path:
        from src.detection.frame_correction import FrameCorrection

        frame_model = FrameCorrection(frame_path, pair_path)

    def append_estimates(rows: pd.DataFrame) -> None:
        nonlocal frame_correction_sec
        if frame_model is not None:
            t0 = time.perf_counter()
            frame_model.append(rows, setup.z0_um)
            frame_correction_sec += time.perf_counter() - t0

    def predict(crops: torch.Tensor):
        estimates = predict_diameter_batch(slice_model, crops, slice_norm, slice_calibration_scale, calibration)
        return convert_diameter_pitch(estimates, diameter_scale)

    df = pd.read_csv(input_path, nrows=args.row_limit if args.row_limit > 0 else None)
    required = {"frame", "file", "seg_xc", "seg_yc", "diameter_um"}
    if pair:
        required.update(("conf", "xc", "yc", "diameter_px", "w", "h"))
    if frame_model is not None:
        required.update(("img_w", "img_h"))
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(f"{input_path} is missing required columns: {missing}")
    df = df.reset_index(drop=True)
    df["file"] = [normalized_image_name(v) for v in df["file"]]
    if "diameter_method" not in df.columns:
        raise RuntimeError(f"{input_path} is missing required router column: diameter_method")
    small_bbox = (
        df["diameter_method"].astype(str).str.contains("fallback", case=False, na=False)
        & (df["diameter_um"].astype(float) <= args.depth_router_max_diameter_um)
    ).to_numpy(bool)
    router_to_fallback = args.depth_router & small_bbox
    groups = frame_groups(df, args.frames, args.only_file)
    if not groups:
        raise RuntimeError("No frames selected")
    selected = np.concatenate([indices for _, indices in groups])

    offset = (padlen - setup.datlen) // 2
    missing_raw = sorted({Path(file_name).stem for file_name, _ in groups} - set(frame_records_by_stem))
    if missing_raw:
        raise FileNotFoundError(f"Detected MinIP frames have no matching raw holograms: {missing_raw[:10]}")
    cached = wavefront_cache.consume(acquisition, propagation.initial_transfer.device) if wavefront_cache else {}
    uncached = [
        group for group in groups if frame_records_by_stem[Path(group[0]).stem] not in cached
    ] if cached else groups
    loaded_frames = 0
    prefetcher = (
        HoloPrefetcher(
            uncached,
            acquisition,
            frame_records_by_stem,
            propagation,
            workers=args.prefetch_holo_workers,
            lookahead=args.prefetch_holo_frames,
        )
        if args.prefetch_holo_workers > 0 and uncached
        else None
    )

    roi_cropper: CudaRoiAbs2Cropper | None = None
    radial_kernels = None
    roi_kernel_compile_sec = 0.0
    # The optimized crop/profile kernels assume a square valid aperture.
    if device.type == "cuda" and image_shape[0] == image_shape[1]:
        k0 = time.perf_counter()
        if args.fused_radial_reductions:
            from src.common.cuda_radial import CudaRadialReductions

            radial_kernels = CudaRadialReductions(device)
            if complex_focus:
                complex_focus.kernels = radial_kernels
                complex_focus.model.input_kernels = radial_kernels
                complex_focus.refiner.input_kernels = radial_kernels
                if axial_model is not None:
                    axial_model.input_kernels = radial_kernels
                if phase_diameter:
                    slice_model.input_kernels = radial_kernels
        else:
            roi_cropper = CudaRoiAbs2Cropper.build(device)
        roi_kernel_compile_sec = time.perf_counter() - k0

    best_slice = np.zeros((len(df),), dtype=np.int32)
    best_score = np.full((len(df),), -np.inf, dtype=np.float32)
    coarse_slice = np.zeros_like(best_slice, dtype=np.float64 if grid else np.int32)
    refined_slice = np.zeros(len(df), dtype=np.float64)
    before_axial = np.zeros_like(refined_slice) if axial_model is not None else None
    if pair:
        rank_before_pair = np.zeros(len(df), dtype=np.int32)
        pair_evaluated = np.zeros(len(df), dtype=bool)
        pair_margin = np.zeros(len(df), dtype=np.float32)
        if pair.ranker.geometry is not None:
            rank_before_geometry = np.zeros(len(df), dtype=np.int32)
            geometry_compared = np.zeros(len(df), dtype=bool)
            geometry_margin = np.zeros(len(df), dtype=np.float64)
    coarse_score = np.full_like(best_score, -np.inf)
    if complex_focus:
        candidate_rank = np.zeros(len(df), dtype=np.uint8)
        focus_quality = np.zeros(len(df), dtype=np.float32)
    pred = np.full((len(df),), np.nan, dtype=np.float32)
    sigma = np.full((len(df),), np.nan, dtype=np.float32)
    pred_log = np.full((len(df),), np.nan, dtype=np.float32)
    sigma_log = np.full((len(df),), np.nan, dtype=np.float32)
    rim_values = np.full((len(df), 3), np.nan, dtype=np.float32) if rim_model is not None else None
    moments = np.full((len(df), 3), np.nan, dtype=np.float32) if args.phase_centroids else None
    recenter_x = df["seg_xc"].to_numpy(np.float32).copy()
    recenter_y = df["seg_yc"].to_numpy(np.float32).copy()
    recenter_area = np.zeros((len(df),), dtype=np.int32)
    recenter_method = ["not_enabled"] * len(df)

    holo_times: list[float] = []
    depth_times: list[float] = []
    slice_times: list[float] = []
    recenter_times: list[float] = []
    depth_crops_scored = 0
    slice_crops_scored = 0
    recenter_success_count = 0
    recenter_fallback_count = 0
    unique_frame_slices = 0
    final_fallback_count = 0
    csv_writer_close_sec = 0.0
    polars_rows = 0
    csv_writer_put_wait_sec = [0.0]
    csv_writer: AsyncCsvWriter | None = None

    def add_depth_columns(out: pd.DataFrame, selection: np.ndarray) -> None:
        out["slice"] = best_slice[selection]
        position = refined_slice[selection] if local_focus else best_slice[selection].astype(np.float64)
        out["depth_um"] = setup.z0_um + (position - 1.0) * setup.dz_um
        out["model_score"] = best_score[selection]
        out["depth_method"] = "focus_score_model_argmax"
        if local_focus:
            out["coarse_slice"] = coarse_slice[selection]
            out["coarse_score"] = coarse_score[selection]
            out["small_bbox_contrast"] = False if radial else small_bbox[selection]
            out["slice_refined"] = position
            out["depth_method"] = "radial_rank_local_gradient" if radial else "focus_score_radial_contrast_local_gradient"
        if complex_focus:
            out["depth_method"] = "radial_complex_scan" if complex_focus.refiner.scan else "radial_complex"
            out["depth_candidate_rank"] = candidate_rank[selection]
            out["depth_quality_score"] = focus_quality[selection]
            if before_axial is not None:
                out["depth_method"] = "radial_complex_scan_axial" if complex_focus.refiner.scan else "radial_complex_axial"
                out["slice_before_axial"] = before_axial[selection]
                out["axial_correction_um"] = (position - before_axial[selection]) * setup.dz_um
            if pair:
                out["depth_method"] = "radial_complex_pair_axial"
                out["rank_before_comparison"] = rank_before_pair[selection]
                out["focus_compared"] = pair_evaluated[selection]
                out["focus_comparison_margin"] = pair_margin[selection]
                if pair.ranker.geometry is not None:
                    out["depth_method"] = "radial_complex_pair_geometry_axial"
                    out["rank_before_geometry"] = rank_before_geometry[selection]
                    out["geometry_compared"] = geometry_compared[selection]
                    out["geometry_margin"] = geometry_margin[selection]
        out["depth_router_source"] = (
            "radial_primary" if radial else np.where(router_to_fallback[selection], "baseline_fallback", "robust_primary")
        )
        out["depth_primary_checkpoint"] = depth_checkpoint_id
        out["depth_fallback_checkpoint"] = depth_fallback_checkpoint_id
        if radial_kernels is not None:
            out["model_crop_method"] = "cuda_radial_abs2_centered_64px_valid_region_mean_padding"
        elif roi_cropper is not None:
            out["model_crop_method"] = "cuda_field_roi_abs2_centered_64px_valid_region_mean_padding"
        else:
            out["model_crop_method"] = "torch_full_intensity_centered_64px_valid_region_mean_padding"

    def add_diameter_source(out: pd.DataFrame, selection: np.ndarray) -> None:
        out["slice_diam_model"] = slice_weights_id
        out["slice_diam_input_depth"] = "depth_and_slice_fused.slice_refined" if local_focus else "depth_and_slice_fused.slice"
        if calibration or area_model:
            out["slice_diam_estimator"] = estimator
        if calibration:
            out["slice_diam_calibration_sha256"] = calibration_hash
        if moments is not None:
            local = moments[selection]
            if not np.isfinite(local).all():
                raise ValueError("Invalid phase centroid measurements")
            # These are the origins used by crop_start_xy_tensors before any recentering.
            origin = np.rint(out[["seg_xc", "seg_yc"]].to_numpy(np.float64) - CROP / 2)
            out[["phase_x_px", "phase_y_px"]] = origin + local[:, :2]
            out["phase_mask_softness"] = local[:, 2]

    def output_tables(selection: np.ndarray) -> dict[str, pd.DataFrame]:
        # All predictions are stored at their input row indices. Gather them once
        # per output chunk, in the original order of rows within each frame.
        nonlocal final_fallback_count
        tables = {}
        depth = df.loc[selection].reset_index(drop=True)
        add_depth_columns(depth, selection)
        if not args.final_only:
            tables["depth"] = depth
        measured = depth if args.final_only else depth.copy()
        measured["slice_diam_pred_um"] = pred[selection]
        measured["slice_diam_sigma_um"] = sigma[selection]
        measured["slice_diam_pred_log"] = pred_log[selection]
        measured["slice_diam_sigma_log"] = sigma_log[selection]
        add_diameter_source(measured, selection)
        if args.recenter_on_slice:
            measured = add_recenter_columns(
                measured, selection, recenter_x, recenter_y, recenter_method, recenter_area,
            )
        if not args.final_only:
            tables["slice"] = measured
        if final_output is not None:
            final, count = add_hybrid_columns(
                measured,
                ratio_threshold=args.hybrid_ratio_threshold,
                min_bbox_side_um=args.hybrid_min_bbox_side_um,
                pixel_pitch_um=acquisition.optics.pixel_pitch_um,
                reconstruction_start_um=acquisition.optics.reconstruction_start_um,
                slice_spacing_um=acquisition.optics.slice_spacing_um,
                enabled=args.diameter_underprediction_fallback,
            )
            final_fallback_count += count
            if rim_values is not None:
                append_rim_estimates(final, rim_values[selection], setup.z0_um, grid=grid)
            append_estimates(final)
            tables["final"] = final
        return tables

    writer_paths = {} if args.final_only else {"depth": depth_output, "slice": slice_output}
    if final_output is not None:
        writer_paths["final"] = final_output
    if args.stream_csv_writes:
        csv_writer = AsyncCsvWriter(
            writer_paths, max_queue=args.stream_write_queue_size, particle_csv_backend=args.particle_csv_backend,
        )
    chunk_frames = max(1, args.stream_write_chunk_frames)
    chunk_start = chunk_stop = 0

    started = time.perf_counter()

    print(
        json.dumps(
            {
                "event": "start",
                "frames": len(groups),
                "rows": int(sum(len(indices) for _, indices in groups)),
                "slices": len(slices),
                "device": str(device),
                "depth_checkpoint": str(depth_checkpoint),
                "slice_weights": str(slice_weights),
                "depth_batch_size": int(args.depth_batch_size),
                "slice_block": int(args.slice_block),
                "padlen": int(padlen),
                "slice_diam_frame_batch": bool(args.slice_diam_frame_batch),
                "depth_buffer_reuse": bool(args.depth_buffer_reuse),
                "depth_inplace_propagation": bool(args.depth_inplace_propagation),
                "diam_batch_size": int(args.diam_batch_size),
                "depth_backend": str(depth_info.get("model_backend", args.model_backend)),
                "depth_precision": str(depth_info.get("inference_precision", "fp32")),
                "depth_compile_sec": round(float(depth_compile_sec), 4),
                "diam_backend": str(slice_backend_info["model_backend"]),
                "diam_precision": str(slice_backend_info["inference_precision"]),
                "diam_compile_sec": round(float(slice_compile_sec), 4),
                "roi_kernel_compile_sec": round(float(roi_kernel_compile_sec), 4),
                "stream_csv_writes": bool(args.stream_csv_writes),
                "stream_write_chunk_frames": int(args.stream_write_chunk_frames),
                "prefetch_holo_workers": int(args.prefetch_holo_workers),
                "prefetch_holo_frames": int(args.prefetch_holo_frames),
                "recenter_on_slice": bool(args.recenter_on_slice),
                "final_output": str(final_output) if final_output is not None else None,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    padded_reuse = (
        torch.empty((padlen, padlen), device=device, dtype=torch.complex64)
        if args.depth_buffer_reuse
        else None
    )

    graph_stats: list[dict[str, Any]] = []

    def make_scorer(model: Any, info: dict[str, Any]) -> CudaGraphScorer:
        if args.depth_input_reuse and info.get("model_backend") == "tensorrt":
            score = FrameTensorRTScore(
                model, info, args.depth_batch_size, acquisition.optics.pixel_pitch_um,
                amp=args.amp, channels_last=args.channels_last,
            )
        else:
            def score(crops, diam):
                return run_model_batches(
                    model, crops, diam, info, args.depth_batch_size, args.amp,
                    args.channels_last, acquisition.optics.pixel_pitch_um,
                )
        return CudaGraphScorer(score, enabled=bool(args.depth_cuda_graphs and len(slices) >= 2 * args.slice_block))

    reuse_depth_crops = bool(
        not local_focus and args.reuse_depth_crops and args.slice_diam_frame_batch and not args.recenter_on_slice
    )
    with torch.inference_mode(), ReconstructionIFFT(
        padlen, device, enabled=args.fuse_ifft_normalization,
    ) as reconstruction_ifft:
        field_cache = complex_focus.cache if complex_focus else None
        scale_central = field_cache is not None and radial_kernels is not None and not reconstruction_ifft.active
        # One optical setup per run. The complex cache supplies the final diameter crops,
        # so this path has no second pass that needs the unmodified starting spectrum.
        compact_steps = scale_central and args.depth_inplace_propagation
        depth_steps: dict[int, tuple[torch.Tensor, bool]] = {}
        # Each full step and the possibly fractional last step use the physical angular
        # spectrum. A fractional power of a wrapped complex transfer would alias the phase.
        scaled_steps = {}
        if grid:
            phase = local_phase(acquisition.optics.wavelength_um, acquisition.optics.pixel_pitch_um, device, side=padlen)
            for gap in {b - a for a, b in zip(slices, slices[1:])}:
                scaled_steps[gap] = torch.exp(1j * (gap * grid.spacing_um) * phase)
            del phase
        for frame_i, (file_name, indices) in enumerate(groups, start=1):
            rows = df.loc[indices].reset_index(drop=True)
            frame_route_to_fallback = torch.from_numpy(router_to_fallback[indices]).to(device=device)
            nrows = len(rows)
            # Only the copy consumed by the models uses reference lengths. Detector
            # positions and widths are already pixel coordinates. CSV rows stay physical.
            model_rows = rows.assign(diameter_um=rows["diameter_um"] / grid.xy) if grid else rows
            diam_frame = torch.from_numpy(model_rows["diameter_um"].to_numpy(np.float32)).to(device=device)
            if roi_cropper is not None or radial_kernels is not None:
                x0, y0 = crop_start_xy_tensors(rows, args.crop_size, device)
                x_idx = y_idx = valid = None
            else:
                x_idx, y_idx, valid = crop_start_tensors(rows, args.crop_size, image_shape, device)
                x0 = y0 = None
            if local_focus:
                if x0 is None:
                    x0, y0 = crop_start_xy_tensors(rows, args.crop_size, device)
                if radial:
                    radial.begin_frame(x0, y0, model_rows)
                else:
                    local_focus.begin_frame(x0, y0, torch.from_numpy(small_bbox[indices]).to(device))

            h0 = time.perf_counter()
            record = frame_records_by_stem[Path(file_name).stem]
            d_holo = cached.get(record)
            if d_holo is None:
                if prefetcher is None:
                    primary_np, secondary_np = load_frame_arrays(acquisition, record, propagation)
                else:
                    primary_np, secondary_np = prefetcher.get(loaded_frames)
                loaded_frames += 1
                d_holo = compute_holo_from_arrays(primary_np, secondary_np, acquisition, propagation, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            holo_times.append(time.perf_counter() - h0)

            padded = (
                padded_reuse
                if padded_reuse is not None
                else torch.empty((padlen, padlen), device=device, dtype=torch.complex64)
            )
            padded.fill_(d_holo.mean())
            padded[offset : offset + setup.datlen, offset : offset + setup.datlen] = d_holo
            base_freq = fft2(padded, args.fft_backend) * setup.d_tf_unshifted

            freq = base_freq.clone() if args.depth_inplace_propagation and not compact_steps else base_freq
            if slices[0] > 1:
                initial_transfer = setup.d_slice_unshifted ** int(slices[0] - 1)
                if args.depth_inplace_propagation:
                    freq.mul_(initial_transfer)
                else:
                    freq = freq * initial_transfer
            current_slice = int(slices[0])
            frame_best_slice = torch.full((nrows,), int(slices[0]), device=device, dtype=torch.int32)
            frame_best_score = torch.full((nrows,), -torch.inf, device=device, dtype=torch.float32)
            frame_best_crops = None
            step_cache: dict[int, torch.Tensor] = {}
            has_fallback = args.depth_router and bool(frame_route_to_fallback.any().item())

            d0 = time.perf_counter()
            primary_scorer = None if radial else make_scorer(depth_model, depth_info)
            fallback_scorer = make_scorer(depth_fallback_model, depth_fallback_info) if has_fallback else None
            block_crops: list[torch.Tensor] = []
            block_slices: list[int] = []
            block_count = 0
            reuse_depth_buffers = bool(args.depth_buffer_reuse and roi_cropper is not None)
            depth_crop_buffer = None
            depth_diam_buffer = None
            profile_buffer = None
            if radial_kernels is not None:
                profile_buffer = torch.empty((args.slice_block, nrows, PROFILE_SIZE), device=device, dtype=torch.float32)
            if reuse_depth_buffers:
                depth_crop_buffer = torch.empty(
                    (args.slice_block, nrows, args.crop_size, args.crop_size),
                    device=device,
                    dtype=torch.float32,
                )
                depth_diam_buffer = diam_frame.repeat(args.slice_block)

            def score_depth_block() -> None:
                nonlocal block_count, depth_crops_scored, frame_best_crops
                if profile_buffer is not None:
                    if block_count:
                        assert radial is not None
                        radial.score_profiles(profile_buffer[:block_count])
                        depth_crops_scored += block_count * nrows
                        block_count = 0
                    return
                count = block_count if reuse_depth_buffers else len(block_crops)
                if count <= 0:
                    return
                if reuse_depth_buffers:
                    if depth_crop_buffer is None or depth_diam_buffer is None:
                        raise RuntimeError("Depth reuse buffers were not initialized")
                    crops = depth_crop_buffer[:count].reshape(-1, args.crop_size, args.crop_size)
                    diam = depth_diam_buffer[: count * nrows]
                else:
                    crops = torch.cat(block_crops, dim=0)
                    diam = diam_frame.repeat(count)
                if radial:
                    radial.score_block(crops.view(count, nrows, CROP, CROP))
                    depth_crops_scored += count * nrows
                    block_crops.clear()
                    block_slices.clear()
                    block_count = 0
                    return
                assert primary_scorer is not None
                scores = primary_scorer(crops, diam).view(count, nrows)
                if has_fallback:
                    if depth_fallback_model is None:
                        raise RuntimeError("Depth fallback rows were selected while the fallback model is disabled")
                    fallback_crops = crops.view(
                        count, nrows, args.crop_size, args.crop_size
                    )[:, frame_route_to_fallback].reshape(-1, args.crop_size, args.crop_size)
                    fallback_diam = diam_frame[frame_route_to_fallback].repeat(count)
                    assert fallback_scorer is not None
                    fallback_scores = fallback_scorer(fallback_crops, fallback_diam).view(count, -1)
                    scores[:, frame_route_to_fallback] = fallback_scores
                if local_focus:
                    values, arg = local_focus.select(crops, scores, frame_best_score)
                else:
                    values, arg = scores.max(dim=0)
                improve = values > frame_best_score
                slice_tensor = torch.tensor(block_slices, device=device, dtype=torch.int32)
                candidate_slices = slice_tensor[arg]
                if reuse_depth_crops:
                    frame_best_crops = retain_winning_crops(
                        crops.view(count, nrows, args.crop_size, args.crop_size), arg, improve, frame_best_crops,
                    )
                frame_best_slice.copy_(torch.where(improve, candidate_slices, frame_best_slice))
                frame_best_score.copy_(torch.where(improve, values, frame_best_score))
                depth_crops_scored += int(crops.shape[0])
                block_crops.clear()
                block_slices.clear()
                block_count = 0

            def collect_depth_crop(field: torch.Tensor, zi: int) -> None:
                nonlocal block_count
                profile_offset = offset
                if field_cache is not None:
                    cached = field_cache.store(field, normalized=not scale_central)
                    if radial_kernels is not None:
                        field, profile_offset = cached, field_cache.margin
                elif local_focus:
                    # The fused inverse plan owns and reuses its output buffer.
                    local_focus.fields[block_count + int(use_radial)].copy_(field)
                if radial_kernels is not None:
                    assert profile_buffer is not None and x0 is not None and y0 is not None
                    radial_kernels.profiles(
                        field.contiguous(), x0, y0, setup.datlen, profile_offset, profile_buffer[block_count]
                    )
                    block_count += 1
                    if block_count == args.slice_block:
                        score_depth_block()
                    return
                if roi_cropper is not None:
                    if x0 is None or y0 is None:
                        raise RuntimeError("CUDA crop coordinates missing")
                    if not field.is_contiguous():
                        field = field.contiguous()
                    if reuse_depth_buffers:
                        if depth_crop_buffer is None:
                            raise RuntimeError("Depth crop buffer was not initialized")
                        crop_out = depth_crop_buffer[block_count]
                    else:
                        crop_out = torch.empty(
                            (nrows, args.crop_size, args.crop_size), device=device, dtype=torch.float32
                        )
                    roi_cropper.crop_abs2_meanpad(field, x0, y0, crop_out, setup.datlen, offset)
                    if not reuse_depth_buffers:
                        block_crops.append(crop_out)
                else:
                    if x_idx is None or y_idx is None or valid is None:
                        raise RuntimeError("Torch crop coordinates missing")
                    intensity = (field.real.square() + field.imag.square()).clamp_(0.0, 1.0)
                    central = intensity[offset : offset + setup.datlen, offset : offset + setup.datlen]
                    block_crops.append(centered_crops_with_mean_padding(central, x_idx, y_idx, valid))
                block_slices.append(int(zi))
                block_count += 1
                if block_count >= args.slice_block:
                    score_depth_block()

            for zi in slices:
                gap = zi - current_slice
                if gap > 0:
                    if grid:
                        if args.depth_inplace_propagation:
                            freq.mul_(scaled_steps[gap])
                        else:
                            freq = freq * scaled_steps[gap]
                    elif compact_steps and radial_kernels is not None:
                        radial_kernels.propagate(freq, setup.d_slice_unshifted, gap, depth_steps)
                    else:
                        step_transfer = step_cache.get(gap)
                        if step_transfer is None:
                            step_transfer = setup.d_slice_unshifted ** gap
                            step_cache[gap] = step_transfer
                        if args.depth_inplace_propagation:
                            freq.mul_(step_transfer)
                        else:
                            freq = freq * step_transfer
                    current_slice = zi
                # Only the cropped central field is consumed on this path.
                collect_depth_crop(
                    torch.fft.ifft2(freq, norm="forward") if scale_central else reconstruction_ifft(freq), int(zi)
                )

            score_depth_block()

            if radial:
                frame_best_slice, frame_best_score = radial.finish()
            if local_focus:
                if complex_focus:
                    # Keep spectra local to this frame and reuse exactly the same FFT batches after correction.
                    spectra = (
                        complex_focus.winning_spectra()
                        if axial_model is not None and radial_kernels is not None else None
                    )
                    positions, frame_best_crops = complex_focus.refocus(
                        frame_best_slice, include_phase=phase_diameter or axial_model is not None, spectra=spectra,
                    )
                    if axial_model is not None:
                        features = axial_features(
                            positions, frame_best_slice, frame_best_score, local_focus.raw_score, diam_frame,
                        )
                        dz = axial_model.predict(frame_best_crops, features)
                        before_axial[indices] = positions.cpu().numpy()
                        positions, frame_best_crops = complex_focus.refocus(
                            frame_best_slice, include_phase=phase_diameter, shift_slices=dz / (REFERENCE_SPACING if grid else setup.dz_um), spectra=spectra,
                        )
                    del spectra
                    candidate_rank[indices] = complex_focus.picked.cpu().numpy() + 1
                    focus_quality[indices] = complex_focus.quality.cpu().numpy()
                    if pair:
                        rank_before_pair[indices] = pair.original.cpu().numpy() + 1
                        pair_evaluated[indices] = pair.eligible.cpu().numpy()
                        pair_margin[indices] = pair.margin.cpu().numpy()
                        if pair.review is not None:
                            rank_before_geometry[indices] = pair.review.previous_rank
                            geometry_compared[indices] = pair.review.compared
                            geometry_margin[indices] = pair.review.margin
                else:
                    positions, frame_best_crops = local_focus.refine(
                        frame_best_slice, slices[0], slices[-1],
                        reduction=radial_kernels.sharpness if radial_kernels is not None else None,
                    )
                coarse_slice[indices] = frame_best_slice.cpu().numpy()
                coarse_score[indices] = frame_best_score.cpu().numpy()
                refined_slice[indices] = positions.cpu().numpy()
                if grid:
                    # Re-anchor the one-based indices at the original first plane. All
                    # downstream output routines use the acquisition spacing and origin.
                    coarse_slice[indices] = grid.acquisition_slices(coarse_slice[indices])
                    refined_slice[indices] = grid.acquisition_slices(refined_slice[indices])
                    before_axial[indices] = grid.acquisition_slices(before_axial[indices])
                    frame_best_slice = torch.from_numpy(np.rint(refined_slice[indices]).astype(np.int32))
                else:
                    frame_best_slice = positions.round().int()
                frame_best_score = local_focus.raw_score

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            depth_times.append(time.perf_counter() - d0)
            if primary_scorer is not None:
                graph_stats.append(primary_scorer.stats())
            if fallback_scorer is not None:
                graph_stats.append(fallback_scorer.stats())

            frame_best_slice_np = frame_best_slice.cpu().numpy().astype(np.int32)
            frame_best_score_np = frame_best_score.cpu().numpy().astype(np.float32)
            best_slice[indices] = frame_best_slice_np
            best_score[indices] = frame_best_score_np
            frame_recenter_crops: list[torch.Tensor] = []
            frame_recenter_indices: list[np.ndarray] = []
            frame_recenter_x0: list[np.ndarray] = []
            frame_recenter_y0: list[np.ndarray] = []
            frame_recenter_x1: list[np.ndarray] = []
            frame_recenter_y1: list[np.ndarray] = []
            frame_recenter_x2: list[np.ndarray] = []
            frame_recenter_y2: list[np.ndarray] = []
            frame_recenter_xc: list[np.ndarray] = []
            frame_recenter_yc: list[np.ndarray] = []
            frame_diam_crops: list[torch.Tensor] = []
            frame_diam_indices: list[np.ndarray] = []
            frame_recenter_elapsed = 0.0

            def collect_recenter(crops, local_indices, sub):
                sub_x = sub["seg_xc"].to_numpy(np.float64)
                sub_y = sub["seg_yc"].to_numpy(np.float64)
                frame_recenter_crops.append(crops.detach())
                frame_recenter_indices.append(local_indices.copy())
                frame_recenter_x0.append(np.rint(sub_x - args.crop_size / 2))
                frame_recenter_y0.append(np.rint(sub_y - args.crop_size / 2))
                frame_recenter_x1.append(sub["x1"].to_numpy(np.float64))
                frame_recenter_y1.append(sub["y1"].to_numpy(np.float64))
                frame_recenter_x2.append(sub["x2"].to_numpy(np.float64))
                frame_recenter_y2.append(sub["y2"].to_numpy(np.float64))
                frame_recenter_xc.append(sub_x)
                frame_recenter_yc.append(sub_y)

            s0 = time.perf_counter()
            if frame_best_crops is not None:
                if args.recenter_on_slice:
                    # Recentring always operates on unquantized intensity.
                    collect_recenter(frame_best_crops[:, 0] if phase_diameter else frame_best_crops, indices, rows)
                # Match the original order: increasing selected depth, then row
                # order within that depth. Diameter engine batches stay identical.
                order = np.argsort(frame_best_slice_np, kind="stable")
                frame_diam_crops = [frame_best_crops[torch.as_tensor(order, device=device)]]
                frame_diam_indices = [indices[order]]
                slice_crops_scored += nrows
                unique_frame_slices += len(np.unique(frame_best_slice_np))
                diameter_slices = []
            else:
                freq = base_freq.clone() if args.depth_inplace_propagation else base_freq
                current_slice = 1
                step_cache.clear()
                diameter_slices = sorted(np.unique(frame_best_slice_np).astype(np.int32).tolist())
            for slice_int in diameter_slices:
                gap = int(slice_int - current_slice)
                if gap > 0:
                    step_transfer = step_cache.get(gap)
                    if step_transfer is None:
                        step_transfer = setup.d_slice_unshifted ** gap
                        step_cache[gap] = step_transfer
                    if args.depth_inplace_propagation:
                        freq.mul_(step_transfer)
                    else:
                        freq = freq * step_transfer
                    current_slice = int(slice_int)

                mask = frame_best_slice_np == int(slice_int)
                local_positions = np.flatnonzero(mask)
                local_indices = indices[local_positions]
                sub = df.loc[local_indices]
                field = reconstruction_ifft(freq)
                if not field.is_contiguous():
                    field = field.contiguous()
                if roi_cropper is not None:
                    x0_t, y0_t = crop_start_xy_tensors(sub, args.crop_size, device)
                    crops = torch.empty((len(local_indices), args.crop_size, args.crop_size), device=device, dtype=torch.float32)
                    roi_cropper.crop_abs2_meanpad(field, x0_t, y0_t, crops, setup.datlen, offset)
                else:
                    intensity = (field.real.square() + field.imag.square()).clamp(0.0, 1.0)
                    central = intensity[offset : offset + setup.datlen, offset : offset + setup.datlen]
                    x_idx_s, y_idx_s, valid_s = crop_start_tensors(sub, args.crop_size, image_shape, device)
                    crops = centered_crops_with_mean_padding(central, x_idx_s, y_idx_s, valid_s)

                if args.recenter_on_slice:
                    collect_recenter(crops, local_indices, sub)

                if args.slice_diam_frame_batch:
                    frame_diam_crops.append(crops)
                    frame_diam_indices.append(local_indices.copy())
                else:
                    for start in range(0, len(local_indices), args.diam_batch_size):
                        end = min(start + args.diam_batch_size, len(local_indices))
                        p_um, s_um, p_log, s_log = predict(crops[start:end])
                        pred[local_indices[start:end]] = p_um.astype(np.float32)
                        sigma[local_indices[start:end]] = s_um.astype(np.float32)
                        pred_log[local_indices[start:end]] = p_log.astype(np.float32)
                        sigma_log[local_indices[start:end]] = s_log.astype(np.float32)
                unique_frame_slices += 1
                slice_crops_scored += int(len(local_indices))

            if args.slice_diam_frame_batch and frame_diam_crops:
                all_diam_crops = torch.cat(frame_diam_crops, dim=0)
                all_diam_indices = np.concatenate(frame_diam_indices)
                for start in range(0, len(all_diam_indices), args.diam_batch_size):
                    end = min(start + args.diam_batch_size, len(all_diam_indices))
                    target_indices = all_diam_indices[start:end]
                    if moments is None and rim_values is None:
                        p_um, s_um, p_log, s_log = predict(all_diam_crops[start:end])
                    else:
                        shape = (end - start, 3)
                        batch_moments = np.empty(shape, dtype=np.float32) if moments is not None else None
                        batch_rim = np.empty(shape, dtype=np.float32) if rim_values is not None else None
                        p_um, s_um, p_log, s_log = predict_diameter_batch(
                            slice_model, all_diam_crops[start:end], slice_norm, slice_calibration_scale,
                            phase_moments=batch_moments, rim_model=rim_model, rim_output=batch_rim,
                        )
                        if grid:
                            p_um, s_um, p_log, s_log = convert_diameter_pitch((p_um, s_um, p_log, s_log), diameter_scale)
                        if moments is not None:
                            moments[target_indices] = batch_moments
                        if rim_values is not None:
                            rim_values[target_indices] = batch_rim
                    pred[target_indices] = p_um.astype(np.float32)
                    sigma[target_indices] = s_um.astype(np.float32)
                    pred_log[target_indices] = p_log.astype(np.float32)
                    sigma_log[target_indices] = s_log.astype(np.float32)

            if args.recenter_on_slice and frame_recenter_crops:
                r0 = time.perf_counter()
                crop_np = torch.cat(frame_recenter_crops, dim=0).cpu().numpy()
                rec_indices = np.concatenate(frame_recenter_indices)
                x0_np = np.concatenate(frame_recenter_x0)
                y0_np = np.concatenate(frame_recenter_y0)
                x1_np = np.concatenate(frame_recenter_x1)
                y1_np = np.concatenate(frame_recenter_y1)
                x2_np = np.concatenate(frame_recenter_x2)
                y2_np = np.concatenate(frame_recenter_y2)
                sub_x = np.concatenate(frame_recenter_xc)
                sub_y = np.concatenate(frame_recenter_yc)
                for j, global_idx in enumerate(rec_indices):
                    lx, ly, method, area = recenter_particle_on_crop(
                        crop_np[j],
                        x1_np[j] - x0_np[j],
                        y1_np[j] - y0_np[j],
                        x2_np[j] - x0_np[j],
                        y2_np[j] - y0_np[j],
                        sub_x[j] - x0_np[j],
                        sub_y[j] - y0_np[j],
                    )
                    recenter_x[global_idx] = np.float32(lx + x0_np[j])
                    recenter_y[global_idx] = np.float32(ly + y0_np[j])
                    recenter_method[global_idx] = method
                    recenter_area[global_idx] = int(area)
                    if method == "reconstructed_contrast_area_f70_bg90_component":
                        recenter_success_count += 1
                    else:
                        recenter_fallback_count += 1
                frame_recenter_elapsed = time.perf_counter() - r0
                recenter_times.append(frame_recenter_elapsed)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            slice_times.append(time.perf_counter() - s0)

            if csv_writer is not None:
                # selected concatenates these exact groups. A frame must never
                # straddle two writes, including the final partial chunk.
                chunk_stop += nrows
                if frame_i % chunk_frames == 0 or frame_i == len(groups):
                    tables = output_tables(selected[chunk_start:chunk_stop])
                    q0 = time.perf_counter()
                    csv_writer.write(tables)
                    csv_writer_put_wait_sec[0] += time.perf_counter() - q0
                    del tables
                    chunk_start = chunk_stop

    if prefetcher is not None:
        prefetcher.close()

    if csv_writer is not None:
        csv_writer_close_sec = csv_writer.close()
        polars_rows = csv_writer.polars_rows
    else:
        for name, table in output_tables(selected).items():
            path = writer_paths[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "final" and args.particle_csv_backend == "polars":
                from src.detection.particle_csv import write_particle_csv

                with path.open("w", encoding="utf-8", newline="") as output:
                    polars_rows = write_particle_csv(table, output, header=True)
            else:
                table.to_csv(path, index=False)

    elapsed = time.perf_counter() - started
    metrics = {
        "method": "fused_depth_model_and_slice_diameter_same_frame_holo",
        "input": str(input_path),
        "intermediate_csv_written": not args.final_only,
        "depth_output": None if args.final_only else str(depth_output),
        "slice_output": None if args.final_only else str(slice_output),
        "final_output": str(final_output) if final_output is not None else None,
        "acquisition": acquisition.name,
        "acquisition_config": str(acquisition.source_path),
        "holography_mode": acquisition.mode,
        "model_domain_warning": model_domain_warning(acquisition.mode, args.scale_phase_overlap),
        "depth_checkpoint": depth_checkpoint_id,
        "depth_fallback_checkpoint": depth_fallback_checkpoint_id,
        "depth_router_enabled": bool(args.depth_router),
        "depth_router_rule": f"diameter_method contains fallback and diameter_um <= {args.depth_router_max_diameter_um:g}",
        "depth_router_primary_count": int((~router_to_fallback[selected]).sum()),
        "depth_router_fallback_count": int(router_to_fallback[selected].sum()),
        "slice_weights": slice_weights_id,
        "device": str(device),
        "rows": int(len(df)),
        "processed_rows": int(sum(len(indices) for _, indices in groups)),
        "frames": int(len(groups)),
        "slices": int(len(slices)),
        "slice_start": int(slices[0]),
        "slice_end": acquisition.optics.slice_count if grid else int(slices[-1]),
        "phase_scaling": grid.summary() if grid else None,
        "slice_step": int(args.slice_step),
        "local_refinement": bool(local_focus),
        "depth_scorer": args.depth_scorer,
        "small_bbox_contrast_count": int(small_bbox[selected].sum()) if local_focus and not radial else 0,
        "local_planes_per_particle": 2 * RADIUS + 1 if local_focus and not complex_focus else 0,
        "complex_field_cache_mib": args.complex_field_cache_mib,
        "complex_field_cache_bytes": field_cache.fields.nbytes if field_cache is not None else 0,
        "complex_scale_central": scale_central,
        "complex_max_candidates": args.complex_max_candidates if complex_focus else 0,
        "complex_candidates_scored": complex_focus.evaluated if complex_focus else 0,
        "complex_candidates_switched": int((candidate_rank[selected] > 1).sum()) if complex_focus else 0,
        "complex_scan_planes_per_candidate": 5 if complex_focus and complex_focus.refiner.scan else 0,
        "focus_comparison_checkpoint": portable_model_id(pair_path) if pair_path else None,
        "focus_comparison_sha256": sha256_file(pair_path) if pair_path else None,
        "focus_comparison_crops": pair.evaluated if pair else 0,
        "focus_geometry_reviews": (
            int(geometry_compared[selected].sum()) if pair and pair.ranker.geometry is not None else 0
        ),
        "focus_geometry_switches": (
            int((candidate_rank[selected] != rank_before_geometry[selected]).sum())
            if pair and pair.ranker.geometry is not None else 0
        ),
        "focus_comparison_switches": int((candidate_rank[selected] != rank_before_pair[selected]).sum()) if pair else 0,
        "axial_correction_checkpoint": portable_model_id(axial_path) if axial_path else None,
        "axial_correction_sha256": sha256_file(axial_path) if axial_path else None,
        "diameter_estimator": estimator,
        "diameter_calibration_sha256": calibration_hash,
        "crop_size": int(args.crop_size),
        "phase_retrieval_iterations": acquisition.effective_phase_retrieval_iterations,
        "z0_um": float(setup.z0_um),
        "dz_um": float(setup.dz_um),
        "pixel_pitch_um": float(acquisition.optics.pixel_pitch_um),
        "depth_batch_size": int(args.depth_batch_size),
        "slice_block": int(args.slice_block),
        "padlen": int(padlen),
        "padding_offset": int(offset),
        "slice_diam_frame_batch": bool(args.slice_diam_frame_batch),
        "depth_buffer_reuse": bool(args.depth_buffer_reuse),
        "depth_inplace_propagation": bool(args.depth_inplace_propagation),
        "depth_cuda_graphs": bool(args.depth_cuda_graphs),
        "reuse_depth_crops_requested": bool(args.reuse_depth_crops),
        "reuse_depth_crops": reuse_depth_crops,
        "depth_input_reuse_requested": bool(args.depth_input_reuse),
        "depth_input_reuse": bool(args.depth_input_reuse and depth_info.get("model_backend") == "tensorrt"),
        "fuse_ifft_normalization_requested": bool(args.fuse_ifft_normalization),
        "fuse_ifft_normalization": reconstruction_ifft.active,
        "ifft_plan_setup_sec": reconstruction_ifft.setup_sec,
        "ifft_normalization_fallback": reconstruction_ifft.fallback_reason,
        "depth_cuda_graph_captures": sum(item["captures"] for item in graph_stats),
        "depth_cuda_graph_replays": sum(item["replays"] for item in graph_stats),
        "depth_cuda_graph_capture_sec": sum(item["capture_sec"] for item in graph_stats),
        "depth_cuda_graph_fallbacks": sum(item["fallback_reason"] is not None for item in graph_stats),
        "diam_batch_size": int(args.diam_batch_size),
        "roi_crop_backend": "cuda" if roi_cropper is not None or radial_kernels is not None else "torch",
        "fused_radial_reductions": radial_kernels is not None,
        "fused_input_rows": radial_kernels.input_rows if radial_kernels is not None else {},
        "fused_wave_rows": radial_kernels.wave_rows if radial_kernels is not None else {},
        "cached_crop_rows": radial_kernels.cached_rows if radial_kernels is not None else {},
        "fused_aperture_rows": radial_kernels.aperture_rows if radial_kernels is not None else 0,
        "fused_context_rows": radial_kernels.context_rows if radial_kernels is not None else 0,
        "fused_peak_rows": radial_kernels.peak_rows if radial_kernels is not None else 0,
        "fused_shift_rows": radial_kernels.shift_rows if radial_kernels is not None else 0,
        "quadrant_depth_steps": radial_kernels.quadrant_steps if radial_kernels is not None else 0,
        "shared_fft_rows": complex_focus.shared_fft_rows if complex_focus else 0,
        "depth_model_backend": str(depth_info.get("model_backend", args.model_backend)),
        "depth_inference_precision": str(depth_info.get("inference_precision", "fp32")),
        "depth_model_compile_sec": float(depth_compile_sec),
        "depth_fallback_model_backend": str(depth_fallback_info.get("model_backend", args.model_backend)),
        "depth_fallback_inference_precision": str(depth_fallback_info.get("inference_precision", "fp32")),
        "depth_fallback_model_compile_sec": float(depth_fallback_compile_sec),
        "slice_model_backend": str(slice_backend_info["model_backend"]),
        "slice_inference_precision": str(slice_backend_info["inference_precision"]),
        "slice_model_compile_sec": float(slice_compile_sec),
        "slice_trt_optimization_level": slice_backend_info.get("trt_optimization_level"),
        "slice_trt_dynamic_max_batch": slice_backend_info["trt_dynamic_max_batch"],
        "roi_kernel_compile_sec": float(roi_kernel_compile_sec),
        "fft_backend": str(args.fft_backend),
        "stream_csv_writes": bool(args.stream_csv_writes),
        "stream_write_chunk_frames": int(args.stream_write_chunk_frames),
        "stream_write_queue_size": int(args.stream_write_queue_size),
        "particle_csv_backend": args.particle_csv_backend,
        "particle_csv_polars_rows": polars_rows,
        "csv_writer_close_sec": float(csv_writer_close_sec),
        "csv_writer_put_wait_sec": float(csv_writer_put_wait_sec[0]),
        "prefetch_holo_workers": int(args.prefetch_holo_workers),
        "prefetch_holo_frames": int(args.prefetch_holo_frames),
        "recenter_on_slice": bool(args.recenter_on_slice),
        "recenter_success_count": int(recenter_success_count),
        "recenter_fallback_count": int(recenter_fallback_count),
        "recenter_elapsed_sec": float(sum(recenter_times)),
        "mean_recenter_sec_per_unique_frame_slice": float(np.mean(recenter_times)) if recenter_times else None,
        "depth_model": depth_info,
        "slice_checkpoint_epoch": int(slice_ckpt.get("epoch", -1)),
        "slice_model_norm": slice_norm,
        "slice_calibration_scale": float(slice_calibration_scale),
        "diameter_training_pixel_pitch_um": training_pitch,
        "diameter_pitch_scale": diameter_scale,
        "depth_crops_scored": int(depth_crops_scored),
        "slice_crops_scored": int(slice_crops_scored),
        "unique_frame_slices": int(unique_frame_slices),
        "elapsed_sec": float(elapsed),
        "mean_holo_sec_per_frame": float(np.mean(holo_times)) if holo_times else None,
        "wavefront_cache_hits": len(groups) - loaded_frames,
        "phase_centroids": args.phase_centroids,
        "rim_correction_checkpoint": portable_model_id(rim_path) if rim_path else None,
        "rim_correction_sha256": sha256_file(rim_path) if rim_path else None,
        "frame_correction_checkpoint": portable_model_id(frame_path) if frame_path else None,
        "frame_correction_sha256": sha256_file(frame_path) if frame_path else None,
        "frame_correction_sec": frame_correction_sec,
        "mean_depth_sec_per_frame": float(np.mean(depth_times)) if depth_times else None,
        "mean_slice_infer_sec_per_frame": float(np.mean(slice_times)) if slice_times else None,
        "depth_crops_per_sec": float(depth_crops_scored / sum(depth_times)) if sum(depth_times) > 0 else None,
        "slice_crops_per_sec_including_holo": float(slice_crops_scored / (sum(slice_times) + sum(holo_times)))
        if sum(slice_times) + sum(holo_times) > 0
        else None,
    }
    write_json(metrics_output, metrics)
    if final_output is not None and hybrid_metrics_output is not None:
        write_json(
            hybrid_metrics_output,
            {
                "input": None if args.final_only else str(slice_output),
                "output": str(final_output),
                "rows": int(len(df)),
                "ratio_threshold": float(args.hybrid_ratio_threshold),
                "min_bbox_side_um": float(args.hybrid_min_bbox_side_um),
                "enabled": bool(args.diameter_underprediction_fallback),
                "fallback_count": int(final_fallback_count),
                "fallback_fraction": float(final_fallback_count / max(1, len(df))),
                "computed_in": "depth_and_slice_fused.py",
                "stream_csv_writes": bool(args.stream_csv_writes),
            },
        )
    print(json.dumps({"event": "done", **metrics}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
