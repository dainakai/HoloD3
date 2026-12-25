"""Reconstruct phase diameter training crops at the positions predicted by a frozen complex depth model."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from holod3.acquisition import AcquisitionConfig, FrameRecord
from holod3.artifacts import sha256_file
from holod3.reconstruction import PropagationSetup, build_propagation_setup, load_wavefront, mean_pad_wavefront
from src.common.cuda_radial import CudaRadialReductions
from src.depth.axial import AxialRefiner, axial_features, load_axial_checkpoint
from src.depth.complex import load_complex_checkpoint
from src.depth.radial import PROFILE_SIZE
from src.detection.complex_focus import ComplexFocus
from src.detection.depth_runtime import crop_start_xy_tensors
from src.detection.local_focus import CROP, LocalFocus, patch_intensity
from src.evaluation.evaluate_pipeline import load_truth, match_frame

BLOCK = 8


def encode_crops(crops: torch.Tensor) -> torch.Tensor:
    """Quantize intensity as in inference and restore the two already quantized field channels."""
    if crops.ndim != 4 or crops.shape[1:] != (3, CROP, CROP) or not torch.isfinite(crops).all():
        raise ValueError("Expected finite phase crops with shape (N, 3, 64, 64)")
    intensity = (crops[:, :1].clamp(0, 1) * 255).round()
    field = (crops[:, 1:] * 120).round().clamp(-127, 127) + 128
    return torch.cat((intensity, field), dim=1).to(torch.uint8)


@torch.inference_mode()
def capture_with_features(
    rows: pd.DataFrame,
    focus: ComplexFocus,
    frequency: torch.Tensor,
    gaps: list[int],
    transfers: dict[int, torch.Tensor],
    axial_model: AxialRefiner | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use every detection in its original frame order, including distractors and unmatched detections."""
    device = frequency.device
    x, y = crop_start_xy_tensors(rows, CROP, device)
    focus.begin_frame(x, y, rows)
    cache = focus.cache
    if cache is None:
        raise ValueError("Phase training requires a positive complex field cache budget")
    local = focus.local
    profiles = torch.empty((BLOCK, len(rows), PROFILE_SIZE), device=device)
    crops = []
    for i, gap in enumerate(gaps):
        if gap:
            frequency.mul_(transfers[gap])
        slot = i % BLOCK
        if focus.kernels is not None:
            field = cache.store(torch.fft.ifft2(frequency, norm="forward"))
            focus.kernels.profiles(field, x, y, local.image_size, cache.margin, profiles[slot])
        else:
            field = cache.store(torch.fft.ifft2(frequency), normalized=True)
            crops.append(patch_intensity(field[cache.yy, cache.xx], local.valid))
        if slot == BLOCK - 1 or i + 1 == len(gaps):
            if focus.kernels is not None:
                focus.score_profiles(profiles[: slot + 1])
            else:
                focus.score_block(torch.stack(crops))
                crops.clear()
    coarse, score = focus.finish()
    positions, images = focus.refocus(coarse, include_phase=True)
    diameter = torch.from_numpy(rows["diameter_um"].to_numpy(np.float32, copy=True)).to(device)
    features = axial_features(positions, coarse, score, local.raw_score, diameter)
    if axial_model is not None:
        dz = axial_model.predict(images, features)
        positions, images = focus.refocus(coarse, include_phase=True, shift_slices=dz / 100)
    depth = (positions.cpu().numpy().astype(np.float64) - 1) * 100
    return encode_crops(images).cpu().numpy(), depth, features.cpu().numpy()


def capture(
    rows: pd.DataFrame,
    focus: ComplexFocus,
    frequency: torch.Tensor,
    gaps: list[int],
    transfers: dict[int, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    """Return only the original selected fields and depths for diameter experiments."""
    images, depth, _ = capture_with_features(rows, focus, frequency, gaps, transfers)
    return images, depth


def pair_targets(rows: pd.DataFrame, labels: pd.DataFrame, depth_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match only in XY. Keep the measured depth error for loss weighting, never as an input."""
    pairs = match_frame(labels, rows, 8.0)
    ti = np.asarray([t for t, _, _ in pairs], dtype=np.int64)
    ix = np.asarray([p for _, p, _ in pairs], dtype=np.int64)
    truth = labels.iloc[ti]
    origin = np.rint(rows.iloc[ix][["seg_xc", "seg_yc"]].to_numpy(np.float64) - CROP / 2)
    xy = truth[["x_px", "y_px"]].to_numpy(np.float64) - origin
    target = np.column_stack((truth.diameter_um, xy, depth_um[ix] - truth.z_um.to_numpy()))
    if not np.isfinite(target).all() or (target[:, 0] <= 0).any():
        raise ValueError("Invalid diameter target or focal position")
    return ix, target.astype(np.float32)


@dataclass
class PhaseExtractor:
    config: AcquisitionConfig
    setup: PropagationSetup
    focus: ComplexFocus
    gaps: list[int]
    transfers: dict[int, torch.Tensor]
    axial: AxialRefiner | None
    split: pd.DataFrame
    source: dict[str, str | int]

    def frames(self, rois: Path) -> Iterator[tuple[int, str, FrameRecord, pd.DataFrame, torch.Tensor]]:
        """Yield the original detection order and camera field without consulting any labels."""
        detections = pd.read_csv(rois)
        records = self.config.frame_records()
        for frame, role in self.split.sort_values("frame")[["frame", "split"]].itertuples(index=False, name=None):
            frame = int(frame)
            record = records[frame]
            rows = detections[detections.frame == frame]
            if rows.empty:
                continue
            if any(Path(name).stem != record.stem for name in rows.file.unique()):
                raise ValueError(f"Mismatched acquisition and detection filenames at frame {frame}")
            wave = load_wavefront(self.config, record, self.setup, self.setup.initial_transfer.device)
            frequency = torch.fft.fft2(mean_pad_wavefront(wave, self.setup.padding_side)) * self.setup.initial_transfer
            yield frame, role, record, rows, frequency


@torch.inference_mode()
def prepare(args: argparse.Namespace, focus_type: type[ComplexFocus] = ComplexFocus) -> PhaseExtractor:
    """Build the common frozen camera, coarse search and correction path for crop and pair training."""
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.fused_radial_reductions and device.type != "cuda":
        raise ValueError("Fused radial reductions require a CUDA device")
    acquisition = args.dataset / "acquisition.yaml"
    config = AcquisitionConfig.load(acquisition)
    optics = config.optics
    if config.mode != "dual_phase_retrieval" or args.slice_step < 1 or args.cache_mib <= 0:
        raise ValueError("Use a dual acquisition, positive slice step and positive cache budget")
    records = config.frame_records()
    split = pd.read_csv(args.splits, usecols=["frame", "split"])
    if (
        split.empty
        or not split.frame.is_unique
        or not split.frame.isin(range(len(records))).all()
        or not split.split.isin(["train", "valid"]).all()
    ):
        raise ValueError("Expected distinct zero-based frames with a train or valid split")
    ranker, spatial, info = load_complex_checkpoint(
        args.depth_checkpoint,
        device,
        slice_step=args.slice_step,
        pixel_pitch_um=optics.pixel_pitch_um,
        slice_spacing_um=optics.slice_spacing_um,
        wavelength_um=optics.wavelength_um,
    )
    axial_path = getattr(args, "axial_correction", None)
    axial_model = None
    if axial_path is not None:
        axial_model = load_axial_checkpoint(
            axial_path, device, depth_path=args.depth_checkpoint, slice_step=args.slice_step,
            max_candidates=args.max_candidates,
        )
    setup = build_propagation_setup(config, device)
    levels = [*range(1, setup.slice_count, args.slice_step), setup.slice_count]
    gaps = np.diff([1, *levels]).tolist()
    transfers = {gap: setup.slice_transfer**gap for gap in set(gaps) if gap}
    local = LocalFocus(setup, optics.wavelength_um, optics.pixel_pitch_um, BLOCK + 1, retain_fields=False)
    focus = focus_type(
        ranker,
        local,
        levels,
        spatial,
        info["margin"],
        cache_mib=args.cache_mib,
        max_candidates=args.max_candidates,
    )
    if args.fused_radial_reductions:
        focus.kernels = CudaRadialReductions(device)
    source = dict(
        acquisition_sha256=sha256_file(acquisition),
        depth_sha256=sha256_file(args.depth_checkpoint),
        axial_sha256=sha256_file(axial_path) if axial_path else "",
        roi_sha256=sha256_file(args.rois),
        slice_step=args.slice_step,
        max_candidates=args.max_candidates,
        fused_radial_reductions=int(args.fused_radial_reductions),
    )
    return PhaseExtractor(config, setup, focus, gaps, transfers, axial_model, split, source)


@torch.inference_mode()
def extract(args: argparse.Namespace) -> None:
    engine = prepare(args)
    truth = load_truth(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for frame, role, record, rows, frequency in engine.frames(args.rois):
        images, depth, features = capture_with_features(
            rows, engine.focus, frequency, engine.gaps, engine.transfers, engine.axial,
        )
        ix, target = pair_targets(rows, truth[truth.frame == frame], depth)
        if not len(ix):
            continue
        path = args.output / f"{frame:06d}.npz"
        extra = {}
        if engine.axial is None:
            bounds = np.stack((-depth[ix], (engine.setup.slice_count - 1) * 100 - depth[ix]), axis=1)
            extra = dict(axial_features=features[ix], shift_bounds_um=bounds.astype(np.float32))
        np.savez(path, x=images[ix], target=target, detection_index=ix, **extra)
        manifest.append(
            dict(
                **engine.source,
                frame=frame,
                split=role,
                profile=path.name,
                rows=len(ix),
                detections=len(rows),
                primary_sha256=sha256_file(record.primary),
                secondary_sha256=sha256_file(record.secondary),
                profile_sha256=sha256_file(path),
            )
        )
    if not manifest:
        raise ValueError("No matched detections in the selected frames")
    pd.DataFrame(manifest).to_csv(args.output / "manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rois", type=Path, required=True, help="Measured ROI CSV in original detector order.")
    parser.add_argument("--splits", type=Path, required=True, help="CSV with frame and split (train or valid).")
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--axial-correction", type=Path, help="Use corrected planes for diameter fitting only.")
    parser.add_argument("--slice-step", type=int, required=True)
    parser.add_argument("--max-candidates", type=int, default=13)
    parser.add_argument("--cache-mib", type=int, default=1024)
    parser.add_argument("--fused-radial-reductions", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
