"""Build per-frame radial depth training examples from a labelled simulated acquisition."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from holod3.acquisition import AcquisitionConfig
from holod3.artifacts import sha256_file
from holod3.reconstruction import build_propagation_setup, load_wavefront, mean_pad_wavefront
from src.common.cuda_roi_kernels import CudaRoiAbs2Cropper
from src.depth.radial import PROFILE_SIZE, RadialProfiles, radial_conditions
from src.detection.complex_focus import centre_offsets
from src.detection.depth_runtime import centered_crops_with_mean_padding, crop_start_tensors, crop_start_xy_tensors
from src.evaluation.evaluate_pipeline import load_truth, match_frame


@torch.inference_mode()
def extract(dataset: Path, rois: Path, split_csv: Path, output: Path, device: torch.device) -> None:
    config = AcquisitionConfig.load(dataset / "acquisition.yaml")
    optics = config.optics
    if not math.isclose(optics.pixel_pitch_um, 10.0) or not math.isclose(optics.slice_spacing_um, 100.0):
        raise ValueError("Radial depth v1 requires 10 um/px and 100 um slice spacing")
    records = config.frame_records()
    selected = pd.read_csv(split_csv, usecols=["frame", "split"])
    if (
        selected.empty
        or not selected.frame.is_unique
        or not selected.frame.isin(range(len(records))).all()
        or not selected.split.isin(["train", "valid"]).all()
    ):
        raise ValueError("Expected distinct zero-based frames with a train or valid split")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    setup = build_propagation_setup(config, device)
    profiles = RadialProfiles(device)
    cropper = CudaRoiAbs2Cropper.build(device) if device.type == "cuda" else None
    margin = (setup.padding_side - setup.image_size) // 2
    truth = load_truth(dataset)
    detections = pd.read_csv(rois)
    planes = list(range(0, setup.slice_count, 4))
    if planes[-1] != setup.slice_count - 1:
        planes.append(setup.slice_count - 1)
    transfers = {gap: setup.slice_transfer**gap for gap in set(np.diff(planes).tolist())}
    output.mkdir(parents=True, exist_ok=False)
    acquisition_sha256 = sha256_file(dataset / "acquisition.yaml")
    manifest = []
    for frame, split in selected.sort_values("frame")[["frame", "split"]].itertuples(index=False, name=None):
        frame = int(frame)
        record = records[frame]
        rows = detections[detections.frame == frame]
        labels = truth[truth.frame == frame]
        if any(Path(name).stem != record.stem for name in rows.file.unique()):
            raise ValueError(f"Mismatched acquisition and ROI filenames at frame {frame}")
        pairs = match_frame(labels, rows, 8.0)
        if not pairs:
            continue
        rows = rows.iloc[[p for _, p, _ in pairs]].reset_index(drop=True)
        labels = labels.iloc[[t for t, _, _ in pairs]].reset_index(drop=True)
        if cropper is not None:
            x0, y0 = crop_start_xy_tensors(rows, 64, device)
        else:
            indices = crop_start_tensors(rows, 64, setup.image_size, device)
        wave = load_wavefront(config, record, setup, device)
        frequency = torch.fft.fft2(mean_pad_wavefront(wave, setup.padding_side)) * setup.initial_transfer
        block = torch.empty((8, len(rows), 64, 64), device=device)
        descriptors = torch.empty((len(rows), len(planes), PROFILE_SIZE), device=device, dtype=torch.float16)
        for j, level in enumerate(planes):
            if j:
                frequency.mul_(transfers[level - planes[j - 1]])
            field = torch.fft.ifft2(frequency)
            slot = j % len(block)
            if cropper is not None:
                cropper.crop_abs2_meanpad(field, x0, y0, block[slot], setup.image_size, margin)
            else:
                center = field[margin : margin + setup.image_size, margin : margin + setup.image_size]
                intensity = (center.real.square() + center.imag.square()).clamp_max_(1.0)
                block[slot] = centered_crops_with_mean_padding(intensity, *indices)
            if slot + 1 == len(block) or j + 1 == len(planes):
                values = profiles.extract(block[: slot + 1]).view(slot + 1, len(rows), PROFILE_SIZE)
                descriptors[:, j - slot : j + 1] = values.transpose(0, 1)
        target = output / f"{frame:06d}.npz"
        # Preserve the measured crop for a later complex-field pass. The radial
        # ranker does not receive the particle ID, position or ground truth.
        origin = np.rint(rows[["seg_xc", "seg_yc"]].to_numpy(np.float64) - 32).astype(np.int32)
        np.savez(
            target,
            x=descriptors.cpu().numpy(),
            cond=radial_conditions(rows),
            z=labels.z_um.to_numpy(np.float32),
            d=labels.diameter_um.to_numpy(np.float32),
            planes=np.asarray(planes, dtype=np.int32),
            origin=origin,
            centres=centre_offsets(rows),
            particle_id=labels.particle_id.to_numpy(dtype=str),
        )
        manifest.append(
            dict(
                frame=frame,
                split=split,
                profile=target.name,
                rows=len(rows),
                primary_sha256=sha256_file(record.primary),
                secondary_sha256=sha256_file(record.secondary) if record.secondary else "",
                acquisition_sha256=acquisition_sha256,
                profile_sha256=sha256_file(target),
            )
        )
    if not manifest:
        raise ValueError("No detections matched the selected training frames")
    pd.DataFrame(manifest).to_csv(output / "manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rois", type=Path, required=True)
    parser.add_argument(
        "--splits", type=Path, required=True, help="CSV of zero-based frame and split (train or valid)."
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for profiles and manifest.csv.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    extract(args.dataset, args.rois, args.splits, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
