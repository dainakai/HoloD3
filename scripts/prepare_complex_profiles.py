"""Extract three complex-field candidates for each matched detection using a frozen radial ranker."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from holod3.acquisition import AcquisitionConfig
from holod3.artifacts import sha256_file
from holod3.reconstruction import build_propagation_setup, load_wavefront, mean_pad_wavefront
from scripts.train_radial_depth import load_profiles
from src.depth.complex import candidate_features, encode_wave
from src.depth.radial import load_radial_checkpoint
from src.detection.complex_focus import EXCLUSION, PEAKS
from src.detection.local_focus import CROP, HALO, LocalFocus


def select_peaks(logits: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    """Use the same greedy suppression as ComplexFocus, with zero-based slice indices."""
    scores = logits[..., 0].clone()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite radial prediction")
    winners = []
    for _ in range(PEAKS):
        value, pick = scores.max(dim=1)
        if not torch.isfinite(value).all():
            raise ValueError("Each training ROI needs three separated peaks. Increase the axial extent.")
        winners.append(pick)
        scores.masked_fill_((planes[None] - planes[pick, None]).abs() <= EXCLUSION, -torch.inf)
    return torch.stack(winners, dim=1)


def capture(
    local: LocalFocus,
    frequency: torch.Tensor,
    indices: torch.Tensor,
    levels: list[int],
    transfers: dict[int, torch.Tensor],
) -> torch.Tensor:
    """Reconstruct only the planes containing selected peaks and keep the original propagation order."""
    order = indices.argsort()
    counts = torch.bincount(indices, minlength=len(levels)).tolist()
    cursor = 0
    for i, count in enumerate(counts):
        if i:
            frequency.mul_(transfers[levels[i] - levels[i - 1]])
        if not count:
            continue
        subset = order[cursor : cursor + count]
        field = torch.fft.ifft2(frequency)
        local.best_field[subset] = field[local.yy[subset], local.xx[subset]]
        cursor += count
    return encode_wave(local.best_field[:, HALO:-HALO, HALO:-HALO], local.valid)


def geometry_targets(
    origin: np.ndarray, coarse: np.ndarray, particle_id: np.ndarray, labels: pd.DataFrame
) -> np.ndarray:
    """Supervise the visible disk, including a nearby distractor at a false peak, on training frames only."""
    labels = labels.set_index("particle_id")
    labels.index = labels.index.astype(str)
    if not labels.index.is_unique:
        raise ValueError("Repeated particle ID in spatial labels")
    target = labels.index.get_indexer(particle_id)
    if (target < 0).any():
        raise ValueError("Missing particle in spatial labels")
    z = labels.z_um.to_numpy(np.float32)
    diameter = labels.diameter_um.to_numpy(np.float32)
    xy = labels[["x_px", "y_px"]].to_numpy(np.float32)
    if not all(np.isfinite(v).all() for v in (z, diameter, xy)) or (diameter <= 0).any():
        raise ValueError("Invalid geometry labels")
    blocks = []
    for start in range(0, len(origin), 256):
        batch = slice(start, start + 256)
        centre = origin[batch].astype(np.float32) + (CROP - 1) / 2
        displacement = xy[None, :, :] - centre[:, None, :]
        distance = np.linalg.norm(displacement, axis=2)
        dz = np.abs(z[None, None, :] - coarse[batch, :, None])
        visible = (dz <= 1500) & (distance[:, None, :] < diameter[None, None, :] / 20 + 8)
        cost = distance[:, None, :] + 0.002 * dz
        nearest = np.where(visible, cost, np.inf).argmin(2)
        correct = np.abs(coarse[batch] - z[target[batch], None]) <= 1500
        who = np.where(correct, target[batch, None], nearest)
        offsets = displacement[np.arange(len(who))[:, None], who]
        targets = np.concatenate((offsets, diameter[who, None]), axis=2)
        blocks.append(np.where((correct | visible.any(2))[:, :, None], targets, 0))
    return np.concatenate(blocks)


@torch.inference_mode()
def extract(dataset: Path, profiles: Path, radial: Path, output: Path, device: torch.device, slice_step: int) -> None:
    config = AcquisitionConfig.load(dataset / "acquisition.yaml")
    optics = config.optics
    if not math.isclose(optics.wavelength_um, 0.6328, rel_tol=1e-6):
        raise ValueError("Complex depth v1 requires a wavelength of 0.6328 um")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    ranker, _ = load_radial_checkpoint(
        radial,
        device,
        slice_step=slice_step,
        pixel_pitch_um=optics.pixel_pitch_um,
        slice_spacing_um=optics.slice_spacing_um,
    )
    if not ranker.condition:
        raise ValueError("Complex depth needs a conditioned radial ranker")
    setup = build_propagation_setup(config, device)
    records = config.frame_records()
    local = LocalFocus(setup, optics.wavelength_um, optics.pixel_pitch_um, 1)
    levels = list(range(0, setup.slice_count - 1, slice_step)) + [setup.slice_count - 1]
    planes = torch.tensor(levels, device=device, dtype=torch.long)
    transfers = {gap: setup.slice_transfer**gap for gap in set(np.diff(levels).tolist())}
    acquisition_id = sha256_file(dataset / "acquisition.yaml")
    radial_id = sha256_file(radial)
    with profiles.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    if not entries or len({int(row["frame"]) for row in entries}) != len(entries):
        raise ValueError("Expected distinct frames in a nonempty radial profile manifest")
    # A projected disk can be completely inside another one and still affect
    # the wavefront. Only XY matching needs the visible subset from xy_rois.csv.
    training_frames = {int(row["frame"]) for row in entries if row["split"] == "train"}
    if training_frames:
        source = dataset / "truth" if (dataset / "truth").is_dir() else dataset / "labels"
        particles = pd.read_csv(source / "particles.csv")
        truth = particles[particles.frame.isin(training_frames)]
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for row in entries:
        frame, n, split = int(row["frame"]), int(row["rows"]), row["split"]
        if frame not in range(len(records)) or split not in ("train", "valid"):
            raise ValueError("Expected an acquisition frame with a train or valid split")
        record = records[frame]
        path = profiles.parent / row["profile"]
        if (
            row.get("acquisition_sha256") != acquisition_id
            or row["primary_sha256"] != sha256_file(record.primary)
            or row["secondary_sha256"] != (sha256_file(record.secondary) if record.secondary else "")
            or row["profile_sha256"] != sha256_file(path)
        ):
            raise ValueError(f"Acquisition or profile changed at frame {frame}. Recreate the radial profiles.")
        desc, conditions, target, grid = load_profiles([(path, n)], slice_step)
        if not torch.equal(grid, planes.cpu() * 100):
            raise ValueError("Profile grid differs from the acquisition")
        with np.load(path, allow_pickle=False) as data:
            origin, centres, ids = data["origin"], data["centres"], data["particle_id"]
        if (
            origin.shape != (n, 2)
            or not np.issubdtype(origin.dtype, np.integer)
            or centres.shape != (n, 4)
            or not np.isfinite(centres).all()
            or ids.shape != (n,)
            or len(np.unique(ids)) != n
        ):
            raise ValueError(f"Invalid crop origins or particle IDs in {path}")
        cond = conditions.to(device)
        logits = ranker(desc.to(device, torch.float32), cond)
        picks = select_peaks(logits, planes)
        score, size = logits[torch.arange(n, device=device)[:, None], picks].unbind(-1)
        variables = candidate_features(cond.repeat_interleave(PEAKS, 0), score.flatten(), size.flatten())
        x, y = torch.from_numpy(origin).to(device).repeat_interleave(PEAKS, 0).T
        local.begin_frame(x, y)
        wave = load_wavefront(config, record, setup, device)
        frequency = torch.fft.fft2(mean_pad_wavefront(wave, setup.padding_side)) * setup.initial_transfer
        encoded = capture(local, frequency, picks.flatten(), levels, transfers)
        coarse = (planes[picks] * 100).cpu().numpy().astype(np.float32)
        sample = dict(
            x=encoded.view(n, PEAKS, 2, CROP, CROP).cpu().numpy(),
            features=variables.view(n, PEAKS, 14).cpu().numpy(),
            centres=centres,
            scores=score.cpu().numpy(),
            coarse=coarse,
            target=target.numpy(),
        )
        if split == "train":
            labels = truth[truth.frame == frame]
            reference = labels.set_index(labels.particle_id.astype(str))
            if not reference.index.is_unique or not np.isin(ids, reference.index).all():
                raise ValueError("Inconsistent training particle IDs")
            expected = reference.loc[ids, ["z_um", "diameter_um"]].to_numpy(np.float32)
            if not np.array_equal(target.numpy(), expected):
                raise ValueError("Training truth changed after profile preparation")
            sample["geometry"] = geometry_targets(origin, coarse, ids, labels)
        dst = output / f"{frame:06d}.npz"
        np.savez(dst, **sample)
        manifest.append(
            dict(
                frame=frame,
                split=split,
                profile=dst.name,
                rows=n,
                primary_sha256=row["primary_sha256"],
                profile_sha256=sha256_file(dst),
                radial_sha256=radial_id,
                slice_step=slice_step,
                slice_count=setup.slice_count,
                acquisition_sha256=acquisition_id,
            )
        )
    pd.DataFrame(manifest).to_csv(output / "manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True, help="Radial profile manifest for the second stage.")
    parser.add_argument("--radial", type=Path, required=True)
    parser.add_argument("--slice-step", type=int, choices=(4, 8, 12, 16), default=12)
    parser.add_argument("--output", type=Path, required=True, help="New complex-profile directory.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    extract(args.dataset, args.profiles, args.radial, args.output, torch.device(args.device), args.slice_step)


if __name__ == "__main__":
    main()
