"""Generate the HoloD3 particle benchmark without loading any model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

# All lengths are in micrometres, except for the 0-based pixel centres.
CASES = {
    "fine": dict(pitch=5, start=15000, step=50, planes=256, diameter=[20, 65], count=90),
    "reference": dict(pitch=10, start=80200, step=100, planes=1024, diameter=[40, 200], count=140),
    "coarse": dict(pitch=15, start=130000, step=300, planes=256, diameter=[120, 375], count=180),
}
SEED, TEST_FRAMES, N, WAVE, BEAM = 81357021, 5, 1024, 0.6328, 128


def sample(case, rng):
    n = case["count"]
    width, height = case.get("shape", (N, N))
    diam = rng.uniform(*case["diameter"], n)
    z = rng.uniform(case["start"], case["start"] + (case["planes"] - 1) * case["step"], n)
    rad = diam / (2 * case["pitch"])
    pos = np.empty((n, 2))
    for i in range(n):
        for _ in range(1000):
            p = rng.uniform(24, (width - 25, height - 25), 2)
            if np.all(np.linalg.norm(pos[:i] - p, axis=1) >= rad[:i] + rad[i] + 2):
                pos[i] = p
                break
        else:
            raise ValueError("Cannot place non-overlapping particles")
    return np.column_stack((pos, z, diam))


def render(scene, pitch, dual, rng, device, *, shape=(N, N), wavelength=WAVE, separation=33050):
    import torch

    width, height = shape
    side = max(width, height)
    freq = torch.fft.fftfreq(2 * side, d=pitch, dtype=torch.float64, device=device)
    q = wavelength**2 * (freq[:, None] ** 2 + freq[None, :] ** 2)
    # Drop the global plane-wave phase. Rationalization avoids subtracting close values.
    phase = (-2 * np.pi / wavelength * q / (1 + torch.sqrt(1 - q))).float()
    ones = torch.ones_like(phase)

    def propagate(field, distance):
        return torch.fft.ifft2(torch.fft.fft2(field) * torch.polar(ones, phase * float(distance)))

    order = scene[np.argsort(-scene[:, 2])]
    half = int(np.ceil(order[:, 3].max() / (2 * pitch))) + 1
    offsets = np.arange(-half, half + 1)
    centres = np.rint(order[:, :2]).astype(int)
    dx, dy = (centres - order[:, :2]).T
    x = offsets[None, None, :] + dx[:, None, None]
    y = offsets[None, :, None] + dy[:, None, None]
    r2 = (order[:, 3, None, None] / (2 * pitch)) ** 2
    masks = np.zeros((len(scene), len(offsets), len(offsets)), dtype=np.float32)
    for u in (-0.375, -0.125, 0.125, 0.375):
        for v in (-0.375, -0.125, 0.125, 0.375):
            masks += ((x + u) ** 2 + (y + v) ** 2 > r2) / 16
    masks = torch.as_tensor(masks, device=device)
    field = torch.ones_like(phase, dtype=torch.complex64)
    left0, top0 = side - width // 2, side - height // 2
    last = order[0, 2]
    for i, (left, top) in enumerate(centres + [left0, top0] - half):
        if i:
            field = propagate(field, last - order[i, 2])
        field[top : top + len(offsets), left : left + len(offsets)].mul_(masks[i])
        last = order[i, 2]
    primary = propagate(field, last)
    fields = {"primary": primary}
    if dual:
        fields["secondary"] = propagate(primary, separation)
    for name, wave in fields.items():
        intensity = (wave[top0 : top0 + height, left0 : left0 + width].abs().square() * BEAM).cpu().numpy()
        noisy = intensity + rng.normal(size=intensity.shape) * np.sqrt(0.5 + intensity / 256)
        yield name, np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def acquisition(name, dual):
    c = CASES[name]
    frames = dict(primary_holograms="primary", minip=None)
    if dual:
        frames["secondary_holograms"] = "secondary"
    return dict(
        schema_version=1,
        name=name,
        description="Synthetic opaque disks",
        mode="dual_phase_retrieval" if dual else "single_gabor",
        frames=frames,
        optics=dict(
            wavelength_um=WAVE,
            pixel_pitch_um=c["pitch"],
            image_size_px=N,
            reconstruction_start_um=c["start"],
            slice_spacing_um=c["step"],
            slice_count=c["planes"],
            phase_retrieval_distance_um=33050 if dual else None,
        ),
        reconstruction=dict(phase_retrieval_iterations=3 if dual else 0, fft_padding_side=1536, minip_slice_step=2),
    )


def generate(out, device):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty directory for generated data: {out}")
    out.mkdir(parents=True, exist_ok=True)
    Image.new("L", (N, N), BEAM).save(out / "beam.png")
    for i, (name, case) in enumerate(CASES.items()):
        for j in range(TEST_FRAMES + 1):
            folder = out / name / ("test" if j else "calibration")
            folder.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng([SEED, i, j])
            scene = sample(case, rng)
            dual = name == "reference" and j > 0
            for camera, array in render(scene, case["pitch"], dual, rng, device):
                (folder / camera).mkdir(exist_ok=True)
                Image.fromarray(array).save(folder / camera / f"{j:04}.png")
            with (folder / "truth.csv").open("w" if j < 2 else "a", newline="") as f:
                writer = csv.writer(f)
                if j < 2:
                    writer.writerow(["frame", "id", "x_px", "y_px", "depth_um", "diameter_um"])
                writer.writerows([j, k, *row] for k, row in enumerate(scene))
            if j < 2:
                for use_pair in [False, True] if dual else [False]:
                    path = folder / ("dual.yaml" if use_pair else "single.yaml")
                    path.write_text(yaml.safe_dump(acquisition(name, use_pair), sort_keys=False))
            print(name, j, flush=True)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    sha = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / "manifest.json").write_text(
        json.dumps(dict(seed=SEED, test_frames=TEST_FRAMES, cases=CASES, wavelength_um=WAVE, sha256=sha), indent=2)
        + "\n"
    )


def verify_data(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest["seed"], manifest["cases"], manifest["test_frames"], manifest["wavelength_um"]) != (
        SEED,
        CASES,
        TEST_FRAMES,
        WAVE,
    ):
        raise ValueError("Dataset configuration differs from the benchmark protocol")
    for relative, expected in manifest["sha256"].items():
        source = (root / relative).resolve()
        if not source.is_relative_to(root.resolve()) or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid dataset member: {relative}")
    actual = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    if actual != {"manifest.json", *manifest["sha256"]}:
        raise ValueError("Unexpected files in the dataset directory")
    return manifest


def package(root, path):
    manifest = verify_data(root)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in ["manifest.json", *manifest["sha256"]]:
            bundle.write(root / name, "data/" + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--archive", type=Path, help="Also write the simulated dataset to a new ZIP file")
    args = parser.parse_args()
    generate(args.output, args.device)
    if args.archive:
        package(args.output, args.archive)
