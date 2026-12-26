"""Generate and measure the opt-in phase-overlap transfer study."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .generate import CASES, SEED, TEST_FRAMES, acquisition, render, sample, verify_data
from .score import GATES, associate, errors, summarize

# Image dimensions are [width, height]. Distances are in micrometres.
EXTRA = {
    "small": dict(
        shape=[512, 512],
        wavelength=0.532,
        pitch=3.45,
        start=11000,
        step=20,
        planes=550,
        diameter=[14, 69],
        count=32,
        separation=4700,
    ),
    "green": dict(
        shape=[768, 640],
        wavelength=0.532,
        pitch=6.5,
        start=40300,
        step=60,
        planes=512,
        diameter=[26, 130],
        count=60,
        separation=16500,
    ),
    "wide": dict(
        shape=[1536, 1024],
        wavelength=0.532,
        pitch=10,
        start=94000,
        step=125,
        planes=771,
        diameter=[40, 200],
        count=180,
        separation=39000,
    ),
}
PRESETS = {"original": "portable-torch", "scaled": "phase-overlap-scaled"}


def generate(folder, device):
    for i, (name, case) in enumerate(EXTRA.items()):
        dest = folder / name
        dest.mkdir(parents=True, exist_ok=False)
        with (dest / "truth.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "id", "x_px", "y_px", "depth_um", "diameter_um"])
            for frame in range(1, TEST_FRAMES + 1):
                rng = np.random.default_rng([SEED, 100 + i, frame])
                scene = sample(case, rng)
                writer.writerows([frame, k, *row] for k, row in enumerate(scene))
                for camera, image in render(
                    scene,
                    case["pitch"],
                    True,
                    rng,
                    device,
                    shape=case["shape"],
                    wavelength=case["wavelength"],
                    separation=case["separation"],
                ):
                    (dest / camera).mkdir(exist_ok=True)
                    Image.fromarray(image).save(dest / camera / f"{frame:04}.png")
        for dual in (False, True):
            config = acquisition("reference", dual)
            config["name"] = name
            w, h = case["shape"]
            config["optics"].update(
                image_size_px=w if w == h else [w, h],
                wavelength_um=case["wavelength"],
                pixel_pitch_um=case["pitch"],
                reconstruction_start_um=case["start"],
                slice_spacing_um=case["step"],
                slice_count=case["planes"],
                phase_retrieval_distance_um=case["separation"] if dual else None,
            )
            config["reconstruction"]["fft_padding_side"] = max(w, h) * 3 // 2
            path = dest / ("dual.yaml" if dual else "single.yaml")
            path.write_text(yaml.safe_dump(config, sort_keys=False))
        print("Generated", name, flush=True)


def jobs(folder, base):
    verify_data(base)
    for name in (*EXTRA, *CASES):
        data = folder / "extra" / name if name in EXTRA else base / name / "test"
        for mode in ("single", "dual"):
            if mode == "dual" and name in ("fine", "coarse"):
                continue
            for method in PRESETS:
                yield name, mode, method, data, folder / name / mode / method


def run(folder, base):
    from holod3.config import PipelineConfig

    folder.mkdir(parents=True, exist_ok=True)
    for name, mode, method, data, out in jobs(folder, base):
        config = PipelineConfig.preset(PRESETS[method]).with_detector("center").to_dict()
        config["detection"]["use_native_size"] = True
        preset = folder / f"{method}.yaml"
        preset.write_text(yaml.safe_dump(config, sort_keys=False))
        command = [
            sys.executable,
            "-m",
            "holod3.cli",
            "infer",
            "--acquisition",
            str(data / f"{mode}.yaml"),
            "--preset",
            str(preset),
            "--run-dir",
            str(out),
            "--limit",
            "0",
            "--no-visualization",
        ]
        print(name, mode, method, flush=True)
        log = folder / f"{name}-{mode}-{method}.log"
        with log.open("w") as f:
            status = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(f"Study failed. See {log}")


def score(folder, base):
    rows = []
    for name, mode, method, data, out in jobs(folder, base):
        summary = json.loads((out / "pipeline_summary.json").read_text())
        if (
            summary["detector"] != "center"
            or summary["selected_frames"] != TEST_FRAMES
            or bool(summary["phase_scaling"]) != (method == "scaled")
        ):
            raise ValueError(f"Unexpected inference settings in {out}")
        gt = pd.read_csv(data / "truth.csv")
        predictions = pd.read_csv(out / "particles_3d.csv")
        files = [f"{i:04}.png" for i in range(1, TEST_FRAMES + 1)]
        if list(pd.read_csv(out / "frame_stats.csv").file) != files or not set(predictions.file) <= set(files):
            raise ValueError(f"Incomplete frames in {out}")
        z, d = ("rim_depth_um", "rim_diameter_um") if method == "scaled" else ("depth_um", "final_diameter_um")
        optics = summary["optics"]
        width, height = EXTRA.get(name, {}).get("shape", (1024, 1024))
        if summary["performance_options"]["center_image_size"] != max(width, height):
            raise ValueError(f"Detector sampling changed in {out}")
        start = optics["reconstruction_start_um"]
        end = start + (optics["slice_count"] - 1) * optics["slice_spacing_um"]
        if not (
            np.isfinite(predictions[["xc", "yc", z, d]]).all().all()
            and predictions[z].between(start - 0.01, end + 0.01).all()
            and (predictions[d] > 0).all()
        ):
            raise ValueError(f"Invalid physical quantities in {out}")
        for gate in GATES:
            delta = []
            for i, file in enumerate(files, 1):
                t = gt.loc[gt.frame == i, ["x_px", "y_px", "depth_um", "diameter_um"]].to_numpy()
                p = predictions.loc[predictions.file == file, ["xc", "yc", z, d]].to_numpy()
                delta.append(errors(t, p, associate(t, p, gate)))
            rows.append(
                dict(
                    case=name,
                    mode=mode,
                    preset=PRESETS[method],
                    gate_px=gate,
                    width=width,
                    height=height,
                    pixel_pitch_um=optics["pixel_pitch_um"],
                    wavelength_um=optics["wavelength_um"],
                    pipeline_sec_per_frame=summary["elapsed_sec"] / TEST_FRAMES,
                    **summarize(len(gt), len(predictions), np.vstack(delta)),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "optics.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--base", type=Path, default=Path("runs/particle-benchmark/data"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("generate", "run", "score", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("generate", "all"):
        generate(args.folder / "extra", args.device)
    if args.stage in ("run", "all"):
        run(args.folder, args.base)
    if args.stage in ("score", "all"):
        score(args.folder, args.base)
