"""Drive the public RIHVR Linux executables. No native implementation is vendored."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .generate import BEAM, CASES, WAVE, N, verify_data


def runtime():
    root = Path(os.environ["RIHVR_RUNTIME"]).resolve()
    libs = [root / name for name in ("cuda", "opencv", "system/usr/lib/x86_64-linux-gnu", "system/usr/lib")]
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=os.pathsep.join(
            [str(p) for p in libs if p.is_dir()] + [p for p in os.getenv("LD_LIBRARY_PATH", "").split(":") if p]
        ),
    )
    return root / "lib", env


def binaries():
    return {
        name: hashlib.sha256((runtime()[0] / name).read_bytes()).hexdigest()
        for name in ("sparse-inverse-recon", "segmentation")
    }


def read_blobs(path, case, *, fallback_ids=None):
    rows = []
    with path.open() as f:
        for b in csv.DictReader(f, skipinitialspace=True):
            w = int(b["xmax"]) - int(b["xmin"]) + 1
            h = int(b["ymax"]) - int(b["ymin"]) + 1
            xyz = [float(b["weighted " + axis]) for axis in "xyz"]
            if not np.isfinite(xyz).all():
                # Closing can create a component with zero total weight. Keep
                # the component using the ordinary centroid in the same row.
                xyz = [float(b[key]) for key in ("x (pixels)", "y (pixels)", "z (planes)")]
                if fallback_ids is not None:
                    fallback_ids.append(len(rows))
            rows.append(
                [
                    xyz[0],
                    xyz[1],
                    case["start"] + case["step"] * xyz[2],
                    case["pitch"] * np.sqrt(w * h),
                    int(b["# of voxels"]),
                ]
            )
    data = np.asarray(rows).reshape(-1, 5)
    if not np.isfinite(data).all():
        raise ValueError(f"Invalid centroid in {path}")
    return data


def reconstruct(data, out, name, frame, settings, thresholds, minimum=1):
    """One inverse solve. Each threshold uses a fresh native segmentation."""
    case = CASES[name]
    out.mkdir(parents=True, exist_ok=True)
    bin_dir, env = runtime()
    camera = data / name / ("test" if frame else "calibration") / "primary" / f"{frame:04}.png"
    l1, tv, iterations = settings
    start = time.perf_counter()
    sigma = np.std(np.asarray(Image.open(camera))) / np.sqrt(BEAM * 255)
    with tempfile.TemporaryDirectory(prefix="rihvr-") as scratch:
        tmp = Path(scratch)
        params = {
            1001: ("num_images", 1),
            1002: ("start_image", 1),
            2001: ("input_filename", camera.resolve()),
            2004: ("output_path", str(tmp) + "/"),
            2005: ("background_image", (data / "beam.png").resolve()),
            3001: ("z0", case["start"]),
            3002: ("dz", case["step"]),
            3003: ("Nz", case["planes"]),
            3004: ("wavelength", WAVE),
            3005: ("dx", case["pitch"]),
            3010: ("zero_padding", 0),
            5009: ("segment_min_voxels", minimum),
            5011: ("segment_close_size", 1),
            6001: ("inverse_iterations", iterations),
            6002: ("regularization_tau", l1 * sigma),
            6004: ("regularization_TV", tv * sigma),
            6005: ("num_TV_iterations", 5),
            7001: ("output_planes", 0),
            7005: ("output_each_step", 0),
        }

        def call(exe, key, threshold):
            params[5010] = ("segment_min_intensity", threshold)
            p = (out / f"{key}.params").resolve()
            p.write_text("".join(f"{k}\t{i}\t{v}\n" for i, (k, v) in sorted(params.items())))
            log = out / f"{key}.log"
            with log.open("w") as f:
                proc = subprocess.run(
                    ["stdbuf", "-oL", "-eL", bin_dir / exe, "-F", p],
                    cwd=tmp,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            return proc.returncode, log.read_text(errors="replace")

        rc, log = call("sparse-inverse-recon", "inverse", thresholds[0])
        vox = tmp / "inverse_voxels.csv"
        cleanup = rc == -6 and "end SparseVolume::destroy: Error: invalid argument" in log
        # The distributed Linux build can abort in SparseVolume::destroy.
        # saveProjections and saveSparse (including fclose) precede destroy.
        # Accept only this signature after a completed reconstruction, then
        # require valid TIFFs and an independent successful segmentation run.
        if (
            (rc != 0 and not cleanup)
            or "after recon.inverseReconstruct" not in log
            or "Removing background" not in log
            or "out of memory" in log.lower()
            or not vox.stat().st_size
            or re.findall(r"FASTA iteration (\d+) of (\d+)", log)
            != [(str(i + 1), str(iterations)) for i in range(iterations)]
        ):
            raise RuntimeError(f"RIHVR failed, see {out}/inverse.log, rc={rc}")
        for file, shape in (
            ("cmb_xy", (N, N)),
            ("cmb_xz", (N, case["planes"])),
            ("cmb_yz", (N, case["planes"])),
            ("estimate_final", (N, N)),
            ("residual_final", (N, N)),
        ):
            with Image.open(tmp / f"{file}.tif") as image:
                if sorted(image.size) != sorted(shape) or not np.isfinite(np.asarray(image)).all():
                    raise ValueError(f"Invalid {file} output {image.size}")
        (tmp / "inverse_voxels_0001.csv").symlink_to(vox)
        inverse_s = time.perf_counter() - start
        results = {}
        for threshold in thresholds:
            seg = time.perf_counter()
            key = f"seg-{threshold}"
            status, trail = call("segmentation", key, threshold)
            if status or "Done. Total time:" not in trail:
                raise RuntimeError(f"RIHVR segmentation failed, see {out}/{key}.log")
            path = tmp / "centroids_verbose_0001.csv"
            (out / f"{key}.csv").write_bytes(path.read_bytes())
            fallback_ids = []
            rows = read_blobs(path, case, fallback_ids=fallback_ids)
            seconds = time.perf_counter() - seg
            results[threshold] = (
                rows,
                dict(
                    inverse_s=inverse_s,
                    segmentation_s=seconds,
                    cleanup_warning=cleanup,
                    centroid_fallback=fallback_ids,
                    tau=l1 * sigma,
                    tv=tv * sigma,
                ),
            )
            print(name, frame, settings, threshold, len(rows), round(inverse_s, 2), round(seconds, 2), flush=True)
    (out / "timing.json").write_text(json.dumps({k: v[1] for k, v in results.items()}, indent=2))
    return results


# Each entry is a paired L1 multiplier, TV multiplier and FASTA iteration budget.
RECIPES = [(2.6, 2.6, 20), (1.6, 3.6, 10)]
THRESHOLDS = [0.5, 4, 20]
MINIMUMS = [1, 5, 20, 80, 320, 1280, 2560]


def select(folder, name):
    """Use frame 0 only. No test frame is read while choosing parameters."""
    from .score import associate, errors, summarize

    scene = folder / "data" / name / "calibration/truth.csv"
    truth = np.loadtxt(scene, delimiter=",", skiprows=1, ndmin=2)[:, 2:]
    work = folder / "rihvr" / name
    candidates = []
    for index, settings in enumerate(RECIPES):
        trial = work / f"cal-{index}"
        if not (trial / "timing.json").exists():
            reconstruct(folder / "data", trial, name, 0, settings, THRESHOLDS)
        for threshold in THRESHOLDS:
            blobs = read_blobs(trial / f"seg-{threshold}.csv", CASES[name])
            # Upstream blobSizeFilter discards objects with num_voxels < minimum
            # after connected components and centroid extraction.
            for minimum in MINIMUMS:
                preds = blobs[blobs[:, 4] >= minimum, :4]
                pairs = associate(truth, preds, 4)
                stat = summarize(len(truth), len(preds), errors(truth, preds, pairs))
                candidates.append(dict(case=name, settings=settings, threshold=threshold, min_voxels=minimum, **stat))
    valid = [c for c in candidates if c["tp"]]
    best = min(valid, key=lambda c: (-c["f1"], c["depth_um_mae"], c["diameter_um_mae"], c["settings"][2]))
    (work / "oracle.json").write_text(json.dumps(dict(best=best, candidates=candidates), indent=2) + "\n")
    return best


def evaluate(folder, name, params):
    from .generate import TEST_FRAMES

    threshold = params["threshold"]
    for frame in range(1, TEST_FRAMES + 1):
        out = folder / "rihvr" / name / f"test-{frame}"
        if (out / "timing.json").exists():
            if json.loads((out / "configuration.json").read_text()) != params:
                raise ValueError(f"Changed parameters in {out}. Choose a fresh output directory.")
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "configuration.json").write_text(json.dumps(params, indent=2) + "\n")
        reconstruct(folder / "data", out, name, frame, params["settings"], [threshold], params["min_voxels"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--stage", choices=["all", "calibrate", "test"], default="all")
    args = parser.parse_args()
    verify_data(args.folder / "data")
    for name in args.cases:
        if args.stage == "test":
            params = json.loads((args.folder / "rihvr" / name / "oracle.json").read_text())["best"]
        else:
            params = select(args.folder, name)
        print(name, params, flush=True)
        if args.stage != "calibrate":
            evaluate(args.folder, name, params)
