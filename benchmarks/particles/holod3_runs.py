"""Run pinned HoloD3 revisions as isolated CLI processes."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from .generate import CASES, TEST_FRAMES, verify_data

ROOT = Path(__file__).resolve().parents[2]
PITCH_BUILD = "main-9b37f0f"
COMMITS = {
    PITCH_BUILD: "9b37f0f7f0149eedccf147c7a65d6f398a5d14a3",
    "v0.1.1": "bdd7cf0d1ce57a86e7e9205b493ecd5fdc04bc50",
    "v0.2.2": "62a840138f3e5f8e25fda11b6eac35cc694c9aab",
    "v0.3.0": "742a5c9d33026f4611aa7f65562ea718ebed52b5",
}
LEGACY = "portable-torch"
PHASE = "phase-overlap-i56"
# The first eight configurations use the same single-view estimator on all grids.
METHODS = {
    "011": ("v0.1.1", "yolo", LEGACY, "single"),
    "022": ("v0.2.2", "yolo", LEGACY, "single"),
    "030": ("v0.3.0", "yolo", LEGACY, "single"),
    "center": ("v0.3.0", "center", LEGACY, "single"),
    "rf": ("v0.3.0", "rfdetr", LEGACY, "single"),
    "pitch-yolo": (PITCH_BUILD, "yolo", LEGACY, "single"),
    "pitch-center": (PITCH_BUILD, "center", LEGACY, "single"),
    "pitch-rf": (PITCH_BUILD, "rfdetr", LEGACY, "single"),
    "phase": ("v0.3.0", "yolo", PHASE, "single"),
    "center-phase": ("v0.3.0", "center", PHASE, "single"),
    "dual-022": ("v0.2.2", "yolo", LEGACY, "dual"),
    "dual-phase": ("v0.3.0", "yolo", PHASE, "dual"),
    "dual-center": ("v0.3.0", "center", PHASE, "dual"),
}


def cases_for(method):
    _, _, preset, view = METHODS[method]
    return list(CASES) if view == "single" and preset == LEGACY else ["reference"]


def checkout(folder, tag):
    code = folder / "source" / tag
    commit = COMMITS[tag]
    if not code.exists():
        blob = subprocess.check_output(
            ["git", "archive", commit, "holod3", "src", "configs", "scripts", "models", "pyproject.toml"], cwd=ROOT
        )
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            archive.extractall(code, filter="data")
        for group in ("production", "optional", "experimental/phase-overlap"):
            for source in (ROOT / "models" / group).glob("*"):
                if source.is_file() and source.name != "manifest.json":
                    link = code / source.relative_to(ROOT)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.exists():
                        link.symlink_to(source)
        (code / "REVISION").write_text(commit)
    if (code / "REVISION").read_text() != commit:
        raise ValueError(f"Wrong checkout {code}")
    return code


def run(folder, method, case):
    tag, detector, preset, view = METHODS[method]
    out = folder / "holo" / case / method
    out.mkdir(parents=True, exist_ok=True)
    if (out / "timing.json").is_file():
        return
    code = checkout(folder, tag)
    env = dict(
        os.environ,
        HOLOD3_ROOT=str(code),
        PYTHONPATH=str(code),
        HF_HUB_OFFLINE="1",
        YOLO_CONFIG_DIR=str(folder / "yolo"),
        MPLCONFIGDIR=str(folder / "mpl"),
    )
    verify = "import holod3; print(holod3.__version__, holod3.__file__)"
    build = subprocess.check_output([sys.executable, "-c", verify], cwd=code, env=env, text=True).strip()
    version = "0.3.0" if tag == PITCH_BUILD else tag[1:]
    if build != f"{version} {code}/holod3/__init__.py":
        raise ValueError(f"Wrong release imported: {build}")
    config = folder / "data" / case / "test" / f"{view}.yaml"
    cmd = [
        sys.executable,
        "-m",
        "holod3.cli",
        "infer",
        "--acquisition",
        str(config),
        "--run-dir",
        str(out / "run"),
        "--limit",
        "0",
        "--no-visualization",
        "--preset",
        preset,
    ]
    if tag in ("v0.3.0", PITCH_BUILD):
        cmd += ["--detector", detector]
    print("Run", case, method, tag, preset, view, flush=True)
    with (out / "cli.log").open("w") as f:
        start = time.perf_counter()
        subprocess.run(cmd, cwd=code, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        wall = time.perf_counter() - start
    summary = json.loads((out / "run/pipeline_summary.json").read_text())
    with (out / "run/frame_stats.csv").open() as f:
        images = list(csv.DictReader(f))
    if sorted(int(Path(x["file"]).stem) for x in images) != list(range(1, TEST_FRAMES + 1)):
        raise ValueError("Incomplete batch")
    timing = dict(
        seconds=wall,
        frames=TEST_FRAMES,
        commit=COMMITS[tag],
        seconds_per_frame=wall / TEST_FRAMES,
        steps=[(s["step"], s["elapsed_sec"]) for s in summary["steps"]],
    )
    print(case, method, round(wall / TEST_FRAMES, 3), "s/frame", flush=True)
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    a = p.parse_args()
    verify_data(a.folder / "data")
    for method in a.methods:
        for case in cases_for(method):
            run(a.folder.resolve(), method, case)
