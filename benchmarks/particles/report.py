"""Publish anonymized particle tables, audit data and the offline dashboard."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .generate import CASES, TEST_FRAMES, verify_data
from .holod3_runs import COMMITS, METHODS, PHASE, PITCH_BUILD, ROOT, cases_for
from .rihvr import RECIPES, binaries, read_blobs
from .score import GATES, associate, errors, summarize

WEB = ROOT / "docs/benchmarks/particles"
FRAMES = range(1, TEST_FRAMES + 1)


def read_holo(folder, case, method):
    run = folder / "holo" / case / method
    timing = json.loads((run / "timing.json").read_text())
    rows = pd.read_csv(run / "run/particles_3d.csv")
    stats = pd.read_csv(run / "run/frame_stats.csv")
    if not (len(rows) == stats.n_detections.sum() and timing["commit"] == COMMITS[METHODS[method][0]]):
        raise ValueError(f"Lost detections or wrong version in {run}")
    phase = METHODS[method][2] == PHASE
    converted = METHODS[method][0] == PITCH_BUILD
    if converted:
        metrics = json.loads((run / "run/fused_depth_slice_metrics.json").read_text())
        if metrics["diameter_pitch_scale"] != CASES[case]["pitch"] / 10:
            raise ValueError(f"Unexpected model pitch in {run}")
    z, d = ("rim_depth_um", "rim_diameter_um") if phase else ("depth_um", "final_diameter_um")
    summary = json.loads((run / "run/pipeline_summary.json").read_text())
    projection = summary["steps"][0].get("summary", {})
    timing["projection_method"] = projection.get("projection_method", "direct")
    timing["device"] = summary["device"]
    frames = []
    for frame in FRAMES:
        filename = f"{frame:04}.png"
        sub = rows[rows.file == filename]
        if len(sub) != stats.loc[stats.file == filename, "n_detections"].item():
            raise ValueError(f"Wrong frame pairing for {filename} in {run}")
        # Use detector centres, just as the release evaluator does. Keep an
        # explicit separate diagnostic for learned diameters outside 10 um/px.
        values = sub[["xc", "yc", z, d]].to_numpy(float)
        corrected = values[:, 3].copy()
        if not phase and not converted:
            corrected[sub.diameter_fallback_to_contrast_area.to_numpy() == 0] *= CASES[case]["pitch"] / 10
        frames.append(np.column_stack((values, corrected)))
    return frames, timing


def read_rihvr(folder, case):
    base = folder / "rihvr" / case
    oracle = json.loads((base / "oracle.json").read_text())
    best = oracle["best"]
    threshold = best["threshold"]
    frames, timings = [], []
    for frame in FRAMES:
        run = base / f"test-{frame}"
        if json.loads((run / "configuration.json").read_text()) != best:
            raise ValueError(f"Wrong RIHVR settings in {run}")
        fallback = []
        b = read_blobs(run / f"seg-{threshold}.csv", CASES[case], fallback_ids=fallback)
        if np.any(b[:, 4] < best["min_voxels"]):
            raise ValueError("Wrong native voxel filter")
        frames.append(b[:, [0, 1, 2, 3, 3]])
        record = json.loads((run / "timing.json").read_text())[str(threshold)]
        record["centroid_fallback"] = fallback
        timings.append(record)
    seconds = sum(t["inverse_s"] + t["segmentation_s"] for t in timings)
    tuning = 0.0
    calibration = []
    for index in range(len(RECIPES)):
        trial = json.loads((base / f"cal-{index}/timing.json").read_text())
        for key, receipt in trial.items():
            ids = []
            read_blobs(base / f"cal-{index}/seg-{key}.csv", CASES[case], fallback_ids=ids)
            receipt["centroid_fallback"] = ids
        calibration.append({"settings": RECIPES[index], "thresholds": trial})
        tuning += next(iter(trial.values()))["inverse_s"] + sum(t["segmentation_s"] for t in trial.values())
    return (
        frames,
        dict(
            seconds=seconds,
            frames=TEST_FRAMES,
            seconds_per_frame=seconds / TEST_FRAMES,
            native=timings,
            tuning_s=tuning,
            calibration=calibration,
            selected=best,
        ),
        oracle,
    )


def encode(truth, predictions):
    """Store the actual gate-specific assignments, including rejected predictions."""
    if not np.isfinite(predictions).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite measurements")
    indices = [associate(truth, predictions, g) for g in GATES]
    matches = [errors(truth, predictions, ix) for ix in indices]
    alternative = predictions.copy()
    alternative[:, 3] = alternative[:, 4]
    diag = [errors(truth, alternative, ix)[:, 2] for ix in indices]
    # For each prediction the last field is either one common index or five
    # assignments in gate order. Do not assume monotonic identity of matches.
    records = []
    for row, ii in zip(predictions.round(6).tolist(), np.array(indices).T.tolist(), strict=True):
        records.append([*row, ii[0] if len(set(ii)) == 1 else ii])
    return records, matches, diag


def collect(folder, partial=False):
    metrics, search, cases = [], [], {}
    for case, config in CASES.items():
        data = pd.read_csv(folder / "data" / case / "test/truth.csv")
        targets = [data[data.frame == f].sort_values("id").to_numpy()[:, 2:] for f in FRAMES]
        if any(len(t) != config["count"] for t in targets):
            raise ValueError(f"Incomplete truth in {case}")
        rows = {}
        for method in [m for m in METHODS if case in cases_for(m)] + ["rihvr"]:
            if method == "rihvr":
                if partial and not (folder / "rihvr" / case / f"test-{TEST_FRAMES}/timing.json").is_file():
                    continue
                preds, timing, oracle = read_rihvr(folder, case)
                for row in oracle["candidates"]:
                    l1, tv, it = row["settings"]
                    search.append(
                        dict(
                            selected=row == oracle["best"],
                            l1_multiplier=l1,
                            tv_multiplier=tv,
                            iterations=it,
                            **{k: v for k, v in row.items() if k != "settings"},
                        )
                    )
            else:
                if partial and not (folder / "holo" / case / method / "timing.json").exists():
                    continue
                preds, timing = read_holo(folder, case, method)
            encoded = [encode(t, p) for t, p in zip(targets, preds, strict=True)]
            rows[method] = dict(frames=[v[0] for v in encoded], timing=timing)
            for i, gate in enumerate(GATES):
                delta = np.vstack([v[1][i] for v in encoded])
                scaled = np.concatenate([v[2][i] for v in encoded])
                stat = summarize(len(data), sum(map(len, preds)), delta)
                metrics.append(
                    dict(
                        case=case,
                        method=method,
                        gate_px=gate,
                        gate_um=gate * config["pitch"],
                        seconds_per_frame=timing["seconds_per_frame"],
                        **stat,
                        pitch_diagnostic_mae_um=float(np.abs(scaled).mean()) if len(scaled) else None,
                    )
                )
        cases[case] = dict(**config, image=case + ".png", truth=[t.round(6).tolist() for t in targets], rows=rows)
    return dict(gates=GATES, cases=cases), pd.DataFrame(metrics), pd.DataFrame(search)


def export(folder, web=WEB, partial=False, hardware="the evaluation GPU"):
    web.mkdir(parents=True, exist_ok=True)
    payload, metrics, search = collect(folder, partial)
    for case in CASES:
        image = folder / "data" / case / "test/primary/0001.png"
        (web / f"{case}.png").write_bytes(image.read_bytes())
    payload["hardware"] = hardware
    metrics.to_csv(web / "metrics.csv", index=False, float_format="%.10g")
    if not search.empty:
        search.to_csv(web / "oracle.csv", index=False, float_format="%.10g")
    # A plain script tag also works under file://, with no network requests or local server.
    packed = (
        json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("]],[[", "]],\n[[").replace("</", "<\\/")
    )
    (web / "measurements.js").write_text("const BENCH = " + packed + ";\n")
    if not partial:
        meta = dict(
            evaluation_device=hardware,
            dataset=verify_data(folder / "data"),
            source=COMMITS,
            methods=METHODS,
            binaries=binaries(),
            rihvr_source="https://github.com/GRJ-Satyakama/RIHVR---Regularized-Inverse-Holographic-Volume-Reconstruction/tree/6dde4f77c0987a08a6e320cf50f90b206e8920ea",
            checkpoint_manifest="models/production/manifest.json",
            python=sys.version.split()[0],
            packages={
                k: version(k)
                for k in (
                    "torch",
                    "cuda-python",
                    "nvmath-python",
                    "numpy",
                    "scipy",
                    "polars",
                    "rfdetr",
                    "ultralytics",
                    "pandas",
                    "opencv-python",
                    "pillow",
                )
            },
            runtime={case: {m: r["timing"] for m, r in c["rows"].items()} for case, c in payload["cases"].items()},
        )
        (web / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    return metrics


def standalone(web, output):
    html = (WEB / "index.html").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="style.css">', "<style>" + (WEB / "style.css").read_text() + "</style>"
    )
    for name, path in (("measurements.js", web), ("app.js", WEB)):
        html = html.replace(f'<script src="{name}"></script>', "<script>" + (path / name).read_text() + "</script>")
    for case in CASES:
        filename = f"{case}.png"
        image = base64.b64encode((web / filename).read_bytes()).decode("ascii")
        html = html.replace('"' + filename + '"', '"data:image/png;base64,' + image + '"')
    output.write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--web", type=Path, default=WEB)
    parser.add_argument("--device-label", default="the evaluation GPU")
    a = parser.parse_args()
    export(a.folder, a.web, hardware=a.device_label)
    standalone(a.web, a.folder / "HoloD3-benchmark.html")
