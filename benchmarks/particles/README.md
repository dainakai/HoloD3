# Reproducing the particle benchmark

Open the [published report](https://dainakai.github.io/HoloD3/benchmarks/particles/) or the [local copy](../../docs/benchmarks/particles/index.html) from a checkout. It works offline with the adjacent CSS, JavaScript and three sample PNGs. The [results and protocol](../../docs/particle-benchmark.md) explain what each row compares. No model files are needed to read these results.

## Simulate

Run the commands below from the repository root in Bash. Use Python 3.12, NumPy, PyTorch, PyYAML and Pillow to generate images. The full comparison additionally needs the training, detector, GPU and CSV extras. Keep this run in its own directory. Use a new one for different inputs, software, weights or settings.

```bash
uv sync --frozen --all-extras
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4
B=runs/particle-benchmark
PY=.venv/bin/python
"$PY" -m benchmarks.particles.generate "$B/data" --archive "$B/HoloD3-synthetic-v1.zip"
```

To use the exact input instead, extract [the synthetic archive](../../docs/benchmarks/particles/HoloD3-synthetic-v1.zip) into `$B` in place of running the generator. Its SHA-256 is `42e11dbd57669112207f071f178324c6a7b9ef8c61b2a9a5794dd2924f266c8d`.

The original simulation used an RTX 4060 Ti. Pass `--device cpu` to generate without CUDA. FFT libraries and devices can change rounding near 8-bit quantization boundaries. Compare the input digests in [protocol.json](../../docs/benchmarks/particles/protocol.json) before assuming byte-identical images. If using the original ZIP, extract it into the fresh run directory instead of generating. Both routes create the following layout.

```text
data/
  beam.png
  manifest.json
  {fine,reference,coarse}/
    calibration/{single.yaml,truth.csv,primary/0000.png}
    test/{single.yaml,truth.csv,primary/0001.png,...,primary/0005.png}
    test/{dual.yaml,secondary/0001.png,...,secondary/0005.png}   # reference only
```

The CSV key is the pair `frame,id`. The frame number is the numeric image stem. IDs start at zero within each frame. The four data columns are `x_px,y_px,depth_um,diameter_um`. XY origin is the center of the upper-left pixel. Absolute depth is positive into the object volume from the primary plane. Calibration and test particles come from separate random streams.

## Reproduce HoloD3 runs

The three release commits and [the pitch correction](https://github.com/dainakai/HoloD3/commit/9b37f0f7f0149eedccf147c7a65d6f398a5d14a3) must be present in the local Git object database. The [model guide](../../models/README.md) describes the private production weights and the separately supplied optional detector and phase-overlap files. Use the exact [manifest](../../models/production/manifest.json) weights. If only legacy checkpoints are available, run the four matched YOLO configurations with `--methods 011 022 030 pitch-yolo`. That subset cannot regenerate the complete report.

```bash
"$PY" -m benchmarks.particles.holod3_runs "$B"
```

The runner extracts each commit into an isolated subdirectory, links local checkpoints, verifies which package was imported and invokes that release's CLI with visualization off. The environment is shared across releases. There is one fresh process per five-frame batch. `frame_stats.csv` must account for all five stems, including frames without detections. Timed results include the whole CLI process. The runner skips already completed batches.

## Reproduce RIHVR runs

Install the upstream Linux CUDA binaries from the [RIHVR project](https://github.com/GRJ-Satyakama/RIHVR---Regularized-Inverse-Holographic-Volume-Reconstruction) or [OSF distribution](https://doi.org/10.17605/OSF.IO/QWRDP). Set `RIHVR_RUNTIME` to a directory containing `lib/sparse-inverse-recon` and `lib/segmentation`. The runner searches for shared libraries in `cuda/`, `opencv/` and `system/usr/lib{,/x86_64-linux-gnu}/` there and keeps existing `LD_LIBRARY_PATH` entries. The CLI needs GNU `stdbuf`. Use paths without whitespace or percent signs for the native parameter files. Keep temporary space available for the sparse voxel CSV. The upstream binaries and weights are not redistributed.

```bash
export RIHVR_RUNTIME=/path/to/rihvr
"$PY" -m benchmarks.particles.rihvr "$B" --stage calibrate
"$PY" -m benchmarks.particles.rihvr "$B" --stage test
```

Run calibration first. The selector sees only each case's frame 0. It saves the complete search and chosen parameters in `rihvr/<case>/oracle.json`. The test stage reads those choices and refuses a completed frame with conflicting settings. Use `--cases fine`, `--cases reference` or `--cases coarse` to work on one geometry at a time. Inspect the binary hashes, native exit checks and timing caveats in the protocol. A full reference volume has over a billion voxels. Native segmentation can take minutes per image.

## Collect and inspect

```bash
"$PY" -m benchmarks.particles.report "$B" --device-label "RTX 4080 SUPER" --web "$B/tables"
```

Set the label to the actual test GPU. This reads every completed run and produces `$B/HoloD3-benchmark.html` with inline images, data, styles and scripts. It also writes the machine-readable metrics, settings and JavaScript payload under `$B/tables`. Omit `--web` only to refresh the checked-in report data. Check the CSV and protocol before committing. The HTML page requires no server or CDN.

- `metrics.csv` contains one row per case, method and gate. `pitch_diagnostic_mae_um` applies a post-hoc factor to learned sizes from the three older releases. The `pitch-*` rows already apply pitch conversion during inference and keep their measured values in both columns.
- `oracle.csv` contains one row per calibration setting. The selected row for each case has `selected=True`.
- `protocol.json` contains equipment, package versions, input hashes, Git commits, binary hashes and per-run timings.
- `measurements.js` contains truth and predictions rounded to six decimal places for display. Each prediction stores x, y, absolute depth, diameter, diagnostic diameter and its zero-based assigned truth index or −1. If the assignment differs between gates the final field is a list in gate order. The CSV summarizes unrounded data.

To recreate the static figure from the collected results, run `"$PY" -m benchmarks.particles.figure --web "$B/tables"`. Pass `--font /path/to/Helvetica.otf` to use a local Helvetica font when it is not registered system-wide.

The original run used the RTX 4060 Ti for simulation and oracle calibration, and the RTX 4080 SUPER for **all** test measurements. Calibration on a separate device overlapped some evaluations. Avoid overlapping two timed jobs on the same GPU. Only the evaluation device is used in speed comparisons.


## Optical scaling study

The [other sensors and optics study](../../docs/optical-scaling.md) compares the original Torch estimator and scaled phase overlap in a separate directory. Start with `runs/particle-benchmark/data` from the simulation or verified archive above. Install the original reconstruction weights, Center and all five phase files from the [model guide](../../models/README.md). Run from the checkout containing `phase-overlap-scaled`.

```bash
uv run python -m benchmarks.particles.optics runs/scaled-optics
```

For separate steps pass `--stage generate`, `--stage run` or `--stage score`. Use `--base path/to/data` to change the location of the original three cases. Generation writes three additional cases in `extra/`. Each has five independent primary and secondary exposures, a single shared truth table and both acquisition files. The angular spectrum renderer uses twice the longer image dimension on each axis. Each camera aperture is centered on that field. The [Green example](../../data/demo/green/dual.yaml) contains the first pair of exposures from that run.

Each method receives the same primary images for a given case and the same sensor-size setting for Center. `portable-torch` overrides `detection.use_native_size` to match the scaled preset. The two methods use the same projection planes and independent pipeline invocations. The original estimates use `depth_um` and `final_diameter_um`. The scaled estimates use `rim_depth_um` and `rim_diameter_um`. The output `runs/scaled-optics/optics.csv` has one row for each case, mode, method and XY gate. It includes the pipeline summary time per frame, repeated across gates. Compare it with the [published table](../../docs/benchmarks/particles/optics.csv). Device, runtime versions and startup overhead affect timings. The earlier release runs and RIHVR oracle belong to the original study.
