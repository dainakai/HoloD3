# HoloD3

[Documentation](https://dainakai.github.io/HoloD3/) · [Interactive benchmark](https://dainakai.github.io/HoloD3/benchmarks/particles/) · [Synthetic data](https://dainakai.github.io/HoloD3/benchmarks/particles/HoloD3-synthetic-v1.zip)

[![DOI](https://zenodo.org/badge/1339464549.svg)](https://doi.org/10.5281/zenodo.22125418)

HoloD3 detects particles in hologram minimum intensity projections (MinIP), estimates each particle's depth, and estimates its diameter. It supports:

- validated dual-camera phase-retrieval inference;
- single-hologram inline Gabor reconstruction;
- optional streaming temporal background removal for raw image sequences;
- optional depth and diameter fallback rules;
- direct checkpoint overrides for custom models;
- CSV output and a self-contained animated 3D scatter plot;
- CLI, Python, and trusted-local Web UI workflows; and
- checksum-verified training reproduction from private Hugging Face bundles.

Particle measurements are independent per frame. Optional background removal uses neighbouring frames to estimate illumination. HoloD3 does not perform temporal tracking.

Read [how the models turn holograms into measurements](docs/algorithms.md) and the [multi-geometry benchmark](docs/particle-benchmark.md). The benchmark compares three HoloD3 releases, the pitch correction on main and the public RIHVR implementation on the same primary images. Open [the interactive report](https://dainakai.github.io/HoloD3/benchmarks/particles/) to change the XY gate, compare error distributions and inspect individual particles.

**Diameter units on main.** Inference now converts the learned diameter and uncertainty to the acquisition pitch before the fallback rule. Remove any manual pitch factor from downstream code. The packaged regressor uses 10 µm/px as its training pitch. See [the measurements at three pitches](docs/particle-benchmark.md#sampling-and-diameter).

## What's new in 0.3.0

Choose the detector and the depth and diameter estimator independently in the CLI, Python API or Web UI. See the [release notes and benchmark limitations](docs/release-0.3.0.md).

- **Detection.** YOLO26-L remains the default. Select [HoloD3 Center](docs/center.md) for a compact, single-channel PyTorch detector or [RF-DETR Large](docs/rfdetr.md) for transformer-based detection.
- **Depth and diameter.** Compatible dual-camera acquisitions with phase retrieval automatically use [phase-overlap-i56](docs/inference.md#phase-overlap-presets) when its five reference files are installed. Single Gabor keeps the original estimator unless you request `--phase-overlap`. Use `--no-phase-overlap` to keep the original estimator in both modes. An explicit preset pins that configuration.
- **Results.** Read `rim_z_um`, `rim_depth_um` and `rim_diameter_um` for the corrected measurements. The original columns remain available. Accuracy on real Gabor images still requires calibration.

The [model guide](models/README.md) lists the separately supplied checkpoints. The production download in the quick start installs the original four models. You can also try [local refocusing](docs/refinement.md) with these models using `--preset refined-torch` or explore [radial depth scoring](docs/radial-depth.md) with separate checkpoints.

## One-frame quick start

HoloD3 targets Python 3.12 and uses [uv](https://docs.astral.sh/uv/) for a reproducible environment.

The quick start selects CUDA automatically when available. CPU execution is supported by the portable preset, but the complete 1,024-plane reconstruction is computationally expensive without a GPU.

```bash
uv sync --frozen
uv run hf auth login
uv run holod3 fetch-models --scope production
uv run holod3 verify
uv run holod3 demo --limit 1
```

The included acquisition contains real experimental raw holograms. The command writes:

```text
runs/demo/
├── particles_3d.csv       # one row per particle measurement
├── particles_3d.html      # animated, interactive 3D scatter
├── pipeline_summary.json  # optics, fallback policy, timing, and paths
├── frame_stats.csv
└── _inputs/minip/         # exact detector inputs used by this run
```

Open `runs/demo/particles_3d.html` in a browser. Process all six included frames with:

```bash
uv run holod3 demo --limit 0 --run-dir runs/experimental-demo
```

Use `--overwrite` only when intentionally replacing an existing run.

### Optional MinIP detectors

YOLO26-L remains the default. [HoloD3 Center](docs/center.md) uses grayscale MinIPs and the core PyTorch installation. [RF-DETR Large](docs/rfdetr.md) uses the RF-DETR extra. Both alternatives require a local particle checkpoint. With the corresponding files in place, run either demo.

```bash
UV_PROJECT_ENVIRONMENT=tmp/center-runtime uv run --frozen --no-default-groups \
  holod3 demo --detector center --limit 1 --run-dir runs/demo-center
uv run --frozen --extra rfdetr holod3 demo --detector rfdetr --limit 1 --run-dir runs/demo-rfdetr
```

The default uv groups install Ultralytics. The [Center guide](docs/center.md) and [RF-DETR guide](docs/rfdetr.md) show how to install either detector in a separate environment without Ultralytics. With pip, use `pip install -e .` for Center, `pip install -e '.[yolo]'` for YOLO or `pip install -e '.[rfdetr]'` for RF-DETR.

### Center with phase-overlap inference

With the Center checkpoint and five [phase-overlap files](docs/inference.md#phase-overlap-presets) installed, verify the exact combination and run the two-camera demo. These commands use a separate environment and only those six model files.

```bash
UV_PROJECT_ENVIRONMENT=tmp/center-runtime uv sync --frozen --no-default-groups
tmp/center-runtime/bin/holod3 verify --detector center --phase-overlap
tmp/center-runtime/bin/holod3 demo --detector center --phase-overlap --limit 1 --run-dir runs/center-phase
```

## Web UI

```bash
uv run holod3 web
```

Open <http://127.0.0.1:7860>, choose **Auto**, **On** or **Off** under **Phase overlap**, set a frame limit and select **Start full pipeline**. When the run finishes, the page exposes CSV, summary, log, and 3D-animation links.

The UI has no authentication and can read server-side paths. Keep it bound to `127.0.0.1`; do not expose it to an untrusted network.

## Your own acquisition

**Other sensors and optics on main.** Use a square side or `image_size_px: [width, height]` in your acquisition file. The optional `--phase-overlap` switch now adapts the depth and diameter models to your pitch, wavelength and depth range. Auto keeps its original selection policy. See [other sensors and optics](docs/optical-scaling.md) for the tested conditions, accuracy and limits. To try the 768 × 640 example with the optional Center and phase weights installed, run

```bash
uv run holod3 infer --acquisition data/demo/green/dual.yaml --detector center --phase-overlap --run-dir runs/green
```

Copy the matching template and edit every value marked for the user:

```bash
cp configs/acquisitions/dual-camera-template.yaml my-acquisition/acquisition.yaml
uv run holod3 validate-acquisition my-acquisition/acquisition.yaml
uv run holod3 infer \
  --acquisition my-acquisition/acquisition.yaml \
  --run-dir runs/my-acquisition \
  --limit 0
```

To inspect the selected model before running, use `uv run holod3 config --acquisition my-acquisition/acquisition.yaml`. The original `infer` fallback is `production` and requires TensorRT. Use `--preset portable-torch` to run the original models with PyTorch.

An acquisition file specifies relative image directories, holography mode, wavelength, sensor pixel pitch, image size, reconstruction origin, slice spacing/count, phase-retrieval distance, calibration, and optional ordered transforms. Matching file stems define synchronized frames; camera-specific directory names are not required.

If your images need an instrument-specific conversion, reference either a built-in transform or a Python function:

```yaml
transforms:
  primary:
    - function: examples/custom_transform.py:subtract_dark_offset
      kwargs:
        offset: 0.04
```

Transform functions receive a two-dimensional `float32` grayscale array in `[0, 1]` and return an array with the same contract. See [Acquisition configuration](docs/acquisitions.md).

### Background removal for raw sequences

Enable temporal background correction in `acquisition.yaml` and regenerate MinIP from the corrected holograms:

```yaml
frames:
  primary_holograms: holograms/primary
  secondary_holograms: holograms/secondary   # omit for single_gabor
  minip: null

background_removal:
  enabled: true
  window: 129
  anchor_stride: 32
```

Run the same `holod3 infer` command shown above. This also works through the Python API and Web UI. HoloD3 estimates a temporal median background for each camera, interpolates between background anchors, and corrects global, row, and column illumination offsets before transforms and calibration. Both MinIP generation and depth/diameter inference read the saved corrected holograms.

The input must be an 8-bit sequence with at least two source frames. Background estimation uses the complete acquisition even with `--limit 1`; only selected corrected frames are saved and inferred. Omit `background_removal` or leave `enabled: false` for already-corrected inputs and isolated holograms. See [background settings and outputs](docs/acquisitions.md#temporal-background-removal).

## Single-hologram Gabor mode

Try the [single-camera demo](data/demo/experimental/README.md) with the phase-overlap weights installed, or copy the template for your own images.

```bash
cp configs/acquisitions/single-gabor-template.yaml my-gabor-data/acquisition.yaml
uv run holod3 validate-acquisition my-gabor-data/acquisition.yaml
uv run holod3 infer \
  --acquisition my-gabor-data/acquisition.yaml \
  --run-dir runs/my-gabor-data \
  --phase-overlap \
  --limit 0
```

The example explicitly enables the new estimator. Omit `--phase-overlap` to keep the original Gabor path. `single_gabor` uses one intensity image per frame and initializes a zero-phase wavefront as `sqrt(intensity)`. A second camera and phase retrieval are not used.

The packaged depth and diameter checkpoints were trained on dual-camera phase-retrieval crops. Gabor execution is implemented and tested, but its scientific accuracy is not validated with those checkpoints. Use Gabor-domain checkpoints through the four weight override flags before treating measurements as calibrated results.

## Direct model use and pipeline integration

Detector only:

```bash
uv run holod3 detect path/to/minip.png \
  --output runs/detect/detections.json \
  --annotated-output runs/detect/detections.png
```

Custom checkpoints:

```bash
uv run holod3 infer \
  --acquisition my-acquisition/acquisition.yaml \
  --run-dir runs/custom-models \
  --yolo-weights path/to/detector.pt \
  --depth-primary-weights path/to/depth-primary.pt \
  --depth-fallback-weights path/to/depth-fallback.pt \
  --diameter-weights path/to/diameter.pt
```

Python API:

```python
from holod3 import HoloD3Pipeline

pipeline = HoloD3Pipeline()  # phase_overlap=True also enables the update on Gabor
print(pipeline.config_for("my-acquisition/acquisition.yaml").preset_name)
result = pipeline.run(
    acquisition="my-acquisition/acquisition.yaml",
    run_dir="runs/python-api",
    limit=0,
)
particles = result.particles()
print(result.particles_csv, result.visualization_html)
```

See [integration.md](docs/integration.md) for configuration overrides and the CSV contract.

## Reproduce training

Training images and crops are not Git objects. They are grouped by purpose in a private dataset repository and installed only when requested:

```bash
uv sync --frozen --extra train
uv run hf auth login
uv run holod3 fetch-models --scope reproduction
uv run holod3 fetch-data --scope training
uv run holod3 fetch-data --scope evaluation
uv run holod3 reproduce --stage check
uv run holod3 reproduce --stage all --dry-run
```

Run individual stages after reviewing GPU device values and storage requirements. The complete immutable command ledger is [configs/training/reproduce-production.json](configs/training/reproduce-production.json); [training.md](docs/training.md) explains every stage and expected output.

## Documentation map

- [Algorithms and models](docs/algorithms.md) explains wave propagation, detection, focus ranking and diameter inference.
- [Particle benchmark](docs/particle-benchmark.md) includes accuracy, timing, RIHVR settings and a reproducible simulation protocol.
- [Acquisition configuration](docs/acquisitions.md): directory layout, optics, transforms, and Gabor mode.
- [Inference](docs/inference.md): backends, fallbacks, output columns, and troubleshooting.
- [Web UI](docs/web-ui.md): exact browser workflow and local security model.
- [Training](docs/training.md): bundle contents and complete reproduction.
- [Data](docs/data.md): what stays in Git and what is fetched from Hugging Face.
- [Architecture](docs/architecture.md): processing flow and extension points.
- [Model card](docs/model-card.md): model domains, metrics, and limitations.
- [Validation](docs/validation.md): tests and recorded smoke results.
- [Version 0.3.0](docs/release-0.3.0.md) covers detector selection, measurement changes and separate benchmark results.
- [Version 0.2.1](docs/release-0.2.1.md): output-preserving CUDA optimizations, validation, and measured performance.
- [Repository layout](docs/repository-layout.md): directory ownership, downloaded assets, and run outputs.

## Access and licensing

The HoloD3 project-specific source code and documentation are available under the MIT License. The Git-tracked experimental demo, separately downloaded model checkpoints, and private training/evaluation datasets are not covered by that license. A Hugging Face read token grants access only to approved accounts and is not redistribution permission. Never commit tokens. Review [LICENSE.md](LICENSE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistribution.
