# Inference

## Processing flow

When enabled in the acquisition, [temporal background removal](acquisitions.md#temporal-background-removal) first estimates each camera's background from the full source sequence and saves corrected selected holograms. Image transforms and calibration follow this correction. Detection and depth/diameter inference share these corrected inputs.

HoloD3 processes each selected frame independently.

1. Copy the supplied MinIP or reconstruct it from raw holograms.
2. Detect particles using YOLO26-L, [HoloD3 Center](center.md) or [RF-DETR Large](rfdetr.md).
3. Measure a contrast-area region for diameter and depth conditioning. Center keeps the detected centre for the depth crop. The other detectors use the contrast centroid when available.
4. Reconstruct the configured depth planes.
5. Score every selected plane with the primary depth model.
6. Optionally route small particles through the fallback depth model.
7. Evaluate the diameter model at the selected plane.
8. Optionally apply the large-particle diameter safety rule.

The pipeline writes `particles_3d.csv`, provenance, timing and an animated HTML view. No step links a particle across frames.

## Presets

`portable-torch` uses Torch for depth and diameter inference. It is the recommended first run because it avoids TensorRT compilation. Its `auto` device policy selects CUDA when available and otherwise selects CPU. A full 1,024-plane CPU run is valid but usually impractical; reduce the reconstruction grid for a functional CPU check.

`production` uses TensorRT FP16 for the two learned reconstruction models and refuses silent backend fallback. It requires CUDA, `torch-tensorrt`, and a compatible GPU. The first shape invocation may compile engines; later invocations are faster.

Depth and diameter state-dictionary checkpoints are loaded with PyTorch's restricted weights-only loader. Detector checkpoints can contain executable pickle data. Use only checkpoints you created or obtained from a trusted source. This warning applies especially to checkpoint paths entered in the trusted-local Web UI.

Both presets use the same detector, thresholds, model weights, reconstruction grid from the acquisition file, and fallback semantics.

### CUDA execution options

Version 0.2.1 fuses central-region intensity, clipping, and minimum reduction during raw MinIP reconstruction. The CUDA implementation preserves the configured planes and complex64 propagation order. It requires the GPU extra (`cuda-python` and NVRTC); when unavailable, HoloD3 uses the original Torch implementation. A supplied MinIP image bypasses reconstruction and receives no speedup from this optimization. The first use on each device includes CUDA kernel compilation.

The production preset enables `runtime.depth_cuda_graphs`. For each frame and depth model, HoloD3 captures repeated full slice-block scoring, checks the captured output against eager execution, and replays it with new crops. It retains at most one graph per model for that frame; different shapes, including partial final blocks, use eager scoring. Capture and equality-check time are included in the depth-stage timing. Capture failure or an output mismatch emits a warning and falls back to eager execution of the **same model and precision**, retaining the strict TensorRT backend policy.

The portable Torch preset leaves graphs disabled because their setup cost can outweigh its smaller replay savings. Enable or disable them explicitly with `--depth-cuda-graphs` / `--no-depth-cuda-graphs` on `infer` and `demo`, or set the Boolean `runtime.depth_cuda_graphs` in a custom YAML. Graph buffers consume additional GPU memory. The fused-stage metrics report capture count, replay count, capture seconds, and fallback count; zero captures means the graph path did not run successfully.

```bash
uv run holod3 config --preset portable-torch
uv run holod3 config --preset production
```

### TensorRT reuse in v0.2.2

The production preset enables three additional runtime options. The portable preset and older custom YAML files that omit these keys leave them disabled.

| Runtime setting | Behavior |
| --- | --- |
| `reuse_depth_crops` | Retain each particle's best depth-search crop and use it for diameter inference, avoiding a second propagation and reconstruction pass. |
| `depth_input_reuse` | Reuse TensorRT image-input storage and fixed diameter conditioning within each frame and model. Update the image immediately before each inference batch. |
| `fuse_ifft_normalization` | Apply the inverse-FFT scale during cuFFT's final output write, removing a separate normalization pass. |

All configured depth planes, inference batch boundaries, model weights, and precisions are retained. The packaged depth models consume one image channel and one diameter scalar. Image normalization remains `(image - 0.5) / 0.25`; it is separate from IFFT normalization. Input reuse applies only to TensorRT, resets between frames/routing groups, and uses the original preparation for partial or changed block shapes.

Crop reuse preserves the depth search's routing and tie rules and the diameter model's batch order. It is automatically disabled when slice recentering is enabled or diameter inference uses per-depth batches. Reused crops can differ slightly from the former diameter pass: the depth search and the former pass reach the same plane through different floating-point multiplication histories. Eight-bit diameter preprocessing can amplify those small differences. In the six-frame release audit, depth scores and selected depths were identical; maximum final-diameter difference was about `0.45 µm`. See [validation results](validation.md#version-022-tensorrt-validation). These observed differences are not a universal error bound. Diameter crops never feed back into depth propagation or phase retrieval.

The optional normalized IFFT requires the GPU extra and compatible NVRTC/cuFFT LTO bindings. HoloD3 creates one stream-owned, out-of-place complex64 plan per core run and compares its output with Torch before the first frame. Unsupported setup or a preflight mismatch emits a warning and selects the original Torch FFT; the learned models remain on the requested TensorRT backend. Plan setup is included in core elapsed time. Execution errors after processing starts stop the run. MinIP and phase retrieval use their existing paths.

Each setting has matching `--name` / `--no-name` overrides on `infer` and `demo`. To use the former reconstruction/diameter path while retaining TensorRT and CUDA Graphs:

```bash
uv run holod3 infer \
  --acquisition my-acquisition/acquisition.yaml \
  --run-dir runs/reference-path --preset production \
  --no-reuse-depth-crops --no-depth-input-reuse --no-fuse-ifft-normalization
```

`pipeline_summary.json` records requested performance options. The fused-stage metrics report requested/effective reuse flags, `ifft_plan_setup_sec`, and `ifft_normalization_fallback`, alongside graph capture/replay counters. Inspect these fields before attributing a speedup to an optional path.

## Complete CLI example

```bash
uv run holod3 infer \
  --acquisition my-acquisition/acquisition.yaml \
  --run-dir runs/my-acquisition \
  --preset portable-torch \
  --limit 0
```

Selection options are zero-based:

- `--limit 1` processes one frame; `--limit 0` processes all selected frames.
- `--start-index N` starts at sorted frame index `N`.
- `--end-index N` ends at sorted frame index `N`, inclusive.

`--dry-run` prints the exact internal command without running it. `--overwrite` explicitly allows replacement of run outputs. `--stop-after-preprocessing` retains detector/ROI staging files and stops before depth inference. Start a new run directory when model, threshold, acquisition, or preprocessing settings change; HoloD3 does not silently reuse staging data across runs.

## Model overrides

The normal production checkpoint locations are:

| Role | Path |
| --- | --- |
| MinIP detector | `models/production/detector.pt` |
| Primary depth scorer | `models/production/depth-primary.pt` |
| Small-particle depth fallback | `models/production/depth-fallback.pt` |
| Reconstructed-slice diameter regressor | `models/production/diameter.pt` |

Use `--detector-weights`, `--depth-primary-weights`, `--depth-fallback-weights`, and `--diameter-weights` to replace them independently. The existing `--yolo-weights` option remains available for YOLO. Select [Center](center.md) with `--detector center` or [RF-DETR](rfdetr.md) with `--detector rfdetr`. A custom inference YAML may also replace paths and thresholds.

## Optional fallback rules

All fallbacks are explicit Boolean settings and may be disabled independently:

```bash
uv run holod3 infer \
  --acquisition my-acquisition/acquisition.yaml \
  --run-dir runs/no-fallbacks \
  --no-bbox-fallback \
  --no-depth-router \
  --no-diameter-fallback
```

The validated preset uses:

- **MinIP bounding-box fallback:** if contrast-area measurement cannot identify a valid component, use detector-box size and centre.
- **Depth router:** use the fallback depth scorer when the measured diameter is at most `75 µm` and the row's measurement method indicates fallback.
- **Diameter underprediction fallback:** for an average detector-box side of at least `250 µm`, use contrast-area diameter when the learned estimate is below `0.35 × box side`.

The CSV records route and source columns for every decision.

## Output contract

The main stable columns are:

| Column | Unit/meaning |
| --- | --- |
| `frame` | Zero-based selected-frame order. |
| `file` | Model-ready MinIP filename. |
| `row_id` | Stable row identifier inside the run. |
| `track_id` | Compatibility identifier unique per detection; it is not a temporal track. |
| `conf` | Detector confidence. |
| `seg_xc`, `seg_yc` | Measured centre in pixels. |
| `x_um`, `y_um` | Centre scaled by acquisition `pixel_pitch_um`. |
| `slice` | Selected one-based reconstruction-plane index. |
| `z_um` | Axial offset from slice 1 in micrometres. |
| `depth_um` | Absolute configured reconstruction depth: `reconstruction_start_um + z_um`. |
| `diameter_um` | Contrast-area or detector-box conditioning diameter. |
| `slice_diam_pred_um` | Learned diameter estimate at the selected slice. |
| `final_diameter_um` | Final estimate after the optional safety rule. |
| `diameter_method` | How the conditioning diameter was measured. |
| `depth_router_source` | Primary or fallback depth model choice. |
| `final_diameter_source` | Learned slice model or contrast-area fallback. |
| `*_checkpoint_id` | Portable semantic checkpoint identifier; external paths are reduced to a filename label. |
| `*_checkpoint_sha256` | SHA-256 of the exact detector/depth/diameter file used. |
| `*_checkpoint_bytes` | Exact checkpoint byte size. |

The file also retains detector boxes, normalized coordinates, ROI bounds, model scores, uncertainty estimates, and checkpoint provenance.

`pipeline_summary.json` records acquisition mode and configuration hash, optical values, selected frame count, model hashes/sizes, fallback configuration, backend options, outputs, and elapsed times. Shareable metadata uses `repository:`, `acquisition:`, `run:`, or `external:` identifiers rather than embedding workstation roots. Intermediate CSV references are set to `null` when those files are intentionally removed after fusion.

## Visualization

Inference creates `particles_3d.html` unless `--no-visualization` is passed. To visualize an existing CSV:

```bash
uv run holod3 visualize runs/my-acquisition/particles_3d.csv \
  --output runs/my-acquisition/particles_3d.html
```

The HTML embeds Plotly by default and opens without a running HoloD3 server. Marker size and colour encode final diameter. The frame slider and play button animate independent measurements, not trajectories.

## Common failures

### Missing private checkpoints

```bash
uv run hf auth login
uv run holod3 fetch-models --scope production
uv run holod3 verify
```

### Frame-stem mismatch

Run `holod3 validate-acquisition`. Every configured image directory must contain exactly the same set of stems.

### Out of memory

Use `portable-torch`, process fewer frames, or copy an inference YAML and reduce `runtime.depth_batch_size`, `runtime.diameter_batch_size`, and prefetch counts. The full reconstruction grid can be expensive.

### CPU-only execution

The portable preset selects CPU automatically when CUDA is unavailable. For a quick functional check, copy the acquisition YAML and temporarily reduce `optics.slice_count`; restore the scientifically required grid before measurement. The production preset never falls back to CPU.

### Gabor warning

The warning is intentional: execution support and checkpoint calibration are separate claims. Use domain-matched weights for quantitative single-Gabor measurements.
