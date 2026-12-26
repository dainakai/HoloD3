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
7. Evaluate the diameter model at the selected plane and convert the learned size to the acquisition pitch.
8. Optionally apply the large-particle diameter safety rule.

The pipeline writes `particles_3d.csv`, provenance, timing and an animated HTML view. No step links a particle across frames.

## Presets

Without a pinned preset, `infer`, `demo`, the Web UI and `HoloD3Pipeline()` select the estimator per acquisition. This switch controls the depth and diameter models and MinIP acceleration. The acquisition file always controls how the optical field is formed.

| Setting | Dual-camera phase retrieval with positive iterations | Single Gabor |
|---|---|---|
| Auto (omit flags) | `phase-overlap-i56` if supported and installed | Original models |
| `--phase-overlap` | `phase-overlap-i56` on the reference grid, scaled elsewhere | Same choice with zero initial phase |
| `--no-phase-overlap` | Original models | Original models |

The original preset is `production` for `infer` and Python, and `portable-torch` for `demo` and Web. Zero phase-retrieval iterations keep the original preset in Auto. Auto warns and uses the original preset if the dual-camera grid is unsupported or experimental weights are missing. Explicit On uses [optical scaling](optical-scaling.md) for other grids and requires the selected weights. Use `--preset NAME` or a YAML path to pin a configuration instead of using a switch. Existing custom depth and diameter weight overrides, explicit TensorRT selection, strict backend, CUDA graphs or depth routing keep the original models under Auto.

```bash
uv run holod3 config --acquisition data/demo/experimental/acquisition.yaml
uv run holod3 infer --acquisition path/to/single.yaml --phase-overlap --run-dir runs/single
uv run holod3 demo --no-phase-overlap --limit 1 --run-dir runs/legacy
```

In Python, pass `phase_overlap=True`, `False` or `None` to `HoloD3Pipeline`. Inspect `pipeline.config_for(acquisition).preset_name` before running. Explicit `PipelineConfig` and named presets remain fixed. The [Web UI](web-ui.md) offers the same Auto, On and Off choices.

`portable-torch` uses Torch for depth and diameter inference. It is the recommended first run because it avoids TensorRT compilation. Its `auto` device policy selects CUDA when available and otherwise selects CPU. A full 1,024-plane CPU run is valid but usually impractical; reduce the reconstruction grid for a functional CPU check.

`production` uses TensorRT FP16 for the two learned reconstruction models and refuses silent backend fallback. It requires CUDA, `torch-tensorrt`, and a compatible GPU. The first shape invocation may compile engines; later invocations are faster.

Depth and diameter state-dictionary checkpoints are loaded with PyTorch's restricted weights-only loader. Detector checkpoints can contain executable pickle data. Use only checkpoints you created or obtained from a trusted source. This warning applies especially to checkpoint paths entered in the trusted-local Web UI.

These two presets use the same detector, thresholds, model weights, reconstruction grid from the acquisition file, and fallback semantics.

The [experimental refinement presets](refinement.md) scan every fourth plane and refine depth on local complex fields. `refined` and `refined-torch` use the packaged diameter checkpoint with a matching four-view correction. `refined-area` and `refined-area-torch` use a separate, single-pass area model. The latter requires a locally installed checkpoint and 10 µm pixels. Use the matching preset when changing diameter models.

The [radial and complex depth models](radial-depth.md) use a separate checkpoint with a fixed sampling interval. With a combined complex checkpoint, you can enable a [field cache and additional candidates](radial-depth.md#field-cache-and-additional-candidates) to reduce repeated patch copies and check more possible depths for uncertain detections. Both options are disabled in the standard presets.

For complex depth, [axial correction](radial-depth.md#optional-correction-at-the-selected-depth) refines the selected depth by up to 360 µm. [Focus comparison](radial-depth.md#comparing-alternative-foci) can also switch between separated peaks using masks from the phase diameter model. It adds computation only for uncertain detections. The two settings are optional and require their matching model files.

Two optional estimators preserve the original particle columns. [Rim correction](radial-depth.md#optional-estimates-at-the-particle-rim) reads the intensity and phase around each measured particle. [Frame correction](radial-depth.md#optional-estimates-using-all-detections-in-a-frame) uses statistics from all detections in the image. Both start from the same focus comparison output. You can report either or both for a fixed-detection comparison.

### Phase-overlap presets

All four presets accept YOLO26-L (default), Center or RF-DETR via `--detector`. They require five separately supplied files in `models/experimental/phase-overlap/`. The production download omits these five files.

- `complex-mixed16.pt` and `axial-mixed16.pt` rank and refine depth.
- `area-phase.pt` estimates particle area.
- `pair-overlap.json` compares candidate foci.
- `rim-large.pt` corrects depth and diameter at the particle rim.

Run `holod3 verify --phase-overlap --detector center` to check all five files together with the Center checkpoint. Substitute `yolo` or `rfdetr` for the corresponding detector. The [reference manifest](../models/production/manifest.json) records sizes and SHA-256 digests. Inference checks the selected reference paths by default and records the actual files used. The optional quality scorer was fitted with the reference YOLO detector and requires matching model fingerprints.

Auto and the On switch choose a device automatically and use Torch and pandas when the optional CUDA kernels and Polars are unavailable. The scaled preset follows the same runtime policy. For the three original named phase-overlap presets, install the GPU and CSV extras with `uv sync --frozen --extra gpu --extra csv`.

| Preset | MinIP from camera images |
|---|---|
| `phase-overlap` | Direct reconstruction |
| `phase-overlap-i32` | Request 32-tap interpolation |
| `phase-overlap-i56` | Request 56-tap interpolation |
| `phase-overlap-scaled` | Direct reconstruction with [scaled model coordinates](optical-scaling.md) |

All four read supplied MinIP images when present. To test reconstruction, set `frames.minip: null` in either acquisition mode. Check `projection_method` and `interpolation_fallback` in the first step of `pipeline_summary.json`. The demo has supplied projections, so it exercises the estimator but does not measure reconstruction speed.

```bash
uv run holod3 config --preset phase-overlap-i56
uv run holod3 demo --preset phase-overlap --limit 1 --run-dir runs/phase-demo
uv run holod3 infer --preset phase-overlap-i56 --acquisition path/to/acquisition.yaml --run-dir runs/phase-raw
```

The three original phase-overlap presets require 1,024 × 1,024 pixels, 10 µm per pixel, a wavelength of 0.6328 µm and 1,024 planes spaced 100 µm apart. The dual-camera reference uses a 33,050 µm camera separation and starts at 80,200 µm. [Single Gabor](acquisitions.md#single-hologram-inline-gabor-mode) uses one image, starts with zero phase and skips phase retrieval. Its measurements use the same dual-camera-trained models. The summary records a `model_domain_warning` because accuracy on real single-camera data is unvalidated.

An explicitly named reference-grid phase preset uses PyTorch on the first visible CUDA device. For a CPU test, use `phase-overlap` with `--device cpu --yolo-device cpu` and install the CSV extra.

Use `rim_z_um` for distance from the first plane, `rim_depth_um` for depth including the start distance and `rim_diameter_um` for diameter. The earlier columns are preserved. See [rim correction](radial-depth.md#optional-estimates-at-the-particle-rim) for the application mask and limits. Compare runs using the same projection inputs. Changing the projection can also change which particles are detected.

The `rim-large.pt` checkpoint averages corrections from two radial networks and two networks that also use angular features. Keep the five inference files together. The optional matching quality model can flag dual-camera rows for manual review after inference. The quality model and the separate frame correction remain restricted to dual-camera data.

```bash
uv run python -m scripts.score_measurement_quality --run-dir runs/phase-raw --model models/experimental/phase-overlap/measurement-quality-large.json --out runs/phase-review.csv
```

The review file preserves every detection. A flag can help prioritize inspection. An unflagged row can still have a large error, especially for fine particles. The scores have only been evaluated against simulated ground truth.

### MinIP preparation

The following optional settings apply before detection. Both are off in the original presets and enabled in the phase-overlap presets. They leave the acquisition's propagation interval and the detector input range unchanged.

```yaml
runtime:
  minip_io_workers: 4
  fuse_minip_normalization: true
```

`minip_io_workers` overlaps frame loading and PNG encoding with reconstruction. It applies to supplied MinIP images and raw camera pairs. A single pool reads at most one frame ahead per worker and queues at most one output per worker. Increase this setting only if host memory and storage throughput allow it. Zero selects serial I/O. Acquisitions with external transform plugins run serially to preserve plugin state and call order. The preparation step records the effective worker count in `pipeline_summary.json`.

`fuse_minip_normalization` asks the CUDA reduction kernel to normalize the central image directly from the unscaled inverse FFT. This avoids a full padded-field copy and scaling pass on each plane. The option applies to reconstructed MinIP images. The Torch fallback and supplied projections retain their existing computations. The depth stage has its own independent `fuse_ifft_normalization` setting.

With the same option enabled, HoloD3 can advance the spectrum to the next sampled plane during the MinIP reduction. For an even padded width it checks the actual propagation transfer for exact mirror symmetry along both axes. It also compares a trial multiplication on the current spectrum with PyTorch, bit for bit. If both checks pass, the CUDA kernel reads just one quadrant, including the zero and Nyquist frequencies. Otherwise it uses the existing full transfer and separate multiplication. Both paths use the same projection grid and slice order.

With `runtime.inline_stages: true` on a shared CUDA device, `runtime.overlap_detection_roi: true` measures the previous detector batch on the CPU while the GPU processes the next batch. The detector flushes complete frames to disk before sharing each byte offset. The measurement worker reads the same CSV records in order, so the track IDs and coordinates are unchanged. Allow the worker to read the run directory while detection is writing it. The option defaults to false. CPU, separate processes and mixed devices use sequential execution.

When YOLO detection on CUDA overlaps with ROI measurement, a worker thread imports torchvision while the main thread reconstructs MinIP images from raw camera pairs. This works with both direct and interpolated projection. Supplied projections, Center and RF-DETR skip this import step. Model setup and prediction still run on the main thread. The pipeline summary records this as `preload_torchvision`. The MinIP time includes waiting for the import, if necessary.

When overlap is active and `detection.image_load_workers` is positive, the detector prepares up to one additional batch of images while predicting the current batch. It consumes images in the original order. The raw detection summary records `image_batch_prefetch`. With prefetching, `image_load_sec_total` measures time spent submitting and waiting for images on the main thread.

During overlapped YOLO detection on CUDA, native-size contrast images use a single grayscale plane for transfer. The GPU expands the normalized values into a contiguous three-channel tensor. The detector falls back to Ultralytics preprocessing for resizing, padding and arrays with independent color channels. The raw detection summary counts the images that used this path in `single_plane_frames`. Center consumes grayscale images directly.

The pipeline summary records whether the stages overlapped. In that case the detector time includes concurrent work and the ROI step records only the additional wall time, so the two times can be added. The standalone measurement summary includes the time spent waiting for the detector.

When using `runtime.inline_stages: true` with Torch models on the same device, `runtime.wavefront_cache_mib` can retain camera wavefronts from MinIP generation for the depth stage. This avoids repeating image loading, calibration and phase retrieval. The default is zero. At 1024 × 1024, one complex64 wavefront takes 8 MiB, so a budget of 512 MiB covers the first 64 frames. Allow room on the device for these tensors in addition to the detector and depth workspaces. This budget is separate from `complex_field_cache_mib`, which caches propagated planes within a single frame.

The cache lives only for one pipeline invocation. Frames outside the budget follow the ordinary prefetch path. Supplied MinIP images, external transform plugins, preprocessing-only runs and separate processes bypass the cache. Keep the camera files and calibration unchanged during a run. Check `wavefront_cache_bytes` in the preparation step summary and `wavefront_cache_hits` in `fused_depth_slice_metrics.json`. Frames without detections do not count as hits.

To validate these options on your acquisition, use separate output directories with the same frames, detector and weights. Compare the PNGs under `_inputs/minip`, then compare detection rows and measured depths and diameters in `particles_3d.csv`. Time the `prepare_model_minip_images` step separately from the entire run.

#### Approximate MinIP for both camera modes

The original presets use direct reconstruction. Automatic phase overlap requests 56-tap interpolation. Set `runtime.interpolate_minip: true` in a separate preset to try faster, approximate projections. With `runtime.minip_interpolation_taps` at its default of 32, HoloD3 estimates interior complex fields with a 32-tap filter before taking the minimum intensity. It reconstructs the boundary planes directly. For 1,024 slices with `minip_slice_step: 2`, this computes 287 inverse FFTs and interpolates 225 planes per frame. The depth scorer still uses the original wavefront. Even a one-level change in an 8-bit projection can change detection counts or move a box enough to affect later estimates.

This option applies after either camera mode has formed a wavefront. It requires the CUDA kernels, a wavelength of 0.6328 µm, 10 µm pixels, 100 µm slice spacing, step 2, an even padded width and at least 63 projection planes. Supplied MinIP images bypass reconstruction. If the sampling, transfer, CUDA arithmetic or memory checks fail at startup, HoloD3 emits a warning and uses direct reconstruction for the run. Errors during projection stop the run.

For the 32-tap method, set `runtime.minip_interpolation_mib` to give the interpolation buffer a GPU memory budget. The default of zero keeps 64 complex64 fields. At 1024 × 1024 the 64, 128 and 256-field buffers take 512, 1024 and 2048 MiB. Larger buffers reduce repeated reads of overlapping windows. They keep the same interpolation coefficients, sampling grid and arithmetic for each output field. Setting a budget alone leaves direct reconstruction enabled.

With interpolation enabled and a positive budget, HoloD3 selects the largest supported buffer that fits the budget and the available memory after reserving space for FFT workspaces and the camera wavefront cache. It uses a larger buffer only for stacks with enough anchor fields to fill it. If even 64 fields exceed the budget, HoloD3 warns and uses direct reconstruction. These limits apply to the interpolation buffer alone.

To try the nonuniform schedule on 1,024 × 1,024 images with exactly 1,024 slices and 1,536 px FFT padding, set all three fields in the preset. The same optical constraints apply. The internal fused CLI also accepts `--minip-interpolation-taps 56` with `--interpolate-minip` and `--minip-interpolation-mib 2048`.

```yaml
runtime:
  interpolate_minip: true
  minip_interpolation_taps: 56
  minip_interpolation_mib: 2048
```

This mode computes 231 inverse FFTs per frame. It propagates two fields directly in each five-plane interior group and adds direct samples at both boundaries. Sliding windows of 56 fields reconstruct the other 281 planes. All 231 direct fields must fit at once, using 1,848 MiB in addition to the FFT workspace and wavefront cache. Insufficient buffer space or an unsupported grid triggers a warning and direct reconstruction. Supplied projections still bypass this step. This method can give different 8-bit images and detections from either direct or 32-tap reconstruction.

For 512 projection planes, the full 256-field uniform buffer and the 231-field nonuniform buffer retain every field needed for interpolation. The CUDA kernel takes the minimum over these stored fields as it reads them for interpolation. It includes unsaved boundary planes immediately. This saves memory traffic without changing the propagation grid or adding a buffer. Shorter uniform buffers still update the minimum after each inverse FFT.

Check the first step's `summary` in `pipeline_summary.json`. The `projection_method` is `direct`, `interpolated_32`, `interpolated_56` or `provided`. The same record gives `interpolation_requested`, `interpolation_fallback`, `interpolation_buffer_fields`, `interpolation_buffer_bytes`, `reconstructed_frames`, `inverse_ffts_per_frame` and `interpolated_planes_per_frame`. Compare detections by position within each frame whenever the MinIP changes. Row numbers may no longer correspond.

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

To use Polars when writing the final particle table, set `runtime.particle_csv_backend` to `polars` in the preset. Add `--extra csv` to the usual `uv sync` command to install the tested dependency. The default is `pandas`. The lower-level scripts accept `--particle-csv-backend polars` for fused final output. They keep the same frame batches for inference and postprocessing. Serialization uses buffers of at most 4096 rows and falls back to pandas for unsupported columns. The fused metrics record the requested backend and the number of rows written by Polars in `particle_csv_polars_rows`. When the detector and ROI measurement run concurrently, the same option batches raw detections in Polars and publishes each complete detector batch after flushing the CSV. The raw detection summary records the count in `polars_detection_rows`. Sequential detection and intermediate tables keep their existing writers. On shared hosts, set `POLARS_MAX_THREADS` before starting HoloD3 to limit CPU use.

With streaming enabled, the fused estimator builds the output tables once per group of complete frames. The lower-level `--stream-write-chunk-frames` setting defaults to 50. The final group can be shorter. This setting controls CSV batching and leaves the model batch sizes unchanged.

Fused inference skips intermediate depth and diameter CSVs when only the final table is retained. Set `runtime.keep_intermediate_csv: true` to keep those tables for debugging. The lower-level `depth_and_slice_fused.py` script still writes both tables by default. To skip them there, pass `--final-only` together with `--final-output`. The fused metrics record `intermediate_csv_written`. A separate hybrid-diameter stage still needs the slice CSV.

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
| `slice` | One-based reconstruction-plane index, rounded for refined estimates. |
| `slice_refined` | Continuous one-based plane position when local refinement is active. |
| `z_um` | Axial offset from slice 1 in micrometres, using the continuous position when available. |
| `depth_um` | Absolute configured reconstruction depth: `reconstruction_start_um + z_um`. |
| `diameter_um` | Contrast-area or detector-box conditioning diameter. |
| `slice_diam_pred_um` | Learned diameter at the selected slice in acquisition µm. |
| `slice_diam_sigma_um` | Model uncertainty in the same physical units as the learned diameter. |
| `slice_diam_pred_log`, `slice_diam_sigma_log` | Natural log of the diameter in µm and the corresponding log-space uncertainty. |
| `final_diameter_um` | Final estimate after the optional safety rule. |
| `diameter_method` | How the conditioning diameter was measured. |
| `depth_router_source` | Primary or fallback depth model choice. |
| `final_diameter_source` | Learned slice model or contrast-area fallback. |
| `*_checkpoint_id` | Portable semantic checkpoint identifier; external paths are reduced to a filename label. |
| `*_checkpoint_sha256` | SHA-256 of the exact detector/depth/diameter file used. |
| `*_checkpoint_bytes` | Exact checkpoint byte size. |

### Diameter units

For the intensity regressor, let `r = pixel_pitch_um / training_pixel_pitch_um`. Inference multiplies the calibrated diameter and its uncertainty by `r`, adds `ln(r)` to the predicted log diameter and preserves the log uncertainty. The large-particle rule then compares the converted diameter with the physical box size. The initial contrast measurement already uses the acquisition pitch. The standalone area head uses its 10 µm/px grid. The scaled phase preset also converts the phase area prediction and rim increments to acquisition units.

At 5 µm/px, a prediction of 80 µm with uncertainty 4 µm on the packaged model's 10 µm/px grid yields 40 µm and 2 µm. Use the CSV values directly. The fused metrics file records `diameter_training_pixel_pitch_um` and `diameter_pitch_scale`. Older checkpoints without pitch metadata assume 10 µm/px. See [training a custom regressor](training.md#diameter-model).

Versions through v0.3.0 wrote the training-grid estimate. Re-run inference for other pitches because a corrected measurement can also change the fallback decision. [Compare the measured results](particle-benchmark.md#sampling-and-diameter).

The [optional frame correction](radial-depth.md#optional-estimates-using-all-detections-in-a-frame) appends `frame_z_um`, `frame_depth_um` and `frame_diameter_um`. Use these three estimates together when comparing the correction against the original columns. Evaluation uses the original values by default.

The [optional rim correction](radial-depth.md#optional-estimates-at-the-particle-rim) appends `rim_z_um`, `rim_depth_um`, `rim_diameter_um` and `rim_applied`. The evaluator accepts either `--rim-corrected` or `--frame-corrected` per run.

The file also retains detector boxes, normalized coordinates, ROI bounds, model scores, uncertainty estimates, and checkpoint provenance. The pipeline streams the checkpoint columns into the final CSV and preserves the original measurement strings. Older releases parsed and reformatted the numbers once more, so the last decimal places and file hashes can differ.

`pipeline_summary.json` records acquisition mode and configuration hash, optical values, selected frame count, model hashes/sizes, fallback configuration, backend options, outputs, and elapsed times. Shareable metadata uses `repository:`, `acquisition:`, `run:`, or `external:` identifiers rather than embedding workstation roots. Intermediate CSV references are set to `null` when those files are intentionally removed after fusion.

## Visualization

Inference creates `particles_3d.html` unless `--no-visualization` is passed. To visualize an existing CSV:

```bash
uv run holod3 visualize runs/my-acquisition/particles_3d.csv \
  --output runs/my-acquisition/particles_3d.html
```

The HTML embeds Plotly by default and opens without a running HoloD3 server. Marker size and colour encode diameter. Each frame contains independent measurements. The viewer lists the selected columns below the plot and in the hover labels.

The pipeline and `holod3 visualize` use `auto` by default. A CSV with just one complete correction pair displays its corrected depth and diameter together. For example, rim correction displays `rim_depth_um` and `rim_diameter_um`. When both corrections are available, or when neither is available, the viewer displays the base pair. It prefers absolute depth to relative depth within each pair. Lateral coordinates stay unchanged.

Use `--estimates base`, `--estimates rim` or `--estimates frame` with `holod3 visualize` to choose a pair explicitly. In Python, pass `estimates="rim"` to `write_particle_animation`. A requested correction requires a matching depth and diameter on every row. Rendering leaves the CSV and evaluation settings unchanged.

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
