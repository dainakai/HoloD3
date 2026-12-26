# Experimental radial depth and area estimation

The `radial-area` preset uses the existing detector with a compact plane ranker and an area model trained on locally refocused images. It uses PyTorch for both reconstruction models and chooses CUDA when available. The original presets remain available.

The sampling constraints below describe the original models in their training units. For the complete five-file phase-overlap estimator, the optional [scaled preset](optical-scaling.md) converts between those units and the acquisition. Standalone radial, area and frame-correction presets keep their original restrictions.

## Run the preset

Install the [production detector](../README.md#one-frame-quick-start) and place the two trusted experimental weights in `models/experimental/depth-radial.pt` and `models/experimental/diameter-refocused.pt`. The production manifest does not include these weights. You can also point `--depth-primary-weights` and `--diameter-weights` to separate files.

```bash
uv run holod3 config --preset radial-area
uv run holod3 demo --preset radial-area --limit 1 --run-dir runs/demo-radial
```

The model expects 64 × 64 crops at 10 µm per pixel and a 100 µm axial grid. The coarse interval must match the checkpoint. The development acquisition uses two cameras, 0.6328 µm illumination, three phase-retrieval iterations and 1,024 planes. Other optical conditions and non-spherical objects need independent validation.

The pipeline detects eight frames per batch with four image-loading workers. It disables cuDNN convolution benchmarking for detection to reduce first-batch overhead. Selecting different GPU kernels can change a few detections near a threshold. Set `runtime.detector_cudnn_benchmark` to `true` in a custom configuration to enable tuning, for example when measuring throughput on a long acquisition.

## How the depth estimate is computed

1. Reconstruct every eighth plane, including the final plane. A 1,024-plane acquisition yields 129 candidates. For each detection use the same mean-padded intensity crop centred at the measured ROI as in the [refined presets](refinement.md).
2. Compute angular means, standard deviations and first- and second-harmonic magnitudes in 16 annuli of width two pixels. The 64 features describe radial brightness, variation within a ring and angular asymmetry. The network also receives eight measured properties of the detector box, ROI and confidence. The auxiliary diameter output helps train the ranker.
3. A shared network compares adjacent planes using their feature differences. Each block retains its last field until the next block supplies the right neighbour. Only that boundary field, the current block and one winning complex patch per particle are needed. Ties favour the earlier plane. A frame with no finite score for a particle raises an error.
4. A disk-versus-annulus contrast selects an aperture at the winning plane. [Local propagation](../src/detection/local_focus.py) estimates a fractional peak and reconstructs the crop used by the area model. The existing large-box safeguard is applied to the diameter.

The output preserves the one-based `slice` and `slice_refined` convention. `z_um` is measured from the first reconstructed plane. `depth_um` includes the acquisition offset. The `coarse_score` and `model_score` fields are raw neural scores at the selected coarse plane. They are not calibrated probabilities. Use the model fingerprints and `depth_method` to distinguish the scoring methods. The optional CUDA graph wrapper for the older per-crop scorer and the secondary depth router are disabled.

## Complex-field refinement

With `reconstruction.depth_scorer: complex`, the depth checkpoint contains the radial ranker and a second network trained on its candidate planes. Set `models.depth_primary` to the combined `complex_depth_v1` checkpoint and use its trained `reconstruction.slice_step`. Keep the same local refinement, routing and PyTorch settings as the radial preset. This model requires 0.6328 µm illumination in addition to the pitch and axial sampling above.

By default the sweep identifies up to three high-scoring planes per detection, greedily excluding neighbours within 1,600 µm of each previous choice. If one such interval contains at most B sampled planes, the third choice must be among the first 2B + 1 raw scores. This bounds the number of 96 × 96 complex patches retained per particle even when the last depth step is shorter. When fewer than three choices are available, only the available ones can win.

The second network always examines the leading candidate. It checks alternatives when the difference between the two best separated scores falls below the margin stored in the checkpoint. Each crop is phase-aligned to its own measured mean. The network compares the particle outline and centre with the detector box and the MinIP segmentation. Some checkpoints also use five local measurements of sharpness. A signed correction of up to 1,600 µm moves the chosen peak within the requested depth range. Local propagation at that position supplies the intensity crop for the diameter model.

`depth_candidate_rank` is the one-based position of the selected candidate before rescoring. `coarse_slice` and `coarse_score` refer to that candidate. `model_score` records the second network's score and `depth_quality_score` is an uncalibrated indicator in [0, 1]. The pipeline retains low-scoring detections. The core metrics record how many candidates were processed and how many particles switched to an alternative.

### Comparing alternative foci

For crowded dual-camera scenes, set `reconstruction.focus_comparison` to a `phase_pair_v1` JSON file. Both internal command-line stages accept `--focus-comparison`. This option requires the complex field cache, a coarse step of 16, 13 candidate peaks, and the exact depth, axial correction and phase area checkpoints identified by SHA-256 in the file. Omit the field or use `null` for the faster path. The phase-overlap presets enable this comparison. The production and portable-torch presets leave it off.

If the first selection has a quality logit below 6 and at least three separated planes are available, the method scores any remaining candidates. It compares the original choice to the two highest-scoring alternatives. Each candidate is refocused with the same axial model. An ensemble of 96 depth-five trees compares the mask geometry, predicted diameter and uncertainty, detector alignment and focus scores in both directions. A positive margin selects a challenger. A tie with the original keeps the original. The pipeline then measures the selected candidate in the usual per-frame batches.

`rank_before_comparison` preserves the original peak rank. `focus_compared` records whether the comparison ran. `focus_comparison_margin` is a difference of model scores and is zero for rows that skipped comparison. The final `depth_candidate_rank`, scores and quality refer to the selected peak. `focus_comparison_crops` in the metrics counts the three additional crops per comparison. The full pipeline records the comparison file's identity and SHA-256.

Two optional JSON formats include the original comparator and 128 additional trees. Set `reconstruction.focus_comparison` to one of these bundles. The second comparison runs only when the first winner's phase diameter exceeds 100 µm. The CPU reuses the three phase masks and scores each rival against that winner in both directions. No additional propagation is needed.

| Comparison bundle | Features per direction | Required margin for a switch |
| --- | --- | --- |
| `phase_pair_geometry_v1` | 149 measurements of relative position, shape, alignment and scores | Greater than 1 |
| `phase_pair_overlap_v2` | 204 measurements including mask overlap, exposed areas and how both disks fit the detection box | Greater than 2 |

The strongest rival must clear the margin for its bundle. A tie at the cutoff retains the first winner. The margins are uncalibrated scores. The same numerical value can have different meanings for the two models.

Each bundle adds `rank_before_geometry` (one-based rank after the first comparison), `geometry_compared` and `geometry_margin` (zero for skipped rows). The core reports `focus_geometry_reviews` and `focus_geometry_switches`. The existing `focus_comparison_switches` counts net changes relative to the original rank. Frame and rim corrections require a checkpoint bound to the SHA-256 of this exact bundle. Existing corrections fitted with a standalone comparison file cannot be combined with it.

The comparison keeps all detections, including those without a physical match. It can correct a distant peak or introduce a new large error. In overlapping scenes, a different peak may belong to a nearby particle. Evaluate both recovered and newly introduced errors on unchanged XY assignments. The optional mask-centroid output below is independent of this choice.

### Optional correction at the selected depth

Set `reconstruction.axial_correction` to the path of an `axial_depth_v1` checkpoint. Omit the field or use `null` to disable it. The correction requires complex depth, the exact combined depth checkpoint used for fitting, the same slice step and the same candidate limit. It is incompatible with the four-view diameter calibration. The checkpoint path resolves relative to the repository, like other model paths. Both internal command-line stages accept `--axial-correction`.

The model examines the 64 × 64 crop at the initial fractional depth. Its inputs include intensity, aligned real and imaginary fields, spatial derivatives, and four measurements from the depth and ROI stages. It predicts one shift of up to ±360 µm. The pipeline clips the result to the requested depth range and propagates the original winning complex field directly to the corrected position. The diameter model sees the new crop. This local correction cannot recover a different particle or a distant missed peak.

The one-based `slice_before_axial` records the initial fractional position. `axial_correction_um` reports the actual displacement after clipping. `slice_refined`, `slice`, `depth_um`, `z_um` and the diameter measurements use the corrected depth. The axial shift preserves the candidate rank, quality, coarse slice and both scores of the selected peak. The full pipeline includes the residual checkpoint identity, byte count and SHA-256 in the final CSV and summary.

### Optional lateral measurements

With complex depth and the phase area diameter model, set `reconstruction.phase_centroids` to `true` to append three diagnostic columns. The default is `false`. The two sensor coordinates `phase_x_px` and `phase_y_px` are the centroid of the diameter model's occupancy map in the image coordinate system. Each cell covers four input pixels per axis. Its first centre is at 1.5 pixels relative to the 64-pixel crop origin. Multiply by the pixel pitch for distances in micrometres.

`phase_mask_softness` is the sum of p(1 − p) divided by the sum of p over all mask cells, where p is the predicted occupancy. A sharp binary mask gives zero. An empty mask returns the crop centre and a value of one. This quantity describes the mask and has no calibration as a probability of detection.

Overlapping particles can pull the centroid toward a different object. The new columns preserve the detector and segmentation coordinates, reported x and y, estimated depth, final diameter and the evaluator's XY assignment. Compare lateral error on fixed pairs before evaluating changes to the matching rule.

### Optional estimates at the particle rim

Set `reconstruction.rim_correction` to a `phase_rim_v1` checkpoint path. This option defaults to `null`. Use the checkpoint's original focus comparison, Torch phase diameter, 1,024 px images and the full 1,024-plane sweep. The [single Gabor option](acquisitions.md#single-hologram-inline-gabor-mode) runs these dual-camera-trained models on a propagated zero-phase input. It has no real-data Gabor calibration. The comparison file records the matching depth, axial and diameter model hashes.

The estimator measures the complex field on the final refocused crop. The soft occupancy mask supplies the centre and radius. At 17 radial offsets from −4 px through +4 px in 0.5 px steps, it samples 64 directions and computes the mean and standard deviation of intensity and both field components. The model estimates residuals without changing the selected slice, refocusing again or modifying the original particle table columns.

| Extra column | Meaning |
| --- | --- |
| `rim_z_um` | Relative depth shifted by at most 100 µm, clipped to [0, 102300] µm |
| `rim_depth_um` | Reconstruction start in µm plus `rim_z_um` |
| `rim_diameter_um` | Final diameter shifted by at most 2.5 µm |
| `rim_applied` | True when the model can adjust both estimates |

Both estimates stay unchanged for a diameter fallback, an original phase diameter at or below 5 µm, a calibrated scale above 6 µm or a predicted rim outside the crop. With frame correction enabled, the two estimators start independently from `z_um` and `final_diameter_um`. The reported uncertainty still refers to the original phase-area measurement. Use the same detection IDs and XY matches when comparing these columns.

To score the rim predictions, run the evaluator on the same final table with `--rim-corrected`. Choose a separate output directory for each comparison. The default scores the original values.

```bash
uv run --extra train python -m src.evaluation.evaluate_pipeline \
  --dataset data/evaluation --pipeline-csv runs/rim/particles_3d.csv --out-dir runs/rim-metrics --rim-corrected
```

### Optional estimates using all detections in a frame

Set `reconstruction.frame_correction` to a `phase_frame_v1` checkpoint path on a 16-slice focus comparison configuration with `phase_centroids: true`. The default is `null`. The checkpoint identifies its parent comparison model by SHA-256. Use the full 1,024-plane sweep on 1,024 px dual-camera images. Use the same detector settings and fallback rules as for training. Changes to the detection threshold, density or optics can change the frame statistics. The internal stages also accept `--frame-correction`. Supply every detection of each selected image and keep one file per frame. The fused command requires `--final-output` and rejects positive row limits.

Two small CPU networks estimate residuals from the phase mask, geometry, focus scores, grid position and diameter uncertainty. They compute a mean and a standard deviation of learned features over the detections in each frame. They use all detections, including low-confidence rows and those without labels. Different frames never share these statistics.

The final particle table gains three columns. Original slice numbers, `z_um`, `depth_um`, `final_diameter_um`, fallback flags and uncertainty columns remain available without modification.

| Column | Meaning |
| --- | --- |
| `frame_z_um` | Relative depth after a shift of at most 120 µm, clipped to [0, 102300] µm |
| `frame_depth_um` | Reconstruction start in µm plus `frame_z_um` |
| `frame_diameter_um` | Diameter after a shift of at most 3 µm, with a 0.1 µm floor and unchanged fallback diameters |

The original uncertainty describes the phase-area prediction. Its calibration does not extend to the additional estimates. The usual evaluator continues to score the original columns. Compare both sets of estimates on the same detections in separate output directories.

```bash
uv run --extra train python -m src.evaluation.evaluate_pipeline \
  --dataset data/evaluation --pipeline-csv runs/frame/particles_3d.csv --out-dir runs/base-metrics
uv run --extra train python -m src.evaluation.evaluate_pipeline \
  --dataset data/evaluation --pipeline-csv runs/frame/particles_3d.csv --out-dir runs/frame-metrics --frame-corrected
```

### Field cache and additional candidates

The complex scorer can save the central region of each inverse FFT until the current frame is complete. This avoids repeatedly copying patches as the leading planes change. The cache is off by default. To try it, merge these fields into a configuration that already specifies a combined complex checkpoint and its matching slice step.

```yaml
reconstruction:
  depth_scorer: complex
  complex_max_candidates: 3
runtime:
  complex_field_cache_mib: 1024
```

The limit applies to the complex64 stack alone. For P sampled planes, image width N and padded width M, it requires `8 × P × min(M, N + 128)²` bytes. With 1,024 × 1,024 images, 1,536-pixel padding and 1,024 depth planes, step 12 uses 880.875 MiB and step 16 uses 658.125 MiB. Allow additional memory for FFTs, model inputs and outputs. A positive limit below the required size raises an error. Set the limit to zero and the candidate count to three for streaming. On CUDA, enabling `fused_radial_reductions` also allows normalizing only the cached square when a separate normalized IFFT plan is inactive.

With a cache, set `complex_max_candidates` to 9 or 13 to revisit uncertain predictions. The first pass uses the same margin, candidates and evaluation order as the three-candidate mode. If the selected prediction has a quality logit below 2 (a score below about 0.881), the second pass examines the remaining available peaks up to the chosen total. It skips already scored peaks. The candidate with the highest refiner score wins. This may change depth and diameter in either direction. Use a separate validation set when choosing a mode.

The two lower-level pipeline scripts accept `--complex-field-cache-mib` and `--complex-max-candidates`. For the public CLI, use a YAML preset. In `fused_depth_slice_metrics.json`, check `complex_field_cache_bytes`, `complex_scale_central`, `complex_max_candidates` and `complex_candidates_scored` to confirm the effective settings and work done.

### Phase-aware particle diameter

For a combined complex depth checkpoint, you can use a separate `phase_area_diameter_v1` checkpoint in `models.diameter`. Select the Torch diameter backend and leave `reconstruction.diameter_calibration` unset. The model format activates the extra channels. Existing intensity checkpoints keep their usual input. The phase model is experimental and uses the same sampling and optical assumptions as the complex depth model.

After depth selection, the local inverse transform already contains the wave at the fractional focus. The diameter model receives measured intensity, real and imaginary parts aligned to the mean phase in the valid crop, and a fixed radius map. Outside the sensor each channel uses its own mean padding. Intensity uses 8-bit precision between 0 and 1. Both signed field components are rounded in units of 1/120 and clipped at ±127 units. The model estimates area on a 16 × 16 grid. Recentring uses the original floating-point intensity. Depth selection and the large-box diameter fallback remain unchanged.

The optional cache reads just 64 × 64 samples for a candidate that needs no sharpness scan. The winner still uses the full 96 × 96 patch for propagation. Enabling phase diameter requires no additional reconstruction planes. Check `slice_diam_estimator` in the CSV and `diameter_estimator` in the fused metrics. Uncertainty is calibrated for the network prediction before any large-box substitution. Validate it separately under new optical conditions.

## Optional runtime settings

Enable either setting independently in the `runtime` section of the YAML configuration or through the Python API. Both default to `false`.

```python
from holod3 import HoloD3Pipeline, PipelineConfig

config = PipelineConfig.preset("radial-area").with_runtime(
    inline_stages=True, fused_radial_reductions=True,
)
pipeline = HoloD3Pipeline(config)
```

`inline_stages` runs detection, ROI measurement and depth/diameter estimation in the same pipeline worker. The Python application that started the pipeline remains isolated. Sharing one worker saves interpreter and CUDA initialization time, especially on short acquisitions. The pipeline keeps separate workers when the detector and reconstruction use different devices or either model uses a TensorRT backend. Check the effective settings in the pipeline metrics.

`fused_radial_reductions` supports the radial and complex scorers. The public pipeline enables this option only on CUDA. A pipeline using a CPU device continues to use PyTorch reductions. The complex scorer can use a GPU warp per detection to retain candidates. Larger tables that exceed the warp size use the PyTorch implementation.

The lower-level `src/detection/depth_and_slice_fused.py` command accepts `--fused-radial-reductions` with `--depth-scorer radial` on a CUDA device. This option requires the GPU dependencies and is off by default. It reduces each complex field directly to 64 measurements per detection and computes the local gradient scores in a second CUDA kernel. The implementation uses the same annuli, border padding, aperture and propagation grid as the PyTorch path.

In the complex pipeline, the same option also prepares the 64 px input channels for spatial depth, axial correction and phase diameter on CUDA. The kernels write the normalized values and radius map directly into the existing convolution layout. For axial correction they also compute the Laplacians and phase flux, replicating edge pixels. The quantization steps and model weights are unchanged. Training and ordinary model calls use PyTorch. The metric `fused_input_rows` counts crops processed for each head, including alternative focus candidates.

The CUDA path also reuses the Torch carrier estimate and combines phase rotation, round-to-even quantization and channel packing in one kernel. The spatial scorer receives two byte channels. After refocusing, the axial and phase models receive intensity and the same two channels decoded to floating point. The metric `fused_wave_rows` records the two batch totals.

With in-place propagation, the complex field cache and fused radial reductions, the depth scan can read a quadrant of a symmetric transfer function. The first use of each plane spacing checks both mirror symmetries and compares the complex product bit for bit against Torch. A failed check retains the full Torch transfer. The cache holds at most two spacings for a single run. The depth metrics report the number of accelerated steps as `quadrant_depth_steps`.

With the same field cache, fused radial kernels can gather just the 64 px aperture and its validity mask for the spatial ranker. The kernel applies the mask before the original Torch reduction for carrier alignment. Local refocusing reads the entire 96 px field with its propagation halo. The depth metrics count both operations in `cached_crop_rows`. The valid pixel count is shared by all candidates and refocusing passes of a detection within a frame. After propagation, a single kernel extracts masked complex samples and intensities. Torch reduces both in the original order before the alignment kernel fills missing pixels. The metric `fused_aperture_rows` counts those refocused crops, including alternate candidates.

For fractional refocusing, the fused CUDA path multiplies each 96 × 96 spectrum by its phase shift in one pass. The forward FFT of each winning field can serve both axial passes within the same frame. Up to 1,024 detections use this optimization, with at most 72 MiB of retained spectra. Larger frames keep the existing per-batch FFT schedule. `fused_shift_rows` counts the shifted spectra, including those for alternative candidates. `shared_fft_rows` counts the forward transforms saved on the second axial pass.

For a paired check, run the same ROI CSV and checkpoints with and without this option in separate run directories. Check `fused_radial_reductions` in `fused_depth_slice_metrics.json` and compare `coarse_slice`, `slice_refined` and `final_diameter_um` by `row_id`. Floating-point summation order differs between the two implementations. Nearly uniform rings and near-tied peaks are especially sensitive.

## Train on a labelled acquisition

Training requires the `train` dependency extra and independently labelled simulated holograms. Use the same acquisition and ROI order for preprocessing and label matching. The example assumes a prepared dataset with `acquisition.yaml`, `truth/particles.csv` and `truth/xy_rois.csv` in the evaluation format. Use a fresh output directory for each command.

```bash
uv run --extra train holod3 infer --preset portable-torch \
  --acquisition data/example/acquisition.yaml --limit 0 \
  --run-dir runs/example-inputs --stop-after-preprocessing
uv run --extra train python -m scripts.prepare_radial_profiles \
  --dataset data/example --splits data/example/splits.csv \
  --rois runs/example-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --output runs/example-radial-profiles
uv run --extra train python -m scripts.train_radial_depth \
  --manifest runs/example-radial-profiles/manifest.csv \
  --slice-step 8 --width 96 --steps 12000 --seed 613 \
  --output runs/example-radial-fit
```

The split CSV contains two columns, `frame` and `split`. Each zero-based acquisition frame may appear once with value `train` or `valid`. Omit final evaluation frames entirely. Keep related images together by source acquisition, including any frames used to train the diameter model. The trainer checks duplicate primary-image digests and verifies profile hashes. It accepts multiple manifests after `--manifest`.

The extractor matches detector centres to truth within 8 px using a one-to-one assignment. It saves profiles every four planes, plus the final plane. The trainer subsamples that grid and optimizes a soft axial classification objective with a penalty for distant peaks and an auxiliary size loss. It records validation scores, selected training step and sampling interval. The checkpoint in `best.pt` can be loaded with `--depth-primary-weights` when using a matching slice step.

Validation during training measures the coarse choices. Always measure the locally refined predictions as a separate step. Compare candidates on identical detection rows first, then run the complete pipeline to measure detection recall, runtime and any changes in correspondences. Estimate accuracy only on matched particles and report how many did not match. The example describes training with your own data. The internal development images and their derived training archives are not included.

### Train the complex-field refiner

Use a second labelled acquisition for the refiner. Produce its detector input with the same preprocessing settings as the first stage. The example below uses an eight-slice ranker from the preceding example. For a different interval, use that interval in both stages.

```bash
uv run --extra train holod3 infer --preset portable-torch \
  --acquisition data/refiner/acquisition.yaml --limit 0 \
  --run-dir runs/refiner-inputs --stop-after-preprocessing
uv run --extra train python -m scripts.prepare_radial_profiles \
  --dataset data/refiner --splits data/refiner/splits.csv \
  --rois runs/refiner-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --output runs/refiner-radial-profiles
uv run --extra train python -m scripts.prepare_complex_profiles \
  --dataset data/refiner --profiles runs/refiner-radial-profiles/manifest.csv \
  --radial runs/example-radial-fit/best.pt --slice-step 8 \
  --output runs/refiner-examples
uv run --extra train python -m scripts.train_complex_depth \
  --manifest runs/refiner-examples/manifest.csv \
  --radial runs/example-radial-fit/best.pt --output runs/refiner-fit \
  --steps 24000 --batch 96 --seed 9981 --margin 2.5
```

Keep `best.frames.csv` beside the first-stage `best.pt`. The CSV records the parent checkpoint digest, split and primary image digest for each first-stage frame. The refiner trainer checks these records against its manifests. It rejects reuse of training images from either stage. An image used for validation in the first stage can also appear in second-stage validation. Keep all acquisitions from a single physical scene in the same split even if their pixel values differ. Exclude final test images from both stages.

The radial preparer records crop locations, box and segmentation offsets, particle IDs and digests of the acquisition and camera inputs. Recreate older profiles if these fields are missing. The complex preparer scores the stored profiles with the frozen ranker. It collects the complex field at the three highest separated peaks and writes phase-aligned 64 × 64 patches with two 8-bit channels. Use an axial range large enough for three separated peaks per detection. Each matched example needs 24 KiB for the images plus a small amount of metadata.

On training frames, the occupancy target follows the matched particle near its true depth. At a false peak it can describe another nearby disk, including a disk entirely inside a larger projection. The mask labels come from the full simulation particle table. Only particles eligible for XY matching contribute target detections. The refiner uses depth, ranking, size, centroid and occupancy losses. Rotations and reflections move the labels together with the measured centres. A third of each training batch is sampled from ambiguous detections when available.

The margin controls which radial score gaps trigger the comparison of alternatives during validation and inference. Keep it fixed before final evaluation. The trainer selects a checkpoint using validation depth MAE, median, 95th percentile, errors over 5 mm and small-particle MAE. It uses a pooled validation set across manifests. Training initially loads the examples in host memory. When sufficient CUDA memory is available it moves the fitting set to the GPU. Reduce the batch size if the model and activations exceed the remaining device memory.

The combined `runs/refiner-fit/best.pt` contains both depth networks and the margin. Use it with `reconstruction.depth_scorer: complex` and the matching slice interval. The separate diameter checkpoint still controls final particle size. Labelled profiles and optimizer data are unnecessary at inference. The training example covers the spatial refiner without an optional sharpness scan. It uses your own acquisitions and does not reproduce the specific internal data mix used in the development benchmarks.

### Train the phase diameter model or the axial correction

Use new labelled two-camera simulations for diameter fitting. Split by scene before training and reserve independent scenes for final evaluation. Generate the detector CSV using the same settings as the depth model. The following example uses the eight-slice refiner above, a full axial sweep and up to 13 candidates. At this interval the preparer stores 129 fields for 1,024 planes. A 1,536 MiB budget covers these fields on a 1,024 px sensor. The default 1,024 MiB budget suffices at steps 12 and 16 for this sensor.

```bash
uv run --extra train holod3 infer --preset portable-torch \
  --acquisition data/phase/acquisition.yaml --limit 0 \
  --run-dir runs/phase-inputs --stop-after-preprocessing
uv run --extra train python -m scripts.prepare_phase_diameter \
  --dataset data/phase --splits data/phase/splits.csv \
  --rois runs/phase-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --depth-checkpoint runs/refiner-fit/best.pt --slice-step 8 \
  --max-candidates 13 --cache-mib 1536 --output runs/phase-examples
uv run --extra train python -m scripts.train_phase_diameter \
  --manifests runs/phase-examples/manifest.csv \
  --exclude-manifests runs/example-radial-profiles/manifest.csv runs/refiner-radial-profiles/manifest.csv \
  --output runs/phase-fit --steps 12000 --batch 192 --seed 7191
```

The preparer runs the frozen depth model on every detection in the original frame order. Only then does it pair detections with labels within 8 px. It stores intensity and both aligned field components at the predicted fractional depth, using 12 KiB per matched particle. The diameter label, disk centre and depth error supervise training. The model sees only the measured channels and a fixed radius map. Add `--fused-radial-reductions` to preparation for the optional CUDA implementation with the GPU dependencies installed.

Each input manifest lists the training and validation assignments, camera file hashes, profile hashes and depth settings. Pass all prior image manifests to `--exclude-manifests` to check for exact frame reuse across stages. The trainer checks both cameras across the supplied phase manifests and verifies the saved crop files before fitting. Hash comparisons cannot detect different recordings or renderings of the same scene.

Pass `--initial` with an area diameter checkpoint to initialize the extra channels at zero, or with a phase diameter checkpoint to continue fitting. Without it the model starts from random weights. The training objective combines diameter error, a disk occupancy target and a scale estimate. The loss downweights particles whose focus is off by more than 800 µm. The trainer scores all validation matches before the large-box fallback and keeps the lowest diameter MAE, including the initial weights. The saved uncertainty multiplier uses the 68.27th percentile of the absolute standardized log residual on these validation frames. Always check calibration on separate data before interpreting the scale on a new acquisition.

Use `best.pt` in `models.diameter` with the matching complex depth checkpoint. For an additional training stage, pass the previous `best.pt` to `--initial`, choose a new output directory and set the new schedule, for example `--steps 24000 --lr 0.00016 --fp32-steps 6000 --eval-every 2000`. The optimizer restarts. The script samples training particles uniformly and fits on your supplied data. It does not reconstruct the internal camera mix or the exact checkpoint-selection procedure used in the development experiments.

#### Fit a local depth residual

Use the same preparation command on a fresh set of independent scenes. With no `--axial-correction`, each profile also contains four measured features and the shift limits at the predicted plane. Recreate older profiles missing these fields. Label the fitting and model-selection frames `train` and `valid` respectively. Keep all final evaluation images outside these manifests.

```bash
uv run --extra train python -m scripts.train_axial_correction \
  --manifests runs/phase-examples/manifest.csv \
  --exclude-manifests runs/example-radial-profiles/manifest.csv runs/refiner-radial-profiles/manifest.csv \
  --output runs/axial-fit --steps 16000 --batch 192 --seed 631925
```

The target is true depth minus estimated depth. Every third update includes a random defocus of up to ±160 µm, with corresponding adjustments to the offset and target. The loss uses a clipped depth residual and an auxiliary log-diameter target for matches within 800 µm. Model selection includes all validation matches and the uncorrected initial model. For each manifest the score is 0.55 times the mean absolute error capped at 800 µm per particle, plus 0.25 times the median absolute error and 0.20 times one third of the 95th percentile. Each manifest containing validation examples has equal weight. Inspect the full MAE and count of errors over 5 mm in `curve.jsonl` separately.

Set `reconstruction.axial_correction` to `runs/axial-fit/best.pt` to evaluate the selected weights. To train a new diameter model at corrected depths, run `scripts.prepare_phase_diameter` on separate images with `--axial-correction runs/axial-fit/best.pt` and a new output directory. Pass the correction training manifests to `--exclude-manifests` as well. The diameter trainer checks the correction fingerprint across its input manifests. Corrected profiles are ineligible for fitting another axial correction.

#### Train the optional focus comparison model

Start from a **16-slice** complex model, its axial correction trained with 13 candidates and a phase area diameter model. Use scene-disjoint, labelled camera pairs acquired with the same optics. Keep the final test set separate. The following example assumes a full-sweep detector CSV and a split file with columns `frame` and `split` (`train` or `valid`). Pass all earlier training manifests containing camera hashes to `--exclude-manifests`.

```bash
uv run --extra train --extra gpu python -m scripts.prepare_focus_pairs \
  --dataset data/comparison --splits data/comparison/splits.csv \
  --rois runs/comparison-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --depth-checkpoint runs/complex16/best.pt --axial-correction runs/axial16/best.pt \
  --diameter-checkpoint runs/diameter16/best.pt --fused-radial-reductions \
  --output runs/comparison-profiles
uv run --extra train python -m scripts.train_focus_pairs \
  --manifests runs/comparison-profiles/manifest.csv \
  --exclude-manifests runs/complex16-profiles/manifest.csv \
    runs/axial16-profiles/manifest.csv runs/diameter16-profiles/manifest.csv \
  --depth-checkpoint runs/complex16/best.pt --axial-correction runs/axial16/best.pt \
  --diameter-checkpoint runs/diameter16/best.pt --output runs/comparison-fit
```

For CPU preparation, omit `--extra gpu` and `--fused-radial-reductions`, and add `--device cpu`. Keep the preparation settings identical across manifests. The preparer scores the frame in detector order before using labels. It matches all detections within an 8 px gate, then retains matches with a quality logit below 6 and at least four alternative peaks. The files contain measurements for the original focus and four alternatives. They use one-based coarse slice numbers and physical depths in µm.

The trainer checks camera and profile hashes and verifies the three parent models. It compares each alternative with the original peak when exactly one of them lies within 800 µm of the target. Each comparison contributes both orderings. Training uses a pinned scikit-learn version to export 96 shallow trees. At validation the trainer checks the exported scores in both directions, then applies the inference rule with the two strongest alternatives. The metrics in `report.json` cover only eligible matches, before the final diameter fallback. Measure performance separately on all detections and on independent, complete acquisitions.

Set `reconstruction.focus_comparison` to `runs/comparison-fit/pair.json` with the same three parent checkpoints. Inference needs only the JSON trees and their parent models. It has no dependency on scikit-learn.

#### Train the optional relative mask comparison

For a second pass over the same three foci, collect a separate set of labelled simulations. Include crowded images and camera variation. Use the standalone comparison checkpoint from the preceding step and its three parent models. Preserve detector order. Supply disjoint train and validation frames and exclude the source images used for any of the four earlier models.

```bash
uv run --extra train --extra gpu python -m scripts.prepare_focus_geometry \
  --dataset data/geometry --splits data/geometry/splits.csv \
  --rois runs/geometry-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --depth-checkpoint runs/complex16/best.pt --axial-correction runs/axial16/best.pt \
  --diameter-checkpoint runs/diameter16/best.pt --focus-comparison runs/comparison-fit/pair.json \
  --fused-radial-reductions --output runs/geometry-profiles
uv run --extra train python -m scripts.train_focus_geometry \
  --manifests runs/geometry-profiles/manifest.csv \
  --exclude-manifests runs/complex16-profiles/manifest.csv runs/axial16-profiles/manifest.csv \
    runs/diameter16-profiles/manifest.csv runs/comparison-profiles/manifest.csv \
  --depth-checkpoint runs/complex16/best.pt --axial-correction runs/axial16/best.pt \
  --diameter-checkpoint runs/diameter16/best.pt --focus-comparison runs/comparison-fit/pair.json \
  --output runs/geometry-fit
```

The commands above build the 149-feature bundle. For the 204-feature `phase_pair_overlap_v2` bundle, add `--mask-overlap` to both `prepare_focus_geometry` and `train_focus_geometry`. Use a fresh output directory for each model and keep feature sets separate across manifests.

The preparer uses the original ROI coordinates by default. To reproduce the distributed geometry model, add `--replay-csv-centres` to every preparation command. Its original training data came from a second reading of the particle CSV. The switch reproduces that rounding of the detector centres in memory for matching and relative positions. Keep the mode consistent across manifests. Inference always uses the direct ROI coordinates.

The first comparison determines the incumbent. For every eligible detection, the preparer records two rivals in both orders, with the relative positions of the masks and detector box. It assigns labels on the full image using the same 8 px gate. The trainer fits on pairs where exactly one focus is within 800 µm of the target depth. It includes all measured sizes in training. The diameter gate applies only during inference.

The exported `runs/geometry-fit/geometry.json` contains both comparisons. Set `reconstruction.focus_comparison` to that file and keep the three original parent models. The training report checks portable score agreement and counts correct signs on informative pairs. Evaluate final refocused estimates separately on all matched particles. To fit additional frame or rim corrections, use this exact bundle in the following steps and exclude the geometry training and validation manifests.

#### Train the optional frame correction

Keep the comparison, depth, axial and diameter checkpoints frozen. Run the paired model with phase centroids on fresh labelled simulations from the same optical setup. Disable `reconstruction.frame_correction` in the input preset. Keep all detector rows, including unmatched detections. Use the full camera sequence so the CSV frame numbers agree with the acquisition. Assign each scene to a single split before fitting. The split CSV contains zero-based `frame` and `split` (`train` or `valid`) columns.

```bash
uv run --extra train --extra gpu holod3 infer --preset configs/inference/my-paired.yaml \
  --acquisition data/frame/acquisition.yaml --limit 0 --no-visualization --run-dir runs/frame-inputs
uv run --extra train python -m scripts.prepare_frame_correction \
  --dataset data/frame --run-dir runs/frame-inputs --splits data/frame/splits.csv \
  --focus-comparison runs/comparison-fit/pair.json --output runs/frame-profiles
uv run --extra train python -m scripts.train_frame_correction \
  --manifests runs/frame-profiles/manifest.csv \
  --exclude-manifests runs/complex16-profiles/manifest.csv runs/axial16-profiles/manifest.csv \
    runs/diameter16-profiles/manifest.csv runs/comparison-profiles/manifest.csv \
  --focus-comparison runs/comparison-fit/pair.json --output runs/frame-fit
```

Replace `my-paired.yaml` with your own comparison configuration. For a run of the internal fused stage, supply the originating detector counts with `--frame-stats path/to/frame_stats.csv`. The preparer checks these counts against the particle table. Each file stores the measured inputs for one entire frame, the baseline predictions and labels for matches within 8 px. Unmatched detections have missing targets. Their features contribute to the frame statistics. Only matched rows contribute to the loss, with fallback rows excluded from the diameter loss.

Pass all earlier manifests to check camera file hashes for reuse. Use a separate manifest per validation condition, such as two different camera noise distributions. The trainer uses a batch of 12 complete frames, AdamW and a cosine schedule over 4,500 updates. It checks the full-strength context model every 500 updates. Each target uses its own best eligible step. An eligible step lowers pooled MAE by at least 0.15 µm for depth or 0.004 µm for diameter. The upper endpoint of the paired 95% bootstrap interval for the change must be negative. Each validation manifest must also have non-increasing MAE and non-increasing counts above the target's outlier threshold (5 mm for depth, 20 µm for diameter).

The trainer writes `curve.jsonl` and `report.json`. When both targets qualify, it also writes `best.pt` with the selected parameters, feature order and comparison checkpoint hash. It uses no optimizer state at inference. Set `reconstruction.frame_correction` to this file and evaluate both original and corrected columns on independent acquisitions. The selection intervals serve as training diagnostics. Report independent test results separately.

#### Train the optional rim correction

Use the same frozen depth, axial and phase-area checkpoints as the focus comparison. Prepare labelled axial crops with the 16-slice configuration. For each manifest, keep the detector CSV that supplied the original frame and row order. Reserve separate camera pairs for evaluation before choosing the training and validation frames.

```bash
uv run --extra train --extra gpu python -m scripts.prepare_phase_diameter \
  --dataset data/rim --splits data/rim/splits.csv \
  --rois runs/rim-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --depth-checkpoint runs/complex16/best.pt --axial-correction runs/axial16/best.pt \
  --slice-step 16 --max-candidates 13 --cache-mib 1024 --fused-radial-reductions \
  --output runs/rim-profiles
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 uv run --extra train python -m scripts.train_rim_correction \
  --manifests runs/rim-profiles/manifest.csv \
  --rois runs/rim-inputs/_work/depth_diam/tracks_with_diameter.csv \
  --exclude-manifests runs/complex16-profiles/manifest.csv runs/axial16-profiles/manifest.csv \
    runs/diameter16-profiles/manifest.csv \
  --focus-comparison runs/comparison-fit/pair.json --diameter runs/diameter16/best.pt \
  --output runs/rim-fit --device cpu
```

Use a separate manifest for each validation condition and list the matching ROI files in the same order. The trainer verifies the parent models, original detector tables, source cameras and saved profile hashes. Supply prior camera manifests to exclude images already used by the frozen crop models. The crop input comes from axial refocusing before any peak changes. Check transfer to the final refocused crops on held-out frames after fitting.

Each update uses 384 eligible matched detections. The trainer minimizes smoothed absolute depth and diameter errors and compares five checkpoints over 5,000 updates. For each target it checks every validation manifest for lower MAE, no increase in MAE below 75 µm diameter and no increase in the count of errors above 5 mm for depth or 20 µm for diameter. The pooled improvement must reach 0.5 µm for depth and 0.01 µm for diameter. The upper end of a paired 95% bootstrap interval for the change in MAE must be negative. The bootstrap resamples complete frames.

Inspect `curve.jsonl` and `report.json` in the output directory. When both targets qualify, `best.pt` contains the selected weights, feature order and focus comparison hash. Use this path for `reconstruction.rim_correction`. Compare the resulting columns on all matched particles, including rows for which the correction stayed off.

For an experimental ensemble, add `--steps 15000 --seed 164320 --ensemble-seed 481605 --fit-threads 2` to the training command above. The trainer averages the bounded corrections from both terminal networks before validating the estimates. It only exports a checkpoint when both targets qualify. Keep the focus comparison file unchanged for inference.

Two optional views use the same 64 directions at each of the 17 radii. Add at most one of these flags to the ensemble command.

* `--cosine-ensemble` adds two networks using the orthonormal DCT-II of the six radial mean and deviation curves.
* `--shape-ensemble` adds two networks using the DCT-II of those six curves and nine more. For each of intensity, real part and imaginary part, it measures the amplitude of the first and second angular harmonics and the signed cosine coefficient of the fourth harmonic. The 26 mask fields remain unchanged.

Both modes average the two pairs of estimates equally and leave the original eligibility and fallback rules in place. The outputs use the same `rim_z_um` and `rim_diameter_um` columns. Evaluate new weights on separate acquisitions before enabling them.

#### Flag measurements for review

A separate CPU command reads a complete paired-focus run with a matching rim correction and writes one score per detection. The input must use the two-camera configuration, 16-slice coarse spacing, 13 focus candidates and the same detector, depth, axial, phase diameter, focus comparison and rim checkpoints as the scorer. The command checks the six SHA-256 digests in the run summary and in every particle row. It also compares per-frame counts and filenames. The output path must be new. Switching the focus comparison or rim checkpoint also requires a new quality model. A quality file fitted on `phase_pair_v1` cannot score `phase_pair_overlap_v2` outputs.

```bash
uv run python -m scripts.score_measurement_quality \
  --run-dir runs/example --model models/measurement-quality.json --out runs/example-review.csv
```

Use the original order or join by `frame`, `file` and `row_id`. A lower `measurement_quality` score indicates a higher priority for inspection. The training event requires a unique assignment to a visible particle within 8 px, absolute error at most 800 µm for `rim_z_um` and at most 5 µm for `rim_diameter_um`. Unmatched detections count as failures of this event. This does not establish that they are false detections. The flag `review_recommended` is true for scores strictly below the checkpoint threshold. The command preserves all original estimates and detections.

The score was developed on simulations. Its calibration and warning rate may change on experimental images, especially with other noise levels or particle densities. Always report the original detection and error metrics. For a second summary of the unflagged rows, keep the initial assignments and report both the fraction of matched particles retained and the number of unmatched detections remaining. The model cannot flag missed particles.

To train a new score, keep the six upstream models fixed. Use complete runs with matching labelled acquisitions, separate from all upstream training and evaluation images. Pass one pair of paths per acquisition and use independent acquisitions for setting the threshold. Install the pinned training dependencies.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --extra train python -m scripts.train_measurement_quality \
  --train runs/train-a data/train-a --train runs/train-b data/train-b \
  --calibrate runs/cal-a data/cal-a --calibrate runs/cal-b data/cal-b \
  --out models/measurement-quality.json
```

The trainer checks for repeated images across its inputs, then fits 96 depth-limited trees on 42 measured features per row. It computes the first percentile among matched rows in each calibration acquisition using the lower order statistic and takes the smallest value across acquisitions. Reserve separate acquisitions to assess the frozen threshold. The JSON contains the tree splits, leaves, class bias, threshold, feature names, event definition and model digests. Scoring needs neither the training images nor scikit-learn.
