# Local focus refinement and area-based diameter estimation

These experimental presets leave the v0.2.2 defaults and production weights intact. The main result is for dual-camera phase retrieval at 10 µm/px, 100 µm between planes, 0.6328 µm wavelength and a 1,024-plane axial range.

| TensorRT FP16 | Portable Torch | Diameter estimator | Required weights |
| --- | --- | --- | --- |
| `production` | `portable-torch` | Original single view | Production checkpoints |
| `refined` | `refined-torch` | Four rotations and a fitted correction | Production checkpoints and the bundled calibration |
| `refined-area` | `refined-area-torch` | Single-pass soft area | Production detector and primary depth model, plus a separate area checkpoint |

## Run a demo

Follow the [installation and model access instructions](../README.md#one-frame-quick-start). With the production weights installed, try the existing diameter model first.

```bash
uv run holod3 demo --preset refined-torch --limit 1 --run-dir runs/demo-refined
```

The area model is a separate local artifact. Place a trusted checkpoint at `models/experimental/diameter-area.pt`, supply its path with `--diameter-weights`, or train one as described below. The production download and `holod3 verify` cover production artifacts only. The pipeline records the actual file hash for each run.

```bash
uv run --extra gpu holod3 demo --preset refined-area --limit 0 --run-dir runs/demo-area
```

Use `refined-area-torch` to run without TensorRT. The area model requires 64 × 64 input crops at 10 µm/px. Other sampling, particle shapes and imaging modes require separate validation. The four-view calibration is bound to its diameter checkpoint by SHA-256. A mismatched file raises an error.

## What changes

1. The detector, contrast-area measurement and large-box diameter safeguard keep their production settings. The primary depth model scores planes 1, 5, 9 and so on, always including the final plane. The refined presets disable the second depth model. This reduces the full-frame plane count from 1,024 to 257.
2. The [focus selector](../src/detection/local_focus.py) adds a contrast term to the neural score. It subtracts a disk mean from the surrounding 4 px annulus mean, weights the result by `10 × sqrt(radius / 10)` and takes the maximum over even radii from 2 to 24 px. For fallback boxes up to 75 µm it adds a second maximum over 2, 4 and 6 px. These settings are empirical.
3. The selector retains the winning 96 × 96 complex patch per particle, including a 16 px guard on each side. It also holds one block of complex fields, about 144 MiB at a block size of eight and padding side of 1,536. The local search propagates the patch over ±8 planes, clips the search to the requested bounds and measures the fourth moment of the amplitude gradient inside the estimated radius plus 5 px. It excludes gradients crossing the image boundary. A strict interior maximum gets a bounded three-point parabolic correction. Flat responses keep the coarse position.
4. The core propagates the winning patch to the continuous position and passes the mean-padded 64 × 64 intensity crop to the diameter model. The full-frame depth pass and the local diameter crop share the same optical field. Legacy depth-crop reuse is disabled in this mode. Torch uses channels-last convolution on CUDA and avoids expensive autotuning for varying partial batches.
5. The [area model](../src/diam/model.py) combines image intensity and distance from the crop centre. It estimates soft occupancy on a 16 × 16 grid, sums it and converts the area to an equivalent circular diameter. Each cell spans 4 × 4 input pixels. A second head estimates error scale. TensorRT uses builder optimization level 0 for this model to reduce first-build time. Other diameter checkpoints retain the existing compiler defaults.

For the original diameter model, the [alternative estimator](../src/diam/calibration.py) averages predictions in µm over rotations of 0, 90, 180 and 270 degrees. It subtracts interpolated median training residuals binned by predicted diameter in 25 µm steps, with constant relative corrections outside the end knots. Its spread includes disagreement between views. This costs four model evaluations per crop. Treat the spread as a diagnostic.

## Output and evaluation

The public CSV keeps `slice` as the nearest one-based integer. For local refinement, use `slice_refined` or the physical columns for analysis.

- `z_um = (slice_refined - 1) × slice_spacing_um`
- `depth_um = reconstruction_start_um + z_um`
- `coarse_slice` and `coarse_score` describe the winning plane and combined score. `model_score` is the neural score at that coarse plane.
- `small_bbox_contrast` indicates the additional central contrast term. `slice_diam_estimator` identifies the area or four-view estimator. The latter also records `slice_diam_calibration_sha256`.

The previous evaluator subtracted the simulator's zero-based continuous `z_slice` from the one-based predicted `slice`. This introduced a one-plane offset in signed error on the benchmark. The [current evaluator](../src/evaluation/evaluate_pipeline.py) compares predicted and true relative `z_um`. For a prediction CSV lacking `z_um`, it derives the offset from `slice_refined` or `slice` and the supplied `--dz-um`. All baseline and new MAEs below use the same corrected evaluator. Historical smoke-test numbers use a different convention.

## Results on fixed detections

The reference was the v0.2.2 production pipeline at commit `62a8401`. Each candidate received the exact detector and ROI columns from that reference, without any of its depth or learned diameter outputs. Hungarian matching used an 8 px centre gate. The frame, truth particle and prediction row identifiers were identical across the three variants.

The pinned 12-frame synthetic benchmark has 4,800 particles. There were 6,490 predictions and 3,680 matches, with recall 76.67% and precision 56.70%. All errors in the table are conditional on a match. Detector misses and duplicate detections remain. Both MAEs improved on all twelve frames for the area variant.

| Metric on the same 3,680 particles | Production | Refined, four views | Refined, area |
| --- | ---: | ---: | ---: |
| Depth MAE (µm) | 508.73 | 79.98 | 79.98 |
| Median absolute depth error (µm) | 48.96 | 21.76 | 21.76 |
| 95th percentile absolute depth error (µm) | 470.89 | 105.19 | 105.19 |
| Absolute depth error over 5 mm | 46 | 5 | 5 |
| Final diameter MAE (µm) | 3.590 | 1.421 | 1.047 |
| Median absolute diameter error (µm) | 1.031 | 0.810 | 0.582 |
| 95th percentile absolute diameter error (µm) | 5.134 | 3.629 | 2.560 |

The smallest particles remain challenging. The 25–60 µm bin had a depth MAE of 298 µm and diameter MAE of 3.19 µm for the area variant. The largest absolute depth error across all matches was 93.45 mm. A local search cannot recover a distant correct peak once the coarse search selects a different particle.

Two further local simulations each covered twelve frames. These are supplementary checks from the same simulator family. The small-particle series informed the central contrast rule and contains related frames. Neither series is included in the downloadable benchmark.

| Additional series | Matched | Depth MAE, production → area (µm) | Diameter MAE, production → area (µm) | Depth errors over 5 mm |
| --- | ---: | ---: | ---: | ---: |
| Different simulation seed | 3,698 | 507.76 → 128.21 | 3.696 → 1.145 | 49 → 9 |
| Small-particle diagnostic | 3,948 | 208.83 → 180.15 | 2.481 → 1.887 | 12 → 12 |

## Runtime

Separate pipeline runs on an RTX 4060 Ti processed all twelve benchmark frames with supplied MinIP images. Each time is a single observation. The pipeline timer includes image preparation, detection, ROI measurement, model compilation, reconstruction and CSV writing. It excludes outer CLI setup, artifact verification before the pipeline and HTML visualization. The core timer excludes model compilation, detector and ROI work. The diameter timer includes crop ordering, prediction and synchronization. Detector output can vary slightly between runs, so accuracy above uses fixed inputs.

| Preset | Pipeline (s) | Fused core (s) | Diameter stage (ms/frame) |
| --- | ---: | ---: | ---: |
| `production` | 63.51 | 39.78 | 11.13 |
| `refined` | 33.71 | 11.67 | 42.11 |
| `refined-area` | 37.23 | 11.13 | 2.89 |
| `portable-torch` | 183.55 | 169.08 | 801.88 |
| `refined-torch` | 52.18 | 41.24 | 280.14 |
| `refined-area-torch` | 48.44 | 37.71 | 11.97 |

The TensorRT area run scored 1,667,930 depth crops versus 6,645,760 for production. Both used normalized cuFFT and recorded zero CUDA Graph fallbacks. The new area model took 5.93 s to compile in the measured run. Engine caches, autotuning, frame count and host load affect short runs. The Torch baseline includes substantial first-use convolution tuning. For acquisitions without a supplied MinIP, generating the projection adds work to both pipelines.

The real six-frame demo on an RTX 4080 SUPER produced 2,273 rows in both runs. Pipeline time changed from 23.37 to 17.78 s and fused core time from 4.13 to 1.74 s. Matching detector centres within 0.25 px paired 2,272 rows. Median absolute changes were 137 µm in depth and 1.92 µm in diameter. Depth changed by more than 5 mm for 23 pairs. The demo has no independent physical truth. Check known-depth targets and calibrated particle sizes before adopting the new estimates.

## Train or audit the diameter estimators

The area model has 108,338 trainable parameters versus 1,671,394 for the original model. The trainer checks frame separation in the `diameter-combined` manifest. It trains on 11,691 crops using absolute diameter error, a weak disk mask derived from the diameter label and a separate error-scale loss. It selects by MAE on 1,181 validation crops. The reported run used seed 73, batch 256, AdamW, a one-cycle schedule over 180 epochs and BF16 on an RTX 4080 SUPER. Epoch 159 was selected. A scalar calibrated the log spread on validation rows to 68.27% coverage. Test coverage was 66.80% on focused and dense crops. This calibration does not cover additional depth-selection errors.

| Isolated crop test | Validation MAE (µm) | Test MAE (µm) | Test median AE (µm) | Test 95th percentile AE (µm) |
| --- | ---: | ---: | ---: | ---: |
| Original | 1.127 | 1.132 | 0.829 | 3.181 |
| Four views and correction | 0.791 | 0.820 | 0.607 | 2.295 |
| Area | 0.604 | 0.661 | 0.457 | 2.022 |

Test metrics use the 1,208 designated test crops. The measured area checkpoint has SHA-256 `78b06058901c3edab9c936f1d8c6840157a7348741ec97995dd77a038f7ac397`. Training on different hardware or library versions can change results. Use a fresh output path when retraining.

```bash
uv run holod3 fetch-data --bundle diameter-combined
uv run --extra train python -m scripts.train_area_diameter \
  --output models/experimental/diameter-area.pt --device cuda:0
uv run --extra train python -m scripts.train_area_diameter \
  --evaluate models/experimental/diameter-area.pt --split test --device cuda:0
uv run --extra train python -m scripts.calibrate_diameter \
  --evaluate configs/calibration/diameter-rot4.json --split test --device cuda:0
```

For a new four-view correction, run `python -m scripts.calibrate_diameter --fit runs/diameter-rot4.json --device cuda:0` in the training environment. Only the training split contributes to the fit. Set `reconstruction.diameter_calibration` to that JSON path in a custom inference YAML. Use `null` for a single view.

## Repeat the paired benchmark

Install the GPU and training extras and use a new output directory for each run. Retain the preprocessed detections once, then use them for both reconstructions. Full pipeline timings can be collected separately with `holod3 infer --limit 0` and each preset.

```bash
uv sync --frozen --extra gpu --extra train
source .venv/bin/activate
holod3 fetch-data --bundle evaluation-benchmark
dataset=data/downloaded/evaluation-benchmark
holod3 infer --acquisition "$dataset/acquisition.yaml" --run-dir runs/pair-input \
  --preset production --limit 0 --stop-after-preprocessing
common=(--acquisition-config "$dataset/acquisition.yaml"
        --input runs/pair-input/_work/depth_diam/tracks_with_diameter.csv
        --prefetch-holo-workers 4 --prefetch-holo-frames 16 --stream-csv-writes)
python src/detection/depth_and_slice_fused.py "${common[@]}" \
  --run-dir runs/pair-production --final-output runs/pair-production/particles_3d.csv
python src/detection/depth_and_slice_fused.py "${common[@]}" \
  --run-dir runs/pair-area --final-output runs/pair-area/particles_3d.csv \
  --slice-step 4 --local-refinement --no-depth-router --no-reuse-depth-crops \
  --slice-diam-weights models/experimental/diameter-area.pt
for run in runs/pair-production runs/pair-area
do
  python src/evaluation/evaluate_pipeline.py --dataset "$dataset" \
    --pipeline-csv "$run/particles_3d.csv" --out-dir "$run/metrics" \
    --frame-stats-csv runs/pair-input/frame_stats.csv --center-gate-px 8 --dz-um 100
done
```

For the four-view variant, replace the area checkpoint option with `--diameter-calibration configs/calibration/diameter-rot4.json` and use a new run directory. Compare the `frame`, `particle_id` and `pred_row_id` columns of both `matched_predictions.csv` files before reporting paired errors.
