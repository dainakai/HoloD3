# HoloD3 Center particle detector

Use `--detector center` for single-channel MinIP detection with PyTorch. Center uses the core HoloD3 dependencies. It can run in an environment without Ultralytics, RF-DETR or their model files. The existing presets default to YOLO26-L. [RF-DETR Large](rfdetr.md) remains a separate option.

## Checkpoint and installation

Place a trusted HoloD3 Center checkpoint at `models/optional/center.pt`. The detector file is local and is excluded from Git and the remote production bundle. For a different compatible checkpoint, add `--detector-weights path/to/center.pt` to the inference command. The file must use the `holod3_center_v1` format. Check the source and hash of any custom file before loading it.

Run the following commands from the checkout. The first command creates a separate environment and leaves the default environment intact. In a fresh pip environment, use `pip install -e .` instead.

```bash
UV_PROJECT_ENVIRONMENT=tmp/center-runtime uv sync --frozen --no-default-groups
tmp/center-runtime/bin/holod3 detect data/demo/experimental/minip/005302.png \
  --detector center --output runs/center/detections.json \
  --annotated-output runs/center/detections.png
```

Detector-only inference needs just the detector checkpoint. To run the complete 3D pipeline, supply the three reconstruction checkpoints. If you have access to the private model repository, download those files with the first command below. Skip it if they are already installed.

```bash
tmp/center-runtime/bin/holod3 fetch-models --scope reconstruction
tmp/center-runtime/bin/holod3 verify --detector center
tmp/center-runtime/bin/holod3 demo --preset portable-torch --detector center --limit 1 --run-dir runs/demo-center
```

The `verify` command checks the reference paths and hashes from the [model manifest](../models/production/manifest.json). Use a fresh output directory for each run. The demo writes particle coordinates, depth and diameter to `particles_3d.csv` and records the detector and checkpoint hashes in `pipeline_summary.json`.

To combine Center with the new estimator, follow the [phase-overlap example](../README.md#center-with-phase-overlap-inference). That configuration needs only the Center checkpoint and the five phase-overlap files. The [3D results below](#held-out-synthetic-holograms) used the original estimator.

## Choosing a detector

In the [Web UI](web-ui.md), select **HoloD3 Center** for both detection and the full pipeline. To select it on startup, run `tmp/center-runtime/bin/holod3 web --detector center`. In an installation with the corresponding packages and weights, select `--detector yolo` or `--detector rfdetr` to use either of the other detectors.

```python
from holod3 import HoloD3Pipeline, ParticleDetector, PipelineConfig

config = PipelineConfig.preset("portable-torch").with_detector("center")
detector = ParticleDetector(config=config)
boxes = detector.predict("data/demo/experimental/minip/005302.png")
pipeline = HoloD3Pipeline(config)
```

To edit settings, save `holod3 config --preset portable-torch --detector center` to a file, adjust the `detection` section and pass the file with `--preset`. The CLI accepts JSON and YAML presets. An installation dedicated to Center can omit the `models.yolo` and `models.rfdetr` entries.

## Train a base checkpoint

The training entry point uses the same PyTorch environment as inference. It initializes all layers from scratch by default. You can train on your own licensed dataset without downloading pretrained weights. If you have access to the private training bundle, the detector data is in `data/downloaded/detector-mixed` after `holod3 fetch-data --scope training`.

Supply 1,024 × 1,024 8-bit images in `train/images` and matching text files in `train/labels` under the data directory. Each line contains `0 x_center y_center width height` in normalized coordinates. Use an empty file for a negative frame. Prefix simulated image filenames with `synthetic_` to use integer-indexed pixel centers when scaling or flipping their coordinates. All other filenames use continuous image-edge coordinates.

```bash
tmp/center-runtime/bin/python -m src.detection.train_center \
  --data data/downloaded/detector-mixed --run-dir runs/center-training \
  --device cuda:0 --steps 48000 --batch-size 8 --crop-size 416 --save-every 2000
tmp/center-runtime/bin/holod3 detect data/demo/experimental/minip/005302.png \
  --detector center --detector-weights runs/center-training/center.pt \
  --output runs/center-training/sample.json
```

For additional training simulations, repeat `--synthetic path/to/scene`. Each directory needs `minip/` and `labels/xy_rois.csv` with columns `file,x_px,y_px,bbox_w,bbox_h`. Centers and sizes use pixel units. Each file in the CSV must match an image basename. Images absent from the CSV count as negative frames. The sampler draws 35% experimental, 10% simulated text-label and 55% additional simulation crops, renormalizing over available groups.

The loader caches decoded training frames in memory (about 1 MiB per frame), skips blank negatives and retains the first copy of duplicate images. It rejects training frames matching grayscale pixels in `validation/images` when present. Keep separate acquisitions and simulation seeds for validation and final evaluation. The pixel check cannot detect related frames from the same acquisition.

The new run directory contains `training.json` with the settings and input digest, optional `step-*.pt` snapshots, and the final exponential moving average in `center.pt`. Use `--device cpu --steps 2 --batch-size 2 --crop-size 64` for a quick installation check. A short run only checks the training path. The base recipe omits development-set checkpoint selection and fitted box refinement. Assess the resulting weights and threshold on separate validation data before using them for measurements.

### Fine-tuning

Pass an existing Center snapshot to `--initial-weights` to start a new training stage with the same network architecture. Set a new `--run-dir` and choose a peak learning rate with `--lr`. The optimizer and learning rate schedule start over. Only the network parameters carry over, so repeat calibration for the chosen snapshot. The training record includes the input checkpoint hash.

| Option | What changes |
| --- | --- |
| `--faint-fraction`, `--faint-gain` | Sample more crops containing faint small particles and increase their positive heatmap loss. Both require additional scenes supplied with `--synthetic`. |
| `--heat-sigma` | Set the width of each peak relative to box size. A narrower peak penalizes nearby competing centers more strongly. |
| `--negative-quality` | Penalize high quality scores for local peaks far from labeled particles. Check label completeness first. |
| `--level-probability`, `--veil-probability` | Randomly shift the black level or reduce contrast. The probabilities must sum to at most one. |
| `--annotation-bias DX DY SW SH` | Preserve a known systematic offset in experimental labels under flips and transposes. Use center offsets in pixels and positive width and height ratios estimated from training data only. |

## Calibrate a trained detector

You can fit a small model to correct the position and size of each predicted box and estimate its quality. Run this once per trained detector that you want to calibrate. Changes to the detector or the annotation convention can shift the centers. A correction fitted for one detector may introduce a bias in another.

```bash
tmp/center-runtime/bin/python -m src.detection.calibrate_center \
  --weights runs/center-training/center.pt --data data/downloaded/detector-mixed \
  --estimate-correction --shifted --paired-refinement --quality-blend 0.75 \
  --device cuda:0 --run-dir runs/center-calibration
tmp/center-runtime/bin/holod3 detect data/demo/experimental/minip/005302.png \
  --detector center --detector-weights runs/center-calibration/center.pt \
  --output runs/center-calibration/sample.json
```

Use an unrefined checkpoint that already detects particles. The command requires experimental and simulated training images with matched detections. By default, it uses both groups from `--data`. Supplying one or more `--synthetic` directories replaces the simulated group with those simulations. Prefer separate training simulations with continuous particle-center labels. Keep all validation and test scenes out of calibration.

The detector weights stay fixed during calibration. The example enables four options.

1. `--estimate-correction` estimates median center offsets and size ratios from experimental training labels with a reciprocal nearest peak within four pixels. For known values, use `--correction DX DY SW SH` instead.
2. `--shifted` runs the same network on the original image and a copy shifted one pixel down and right. It maps both sets of proposals to the original coordinates, merges matching peaks and keeps the original view near the border. This costs two network passes per frame.
3. `--paired-refinement` fits two independent regressors to 7 × 7 patches around intact proposals matched to labels within five pixels. The regressors average their corrections and quality logits at inference. Omit this option to fit one smaller regressor.
4. `--quality-blend 0.75` sets the maximum influence of predicted box quality on ranking. The adjustment keeps scores on the same side of the default 0.25 threshold. A higher threshold can remove faint detections.

The output directory contains a self-contained `center.pt` and `calibration.json` with the input digest, checkpoint hashes and match counts. Inference reads these settings from the checkpoint. Compare this checkpoint with its base on the same validation frames. Check center error and small-particle recall alongside box accuracy before choosing the checkpoint.

### Reference checkpoint

The optional checkpoint in the [model manifest](../models/production/manifest.json) uses a 2,023,654-parameter detector and two patch regressors. It was trained from random initialization using HoloD3 images and simulations. The training and calibration inputs are private. The examples above show how to train on your own data.

Both training stages used batches of eight 416 × 416 crops, AdamW, three loader workers and snapshots every 2,000 steps. Each stage sampled 33 experimental images and 96 simulated images with text annotations alongside the additional scenes listed below. The additional image counts exclude duplicates and blank negatives.

| Stage | Additional simulations | Seed | Peak learning rate | Training steps | Selected EMA step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 2,018 | 26122253 | 0.0015 | 48,000 | 44,000 |
| Fine-tuning | Same images plus 1,024 with more nearby particles and particles near the image boundary | 26122327 | 0.00035 | 24,000 | 18,000 |

For both stages, `--annotation-bias 0.06364484375001211 -0.20751125000000314 0.9943122450333804 1.0204585271419229` accounts for the annotation convention in the experimental training split. Re-estimate these values for other acquisitions. Fine-tuning started from the selected base snapshot and used `--faint-fraction 0.35 --faint-gain 0.8 --heat-sigma 0.045 --level-probability 0.15 --veil-probability 0.1 --negative-quality 0.4`.

Calibration used the selected fine-tuning snapshot, the same 33 experimental training frames and 192 separate training simulations. With the four calibration options above, it matched 6,204 experimental and 49,450 simulated particles. The manifest hash identifies the resulting file. Retraining on a GPU can produce different weights.

## Measurements and limits

### Experimental validation

The nine experimental validation images contain 1,808 labeled particles. They were used to choose the detector and checkpoint. These results describe that validation set. Generalization to other acquisitions remains untested.

All four settings use 1,024 × 1,024 inputs and at most 600 predictions per image. Box AP averages IoU thresholds 0.50 to 0.95 with a score floor of 0.001. The false-positive (FP) and false-negative (FN) counts and F1 use one-to-one matching within eight pixels at the listed confidence threshold. The last column repeats the assignment with a one-pixel limit.

| Detector | Input maximum | Confidence | Box AP | FP | FN | F1 at 8 px | F1 at 1 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26-L (default) | 75 | 0.10 | 0.4670 | 55 | 22 | 0.9789 | 0.9208 |
| YOLO26-L | 255 | 0.10 | 0.5470 | 19 | 23 | 0.9884 | 0.9441 |
| RF-DETR Large | 255 | 0.25 | 0.5177 | 37 | 16 | 0.9854 | 0.9205 |
| HoloD3 Center | 255 | 0.25 | 0.6617 | 20 | 16 | 0.9901 | 0.9591 |

The magnitude of the AP gain depends on the images. Center reached 0.6688 on six PNG frames and 0.6260 on three JPEG frames. With an input maximum of 255, YOLO reached 0.5332 and 0.6323 respectively. The small sample does not isolate an effect of file encoding.

### Held-out synthetic holograms

We fixed the checkpoints, thresholds and code before evaluating 256 new dual-camera scenes. The four groups of 64 frames covered two high-density settings and two settings with variable particle counts, including 16 empty frames. The simulator used the same physical model as the training simulations. There were 71,754 visible targets, including 4,793 particles with diameters from 25 µm up to, but excluding, 60 µm.

Detection uses one-to-one center matching within eight pixels. The 3D evaluation repeats the assignment using the exported XY positions and counts a match only when the absolute depth error is at most 1 mm. Both F1 scores divide twice the number of successful matches by the sum of all predictions and visible targets. Recall for small particles uses the same assignments restricted to the small targets.

| Detector | Detection F1 | Small-particle recall | 3D F1 | Small-particle 3D recall | Matches within 1 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26-L (default) | 0.8032 | 70.94% | 0.7638 | 64.03% | 52,613 |
| YOLO26-L (input maximum 255) | 0.8202 | 65.18% | 0.7867 | 60.17% | 50,647 |
| RF-DETR Large | 0.9058 | 65.53% | 0.8617 | 61.01% | 57,953 |
| HoloD3 Center | 0.9524 | 83.29% | 0.8865 | 72.44% | 61,491 |

Center improved detection F1 by 0.1492 over default YOLO26-L and by 0.0466 over RF-DETR. The corresponding 95% intervals were 0.1440–0.1544 and 0.0428–0.0504, based on 5,000 paired bootstrap samples of frames within groups. These estimates describe the simulated conditions.

Center recovered more targets but also produced more large depth errors. Its mean absolute depth error across all XY matches was 2.208 mm, compared with 1.508 mm for default YOLO26-L and 1.480 mm for RF-DETR. On the 49,059 targets matched by all four settings, the corresponding errors were 0.546, 0.658 and 0.613 mm. Center matched 5,765 targets that RF-DETR missed. Of those, 3,428 had a depth error within 1 mm and 1,909 had an error above 5 mm.

Overlapping projections remain difficult. When a small particle's projected disk overlapped another visible disk, Center recovered 197 of 524 in XY and 72 of 524 within 1 mm in depth. Without overlap, it recovered 3,795 of 4,269 in XY and 3,400 of 4,269 within 1 mm.

In 1,495 of Center's 3,404 matches with a depth error above 5 mm, the output XY lay inside another visible particle's projected disk and the estimated depth was within 1 mm of that other particle. Check for neighboring particles at the estimated depth when reviewing dense fields.

### Single-camera sensitivity

Using just the primary hologram of each of the same 256 scenes, we regenerated MinIP images in `single_gabor` mode and ran the four unchanged configurations. Center's detection F1 fell from 0.9524 to 0.9194 and small-particle recall fell from 83.29% to 72.15%. Its 3D F1 fell from 0.8865 to 0.8504. Single-camera 3D F1 was 0.7171 for default YOLO26-L, 0.7259 for YOLO26-L with an input maximum of 255 and 0.8027 for RF-DETR.

The depth and diameter models were trained on dual-camera phase-retrieval crops. Check accuracy on your own acquisition before using single-camera coordinates for measurements. These paired simulations provide no independent evidence about single-camera experimental accuracy.

### Detector latency

The timings below use the packaged inference paths on one RTX 4080 SUPER with PyTorch 2.12.1 and CUDA 13.0. Each process warmed up the detector before nine runs over the same 24 prepared frames (nine experimental and 15 dense simulations). The measurement includes detection and box processing with GPU synchronization. It excludes model loading, image reading, contrast preparation and 3D reconstruction. Center used BF16 convolutions. RF-DETR used the existing FP32 setup.

| Detector | Median, batch 1 [ms/image] | Median, batch 4 [ms/image] | 90th percentile, batch 4 [ms/image] |
| --- | ---: | ---: | ---: |
| YOLO26-L (default) | 12.79 | 15.30 | 15.68 |
| YOLO26-L (input maximum 255) | 13.24 | 15.19 | 15.53 |
| RF-DETR Large | 30.60 | 26.76 | 27.78 |
| HoloD3 Center | 10.02 | 10.15 | 10.81 |

The complete 3D run on the 256 scenes averaged 3.55 seconds per frame with Center, 3.59 with default YOLO26-L, 3.10 with YOLO26-L at input maximum 255 and 3.38 with RF-DETR. These single-run measurements include loading, detection, reconstruction and CSV output with supplied MinIP images. The depth and diameter stages consumed 96.5% of Center's total time. They processed all 66,970 predictions, compared with 62,750 for RF-DETR. Detector latency alone is a poor estimate of 3D throughput.

### Practical limits

- Center uses an 8-bit grayscale input with `contrast_input_max: 255`. The reference input is 1,024 pixels square. Predictions map back to the original image. Changing the input scale can change the detectable size range.
- The network estimates center peaks at a two-pixel stride, subpixel offsets and box dimensions. A local maximum filter separates peaks. Keep `nms_iou` at 1.0. The default output cap is 600 particles per frame. Check this cap for dense fields.
- A checkpoint can carry box and score calibration, including a correction based on samples around each predicted particle. Checkpoints configured for framewise convolution process each frame separately inside a batch so that partial batches use the same convolution shape. Precision can differ across CPU and GPU. Recheck borderline detections when changing hardware.
- Center keeps the predicted center as the MinIP depth crop origin. Contrast-area measurement still supplies the diameter and fallback decision. The summary records `minip_roi_center` as `detector`. The other detectors use the contrast centroid when available. Explicit recentering on the reconstructed slice can still update the final position.
- An accurate projected center can coincide with particles at different depths. Compare false positives, small-particle recall and depth errors on representative acquisitions before switching detectors.

The HoloD3 source is covered by the [project license](../LICENSE.md). Checkpoint and data permissions are separate. See the [third-party notices](../THIRD_PARTY_NOTICES.md).
