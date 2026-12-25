# HoloD3 0.3.0

This release combines selectable MinIP detectors with a new depth and diameter estimator. Both choices are available from the CLI, [Python API](integration.md) and [Web UI](web-ui.md).

## Upgrading from 0.2.2

- **Detector.** YOLO26-L remains the default for existing presets. Use `--detector center` for [HoloD3 Center](center.md) or `--detector rfdetr` for [RF-DETR Large](rfdetr.md). The selected detector controls intensity mapping, confidence, suppression and the depth crop center. A checkpoint override only changes the weights.
- **Estimator.** Auto selects `phase-overlap-i56` for compatible dual-camera acquisitions with positive phase-retrieval iterations and all five model files. Single Gabor defaults to the original estimator. Use `--phase-overlap` to request the new estimator explicitly, including on [single Gabor](../data/demo/experimental/acquisition-gabor.yaml). Use `--no-phase-overlap` for the previous behavior. Pinning `--preset production` or `--preset portable-torch` keeps the original model family.
- **Environment.** The default uv installation includes YOLO. For pip, select `.[yolo]` or `.[rfdetr]` when installing those backends. Center runs with the core PyTorch dependencies. See [installation and verification](../models/README.md) for model paths and download scopes.
- **Outputs.** Use `rim_z_um` for depth relative to the first plane, `rim_depth_um` for absolute axial depth and `rim_diameter_um` for diameter. The CSV retains the earlier estimates. The HTML visualization selects the corrected columns automatically when rim correction is the only additional set of estimates.

The new pipeline ranks coarse focal candidates from complex fields, refines axial position and compares competing foci using particle masks. It estimates diameter from area and applies a correction based on the particle rim. Optional MinIP interpolation can change which particles are detected. Check the [optical requirements and fallback rules](inference.md#phase-overlap-presets) before comparing runs.

## Measurements from the two development studies

The studies used different image sets and held different parts of the pipeline fixed. The results below describe each study separately. They do not estimate the accuracy of combining Center and phase-overlap on a new instrument.

### Detection

On 256 held-out dual-camera simulations with 71,754 visible targets, detections were matched one-to-one within eight pixels. Small particles were at least 25 µm and below 60 µm in diameter.

| Detector | Detection F1 | Small-particle recall |
| --- | ---: | ---: |
| YOLO26-L with the original preprocessing | 0.8032 | 70.94% |
| RF-DETR Large | 0.9058 | 65.53% |
| HoloD3 Center | 0.9524 | 83.29% |

On nine experimental images used in model selection, Center missed 12 of 285 particles with boxes smaller than four pixels on average, compared with two for YOLO. The [detector study](center.md#measurements-and-limits) includes alternative preprocessing, thresholds, timing and 3D results using the original reconstruction models.

### Depth and diameter

The second study started from 192 independent synthetic camera pairs using the reference YOLO detector. Each method matched 59,457 visible particles within eight pixels. Errors are mean absolute errors over each method's matched particles.

| Pipeline | Depth MAE | Diameter MAE | Mean wall time per 64 frames |
| --- | ---: | ---: | ---: |
| v0.2.2 production | 845.24 µm | 5.547 µm | 174.27 s |
| Phase-overlap with 56-tap interpolation | 85.14 µm | 1.087 µm | 18.19 s |

Three groups of 64 frames ran on an RTX 4060 Ti. Times include process startup, projection, detection, estimation and CSV output. They exclude HTML generation and the optional review score. The baseline used TensorRT and the new estimator used PyTorch, so the timing ratio includes the backend change. The two methods can match different targets.

The new estimator missed 8,294 of 67,751 visible targets and still had 115 matched depth errors above 5 mm. On a separate older 12-frame benchmark with 3,680 fixed matches, depth MAE increased from 79.98 to 107.97 µm and diameter MAE from 1.047 to 1.179 µm relative to [refined-area](refinement.md). A few large focus errors can dominate the mean. Validate measurements with known physical targets before applying these models to new optics, especially single-camera data.

## Release integration checks

The first supplied dual-camera projection produced 380 rows with YOLO26-L, 344 with Center and 347 with RF-DETR Large using automatic phase-overlap selection. All three produced finite corrected measurements, model fingerprints and HTML plots. A Center-only environment also reconstructed all six real camera pairs from raw images with 56-tap interpolation, producing 2,160 rows. The single-camera opt-in run produced 335 rows for the first primary hologram with zero phase-retrieval iterations.

These counts check the workflow on the included data. The demo has no independent ground truth for depth or diameter. See [validation](validation.md) for the test commands.
