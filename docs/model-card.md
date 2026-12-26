# Model card

## Intended use

The packaged checkpoints perform per-frame particle detection, axial focus selection, and diameter estimation for the validated HoloD3 dual-camera phase-retrieval domain. They are research artifacts for controlled holographic acquisitions, not general-purpose object or depth models.

The [algorithm guide](algorithms.md) explains model inputs, selection rules and output units. The [multi-geometry benchmark](particle-benchmark.md) measures sensitivity to sampling, sensor count and detector choice. The single-view tests compare off-grid diameter bias before and after pitch conversion.

The optional [scaled phase-overlap study](optical-scaling.md#measured-accuracy) tests the same weights at two wavelengths and multiple pixel pitches, including rectangular sensors. Those results describe synthetic opaque disks. Validate bias, tail errors and detection coverage on measured targets before using a new instrument.

## Artifacts

| Role | File | SHA-256 |
| --- | --- | --- |
| MinIP detector | `models/production/detector.pt` | `4072d26f7e0f71e6a46183db643126db216b4bff9c2e88c4e602571eb3df044f` |
| Primary depth scorer | `models/production/depth-primary.pt` | `c69ea9c713f5d588ab5b1c43ef52702a449496b0c3d591b87f0349fa8f9e0d21` |
| Fallback depth scorer | `models/production/depth-fallback.pt` | `cfb3632c4c9e96a3e0da4d25f6ff23183f1e49869400ff6d39542fa1bdca3ea3` |
| Diameter regressor | `models/production/diameter.pt` | `50faaf673cd4e7fb2034d76c5e249c8a8b7eb7fcc98d8670039fc53c9f9a1f26` |

The private model manifest pins one immutable Hugging Face revision. HoloD3 verifies size and SHA-256 before inference.

The [reference manifest](../models/production/manifest.json) also records separate Center, RF-DETR and phase-overlap checkpoints. The [0.3.0 measurements](release-0.3.0.md) report detection and reconstruction on their respective evaluation sets.

## Detector

The default detector is an Ultralytics YOLO26l checkpoint trained on MinIP particle boxes. Its final fine-tuning schedule combines experimental and synthetic projections with an explicit 4:1 experimental repeat ratio and uses experimental-only validation.

Two optional detectors use locally supplied particle checkpoints. [HoloD3 Center](center.md) learns particle centers and box dimensions from grayscale MinIPs. Its guide compares the three detectors on the same images and describes how the choice affects 3D measurements. The [RF-DETR Large guide](rfdetr.md) covers the input mapping, query cap and particle-size limitations.

The following measurements were recorded for YOLO26l at packaging. Use the [controlled comparison](center.md#measurements-and-limits) for results with the current inference presets and shared evaluation procedure.

- experimental validation mAP50: `0.96779`;
- experimental validation mAP50–95: `0.56034`; and
- fixed same-simulator blind benchmark F1: `0.7540`.

The YOLO26l preset uses grayscale MinIP values clipped from `[0, 75]` and scaled to `[0, 255]`, confidence threshold `0.10`, NMS IoU `0.15`, and at most 600 detections in the full pipeline.

## Depth scorers

Both depth checkpoints are compact pairwise FocusScoreNet models that score 64×64 reconstructed particle crops with diameter scalar conditioning. The original presets compute a score at every selected slice and take a global argmax. The [experimental presets](refinement.md) combine the primary score with a radial contrast measurement and a local optical focus search.

The primary scorer was trained on 104,172 crop rows / 5,200 particles with frame-separated validation and robustness augmentation. Recorded selected-checkpoint validation argmax MAE was `89.28 µm`; the recorded worst diameter-bin MAE was `277.97 µm`.

The fallback scorer was trained on 30,600 crop rows / 1,600 particles using the preserved earlier training recipe. Recorded validation argmax MAE was `72.00 µm`.

The optional router applies the fallback scorer only to rows with a fallback conditioning measurement and diameter at most `75 µm`. The CSV records which scorer selected each result.

The experimental [phase-mask comparison](radial-depth.md#comparing-alternative-foci) chooses among separated depth peaks. A comparison is labelled only when the particles have a fixed one-to-one match within 8 px and exactly one candidate is within 800 µm of the matched depth. The training set contains 512 new simulated frame pairs. Another 128 frame pairs were used to choose the policy, followed by a separate check on 128 frame pairs. The model can switch peaks for unmatched detections as well. Its margin has no probability calibration or physical ground truth on the experimental demo.

The optional [frame correction](radial-depth.md#optional-estimates-using-all-detections-in-a-frame) uses all detections in the current image and returns separate depth and diameter estimates. It was fitted on 512 further simulated frame pairs, selected on 128 and checked on a separate 128. On the latter 38,467 matches, depth MAE changed from 83.19 to 82.91 µm and diameter MAE from 1.288 to 1.267 µm. In a separate development run with simulated camera shifts and noise, diameter errors above 20 µm increased from 97 to 99 across 21,110 matches despite lower mean error. Check the tails when changing acquisition conditions. The experimental demo has no independent depth or diameter labels.

The optional [rim correction](radial-depth.md#optional-estimates-at-the-particle-rim) uses 512 simulated frame pairs for fitting and 128 for selection. These are the same training and selection scenes as for focus comparison. The training crops come from the axial correction stage, before the comparator switches peaks. A separate check after focus comparison on the 38,467 matches above yielded depth MAE of 82.48 µm and diameter MAE of 1.173 µm. Diameter errors above 20 µm numbered 148 with the comparator alone, 143 with frame correction and 146 with rim correction. These comparisons use simulated scenes within the training study. Physical accuracy on other sensors remains unverified.

## Diameter regressor

The packaged SliceDiamModel combines 7,680 focused-domain and 6,400 dense-domain reconstructed crops. It predicts log diameter and uncertainty at the depth-selected slice. The selected artifact was epoch 52. Recorded validation MAE was `1.1269 µm`, and the recorded weighted checkpoint-selection score was `1.133`.

On main, the [acquisition pitch conversion](inference.md#diameter-units) follows model calibration. The packaged regressor assumes 10 µm/px during training. An optional safety rule replaces a severe learned underprediction with contrast-area diameter when the average detector-box side is at least `250 µm` and the learned diameter is below `0.35 × box side`.

The experimental AreaDiameterNet predicts a soft area and converts it to a circular diameter. Its training target assumes circular particles sampled at 10 µm per pixel. The [training recipe and test results](refinement.md) cover its separate checkpoint, uncertainty calibration and limitations.

The experimental [PhaseAreaDiameterNet](radial-depth.md#phase-aware-particle-diameter) adds the aligned complex field from the same estimated focal plane to the area model. It requires a complex depth checkpoint and Torch inference. Its uncertainty is estimated for the diameter prediction at the selected focus. Large depth errors and detections without a matching particle require special care, particularly in crowded scenes.

## Domain and limitations

- Training and regression evaluation use 10 µm pixel scaling, 100 µm axial spacing, 64×64 particle crops, and dual-camera phase-retrieved wavefronts.
- Changing physical sampling can shift the model inputs. The [scaled phase estimator](optical-scaling.md) compensates for pitch and defocus scales. Check it on independent targets from your instrument.
- The packaged depth and diameter weights were trained on dual-camera data. Evidence for single Gabor transfer comes from simulations. Accuracy on real single-camera data remains unverified.
- The synthetic benchmark is held out from training manifests but belongs to the same simulator family.
- The included experimental demo has no independent particle-level physical 3D truth.
- Very dense, overlapping, clipped, saturated, poorly background-corrected, or out-of-range particles may fail detection or bias ROI and learned estimates.
- HoloD3 performs independent per-frame measurement. `track_id` does not indicate temporal identity.
- HoloD3 does not infer trajectories, velocity, collision events, or particle material.

## Responsible interpretation

Inspect `diameter_method`, `depth_router_source`, `final_diameter_source`, uncertainty, detector confidence, acquisition parameters, and model hashes with every result. Validate custom instruments and Gabor acquisitions against physical 3D/diameter truth before quantitative scientific use.
