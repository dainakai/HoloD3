# Particle benchmark

How often does a detector find the right particle, and how accurately does the rest of the pipeline measure it? This comparison starts from raw synthetic holograms. It measures the effect of changing the HoloD3 release, detector, focus estimator and number of input planes. The single-view comparison includes the [public RIHVR CUDA implementation](https://github.com/GRJ-Satyakama/RIHVR---Regularized-Inverse-Holographic-Volume-Reconstruction).

[Explore the interactive figures](benchmarks/particles/index.html) or [download the images and ground truth](benchmarks/particles/HoloD3-synthetic-v1.zip) (13.1 MiB). The [complete table](benchmarks/particles/metrics.csv), [oracle search](benchmarks/particles/oracle.csv), [runtime and input record](benchmarks/particles/protocol.json) and [reproduction guide](../benchmarks/particles/README.md) accompany the results. See [Algorithms and models](algorithms.md) for the optical model, network architectures and measurement columns.

The three release labels show their original outputs. **Main** denotes [commit 9b37f0f](https://github.com/dainakai/HoloD3/commit/9b37f0f7f0149eedccf147c7a65d6f398a5d14a3), which converts learned diameters to the acquisition pitch before choosing a fallback. The [pitch comparison](#sampling-and-diameter) reports fresh runs with each detector.

A [separate optical scaling study](optical-scaling.md#measured-accuracy) compares the new optional estimator with the original Torch model on the same scenes and three additional 532 nm geometries. It includes rectangular sensors. The historical results here are unchanged.

## What changed on the reference grid?

At a four-pixel gate (40 µm), changing from v0.2.2 to v0.3.0 while keeping the original YOLO and Torch estimator gave the same rounded F1, depth MAE and diameter MAE. Two other comparisons isolate the main changes.

- With YOLO held fixed, switching to `phase-overlap-i56` reduced mean absolute depth error from **74.41 to 22.56 µm** and mean absolute diameter error from **1.256 to 0.361 µm**. Both configurations matched 690 of 700 targets. The phase preset also changes projection and runtime options.
- With the original v0.3.0 estimator held fixed, switching from YOLO to Center reduced false positives from **346 to 0** and missed particles from **10 to 4**. RF-DETR produced one false positive and missed one particle. These counts describe five simulated single-view frames.

![Detection F1 versus lateral gate, then fractions of all true particles detected within depth and diameter tolerances](benchmarks/particles/reference.svg)

**Figure 1.** Reference grid, primary camera only. The left panel rematches at each XY gate. The two right-hand panels use a 4 px gate and count all 700 targets in the denominator. A missed target cannot satisfy any tolerance. The horizontal axes use logarithmic spacing. RIHVR diameter is a component-width proxy defined below.

### One primary image per frame

Each method uses the same five primary images. Errors below are conditional on an XY match. The interactive report can also restrict errors to the intersection of targets matched by all selected methods. Time is elapsed seconds per frame for this workload.

| Method | TP / FP / FN | Recall | Precision | F1 | Depth MAE [µm] | Diameter MAE [µm] | s/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.1.1 YOLO | 690 / 346 / 10 | 98.57% | 66.60% | 0.7949 | 74.41 | 1.256 | 5.519 |
| v0.2.2 YOLO | 690 / 346 / 10 | 98.57% | 66.60% | 0.7949 | 74.41 | 1.256 | 5.472 |
| v0.3.0 YOLO | 690 / 346 / 10 | 98.57% | 66.60% | 0.7949 | 74.41 | 1.256 | 5.430 |
| v0.3.0 Center | 696 / 0 / 4 | 99.43% | 100.00% | 0.9971 | 68.35 | 1.266 | 3.269 |
| v0.3.0 RF-DETR | 699 / 1 / 1 | 99.86% | 99.86% | 0.9986 | 73.53 | 1.258 | 4.222 |
| v0.3.0 YOLO + phase | 690 / 346 / 10 | 98.57% | 66.60% | 0.7949 | 22.56 | 0.361 | 1.282 |
| v0.3.0 Center + phase | 696 / 0 / 4 | 99.43% | 100.00% | 0.9971 | 22.07 | 0.347 | 0.717 |
| RIHVR (oracle) | 678 / 4 / 22 | 96.86% | 99.41% | 0.9812 | 1260.45 | 6.361 | 108.359 |

With the YOLO detector and a 4 px gate, v0.3.0 YOLO + phase reduced wall time from 5.472 to 1.282 s/frame relative to v0.2.2 YOLO. Center + phase matched six additional particles and used 0.717 s/frame. RIHVR achieved high precision, with four false positives, but its depth error had a long tail. The median and 95th percentile are available for every gate in the report.

The original estimator is `portable-torch`. Phase denotes `phase-overlap-i56`, including the rim correction. No phase-overlap setting is silently substituted on the other grids. At the reference geometry the projection log recorded 231 inverse FFTs plus 281 interpolated planes per frame for every phase run. The training domain for those weights uses dual-camera phase retrieval, so the single-view phase rows are experimental.

### Two synchronized images per frame

The second camera supplies extra information. These runs use the **same reference particles and primary frames** as above, an additional image 33.05 mm away and three alternating amplitude-constraint iterations. Compare within this table when judging a release change with both cameras available.

| Method | TP / FP / FN | Recall | Precision | F1 | Depth MAE [µm] | Diameter MAE [µm] | s/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.2 YOLO | 671 / 59 / 29 | 95.86% | 91.92% | 0.9385 | 80.14 | 2.122 | 4.645 |
| v0.3.0 YOLO + phase | 671 / 59 / 29 | 95.86% | 91.92% | 0.9385 | 12.18 | 0.248 | 1.253 |
| v0.3.0 Center + phase | 700 / 0 / 0 | 100.00% | 100.00% | 1.0000 | 12.31 | 0.255 | 0.696 |

## Sampling and diameter

In all three geometries the raw intensity image has 1,024 × 1,024 pixels. Each frame contains an independent particle field. The wavelength is 0.6328 µm. The full axial range includes both endpoints, with continuous target depths sampled between them.

| Case | Pitch [µm/px] | Depth interval [mm] | Δz [µm] × planes | Diameter interval [µm] | Targets/frame | Test targets |
|---|---:|---:|---:|---:|---:|---:|
| Fine | 5 | 15–27.75 | 50 × 256 | 20–65 | 90 | 450 |
| Reference | 10 | 80.2–182.5 | 100 × 1,024 | 40–200 | 140 | 700 |
| Coarse | 15 | 130–206.5 | 300 × 256 | 120–375 | 180 | 900 |

### Effect of pitch conversion

The reference regressor learned physical diameters at 10 µm/px. Older releases kept this scale on other grids. For example, a particle spanning eight pixels represents 40 µm on Fine, 80 µm on Reference and 120 µm on Coarse. The [updated pipeline](inference.md#diameter-units) multiplies the learned size by 0.5, 1 or 1.5 respectively. This happens after model calibration and before testing the physical fallback threshold. No weights were refitted.

We reran the full single-camera pipeline with `portable-torch` on the same inputs. Each row compares one detector at a 4 px gate. MAE and P95 summarize absolute diameter errors in µm. Time in this table is for the new run.

| Grid | Detector | Matches | v0.3.0 MAE | Main MAE | Main P95 | Main s/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fine | YOLO | 450 | 43.408 | 0.862 | 1.819 | 3.863 |
| Fine | Center | 450 | 43.427 | 0.872 | 1.808 | 2.315 |
| Fine | RF-DETR | 450 | 43.407 | 0.862 | 1.818 | 3.507 |
| Reference | YOLO | 690 | 1.256 | 1.256 | 3.112 | 5.393 |
| Reference | Center | 696 | 1.266 | 1.266 | 3.304 | 3.400 |
| Reference | RF-DETR | 699 | 1.258 | 1.258 | 3.113 | 4.498 |
| Coarse | YOLO | 825 | 78.892 | 1.417 | 3.050 | 4.782 |
| Coarse | Center | 900 | 80.484 | 1.398 | 3.022 | 2.520 |
| Coarse | RF-DETR | 896 | 80.435 | 1.395 | 2.999 | 3.893 |

Across these nine comparisons the TP, FP and FN counts and depth MAE rounded to 0.01 µm stayed the same at 4 px. The 10 µm/px conversion itself is an identity operation. Repeated GPU runs can still produce slightly different detector coordinates and crop measurements. Focus quality, optics and noise remain sources of error.

### Original releases and RIHVR

Below, the XY gate stays at 4 px, equivalent to 20, 40 and 60 µm respectively. The [full table](benchmarks/particles/metrics.csv) contains all five gates and all release combinations. All accuracy columns in this table use native HoloD3 output or the RIHVR proxy.

| Grid | Method | TP / truth | F1 | Depth MAE [µm] | Depth P95 [µm] | Diameter MAE [µm] | Diameter P95 [µm] | s/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine | v0.2.2 YOLO | 450 / 450 | 0.9978 | 16.70 | 44.03 | 43.408 | 62.863 | 3.854 |
| Fine | v0.3.0 Center | 450 / 450 | 1.0000 | 16.23 | 37.34 | 43.427 | 62.856 | 2.232 |
| Fine | v0.3.0 RF-DETR | 450 / 450 | 0.9989 | 16.43 | 42.64 | 43.407 | 62.862 | 3.407 |
| Fine | RIHVR (oracle) | 450 / 450 | 1.0000 | 72.20 | 339.64 | 1.448 | 3.549 | 11.558 |
| Reference | v0.2.2 YOLO | 690 / 700 | 0.7949 | 74.41 | 262.74 | 1.256 | 3.111 | 5.472 |
| Reference | v0.3.0 Center | 696 / 700 | 0.9971 | 68.35 | 219.98 | 1.266 | 3.304 | 3.269 |
| Reference | v0.3.0 RF-DETR | 699 / 700 | 0.9986 | 73.53 | 253.16 | 1.258 | 3.114 | 4.222 |
| Reference | RIHVR (oracle) | 678 / 700 | 0.9812 | 1260.45 | 5355.08 | 6.361 | 15.825 | 108.359 |
| Coarse | v0.2.2 YOLO | 825 / 900 | 0.5105 | 120.89 | 263.77 | 78.892 | 119.756 | 4.869 |
| Coarse | v0.3.0 Center | 900 / 900 | 1.0000 | 123.22 | 270.09 | 80.484 | 119.519 | 2.400 |
| Coarse | v0.3.0 RF-DETR | 896 / 900 | 0.9972 | 126.14 | 290.67 | 80.435 | 119.420 | 3.719 |
| Coarse | RIHVR (oracle) | 875 / 900 | 0.9793 | 7496.82 | 27633.53 | 9.800 | 25.796 | 178.491 |

The optional **Rescale older releases** control in the diameter plots applies the pitch ratio to historical learned outputs. It preserves the original fallback choices. Use the Main rows to see full inference with conversion before the fallback decision. RIHVR already uses physical units in the diameter proxy and receives no additional factor.

### When a good detection does not imply a good depth

On Coarse, RIHVR matched 875 of 900 targets and achieved F1 of 0.9793. Yet its median absolute depth error was 4.30 mm, and its 95th percentile was 27.63 mm. Splitting the configured diameter interval into three equal-width bands shows where the errors accumulate.

| True diameter [µm] | RIHVR matches | RIHVR depth MAE [µm] | Center matches | Center depth MAE [µm] |
|---|---:|---:|---:|---:|
| 120 to <205 | 301 | 2,186.85 | 310 | 118.97 |
| 205 to <290 | 303 | 5,842.41 | 314 | 127.87 |
| 290 to 375 | 271 | 15,244.38 | 276 | 122.71 |

Center here uses v0.3.0 with the original estimator. Each column summarizes its own XY matches. In the interactive report, choose **Coarse**, **Depth** and a true diameter band. Enable shared targets to hold the sample fixed. The three bands partition the programmed diameter interval, with internal boundaries assigned to the upper band. These comparisons describe the selected settings and do not establish a universal limit of inverse reconstruction.

## Synthetic image formation

[The generator](../benchmarks/particles/generate.py) uses independent NumPy random streams indexed by root seed 81357021, geometry index and frame number. Frame 0 is reserved for RIHVR tuning. Frames 1–5 are evaluated. This gives 410 calibration particles and 2,050 test particles. The dual measurements reuse test targets.

1. Sample diameters and depths uniformly in their respective intervals. Draw continuous pixel centers with a 24 px border and resample until projected disks have at least 2 px of clearance. There is no post hoc visibility filter.
2. Begin with a unit-amplitude plane wave on a 2,048 × 2,048 grid. Visit opaque disks from farthest to nearest. Propagate the complex field over the intervening distances with the angular-spectrum operator. Multiply by the uncovered fraction in each affected pixel, using a $4\times4$ subpixel grid. Propagate to the primary plane and, for the paired images, another 33,050 µm. Crop the central 1,024 × 1,024 region.
3. Map intensity to $I=128|U|^2$. Add independent, zero-mean Gaussian noise of variance $0.5+I/256$ in squared gray levels. Round and clip to unsigned 8-bit values. RIHVR receives the uniform 128-level empty beam. HoloD3 reconstructs its MinIP at stride two with a 1,536-pixel FFT side. No cached projections or labels are passed to either inference engine.

All three scenes can contain overlapping fringes. The geometry excludes overlapping silhouettes, clipped objects, opaque aggregates, noncircular particles and background drift. It is a controlled synthetic test of the pipeline. It cannot establish accuracy on real instruments. Pitch, axial sampling, diameter and count change together, so differences across cases cannot be attributed to pitch alone.

## Matching, distributions and interpretation

For each frame and each radius in **0.5, 1, 2, 4 and 8 px**, form the Euclidean XY distance matrix. Use the [release evaluator](../src/evaluation/evaluate_pipeline.py) to maximize the number of admissible one-to-one pairs and then minimize total distance. The boundary is inclusive. A duplicate prediction can become a false positive. The assignment never uses depth or diameter.

- HoloD3 uses detector coordinates `xc,yc`, then `depth_um,final_diameter_um` or the corresponding `rim_depth_um,rim_diameter_um` pair for phase overlap. The detector center can differ from the refined measurement center `seg_xc,seg_yc`. The numeric image stem links each row to its truth frame.
- RIHVR uses weighted component coordinates in pixels. Its axial index is zero-based, so depth is $z_0+\Delta z\,z_{\rm weighted}$. Its native particle table includes a bounding box but no calibrated diameter. We report $p\sqrt{(x_{\max}-x_{\min}+1)(y_{\max}-y_{\min}+1)}$, the geometric mean of the inclusive projected widths in physical units. A long, noisy component can inflate this **external proxy**.
- Pool TP, FP and FN across the five frames. Recall is TP / (TP + FN), precision is TP / (TP + FP), and F1 is 2 TP / (2 TP + FP + FN). The denominator for each error summary is the matched count. We record XY distance in pixels and signed depth and diameter residuals in µm, with prediction minus truth positive for overestimation.
- The report provides MAE, median absolute error, 90th and 95th absolute-error percentiles, RMSE and signed bias. Quantiles use linear interpolation. Error curves count observations **at or below** the selected tolerance. Choose the all-target CDF to include missed detections in the denominator. A full-range curve then ends at recall. Choose shared targets to compare errors on identical particles. The plot window and histogram zoom never remove tail observations from the statistics. In Frame CDF mode the two detection curves give equal weight to each frame. Individual frame scores and a CSV export are available below them.

## Public RIHVR implementation and oracle

We invoked the upstream Linux `sparse-inverse-recon` and `segmentation` executables as separate processes. The [GitHub source snapshot](https://github.com/GRJ-Satyakama/RIHVR---Regularized-Inverse-Holographic-Volume-Reconstruction/tree/6dde4f77c0987a08a6e320cf50f90b206e8920ea/src/core) documents the corresponding program. The [OSF release](https://doi.org/10.17605/OSF.IO/QWRDP) distributes binaries. The run record identifies the actual executables by SHA-256. See also [Mallery and Hong, Optics Express (2019)](https://doi.org/10.1364/OE.27.018069) and the [RIHVR software paper](https://doi.org/10.5334/jors.688).

The inverse estimates a sparse volume by fitting the hologram with an L1 penalty and two-dimensional total variation within each slice. The public entry point selects the FASTA fused-lasso path. Segmentation thresholds squared magnitude relative to the volume maximum, closes the mask and labels connected components. We used the same axial grid and primary image as HoloD3, zero extra padding in the RIHVR inverse, closing size 1 and five inner TV iterations.

The oracle used the truth of **one separate frame per geometry**. For each frame let $s=\operatorname{std}(I_{\rm raw})/\sqrt{128\cdot255}$. Two joint settings $(\tau,\lambda_{\rm TV},N_{\rm iter})$ were $(2.6s,2.6s,20)$ and $(1.6s,3.6s,10)$. We tried relative thresholds of 0.5, 4 and 20 divided by 256, and minimum voxel counts of 1, 5, 20, 80, 320, 1,280 and 2,560. A separate native segmentation was run for each threshold. The seven minimum sizes reuse that segmentation by filtering the exported voxel counts, matching upstream `blobSizeFilter`. The native test runs apply the chosen size directly.

The 42 combinations were ranked by F1 at 4 px, then by lower depth MAE, lower proxy diameter MAE and fewer iterations. The winner stayed fixed across the five test frames and all evaluation gates. Only the deterministic intensity statistic $s$ varies by image. These settings are a small search with privileged calibration labels. They do not bound the performance of other RIHVR configurations. HoloD3 used its released checkpoints and preset thresholds throughout.

| Grid | τ / s | TV / s | Iterations | Threshold × 256 | Min. voxels | Calibration F1 | Search [s] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine | 2.6 | 2.6 | 20 | 0.5 | 5 | 1.0000 | 117.4 |
| Reference | 1.6 | 3.6 | 10 | 4 | 320 | 0.9857 | 864.5 |
| Coarse | 1.6 | 3.6 | 10 | 0.5 | 2560 | 1.0000 | 473.9 |

Search time covers the two completed inverse solves and six segmentations on the calibration GPU per geometry. It excludes retries and the final in-memory ranking.

### Native execution checks

The Linux inverse executable reported `end SparseVolume::destroy: Error: invalid argument` and aborted during cleanup. In the [upstream entry point](https://github.com/GRJ-Satyakama/RIHVR---Regularized-Inverse-Holographic-Volume-Reconstruction/blob/6dde4f77c0987a08a6e320cf50f90b206e8920ea/src/core/main_sparse_inverse.cu) the projection and sparse CSV writes precede destruction. The [runner](../benchmarks/particles/rihvr.py) accepts that nonzero exit only with this signature, the full requested iteration sequence, a completed inverse marker, background removal, no out-of-memory message and nonempty sparse output. It verifies expected dimensions and finite values in five TIFFs, requires successful native segmentation and checks the particle coordinates. This validates the saved products while leaving the upstream cleanup failure unresolved.

All 15 test inversions produced this cleanup warning. Every test segmentation completed normally and returned finite weighted centroids. During calibration only, one single-voxel component with zero intensity had an undefined weighted centroid. We retained the component using the unweighted coordinates recorded on the same row and repeated that calibration solve. Its threshold of 0.5/256 was not selected for the reference grid. The [execution record](benchmarks/particles/protocol.json) lists centroid fallbacks by row and cleanup warnings for every run.

## Speed and reproducibility

All test methods ran sequentially on the same NVIDIA GeForce RTX 4080 SUPER and Intel Core i7-14700K host. Simulation and oracle calibration ran separately on an RTX 4060 Ti, sometimes overlapping tests and sharing CPU and storage. The release runs used the exact source trees [v0.1.1](https://github.com/dainakai/HoloD3/tree/v0.1.1), [v0.2.2](https://github.com/dainakai/HoloD3/tree/v0.2.2) and [v0.3.0](https://github.com/dainakai/HoloD3/tree/v0.3.0) under one Python 3.12 environment with PyTorch 2.12.1 and CUDA 13.0. The nine Main batches used the same environment and test GPU in a separate session after the release comparisons.

We divide elapsed time by five input frames. HoloD3 starts a fresh CLI process for each five-frame batch, including model loading, propagation, detection, crop inference and CSV output. The native RIHVR inverse and segmenter each start once per frame and exchange a sparse CSV. Its time includes intensity scaling, configuration, output checks and centroid decoding. Both paths exclude simulation, parameter search, truth matching, report construction and optional visualization. Native executable I/O and process startup make these practical batch costs. They are unsuitable for comparing isolated GPU kernels, steady-state throughput or small speed differences across releases. No repeated timing confidence intervals are implied.

| RIHVR grid | Inverse [s/frame] | Segmentation [s/frame] | Combined [s/frame] |
| --- | ---: | ---: | ---: |
| Fine | 8.08 | 3.48 | 11.56 |
| Reference | 23.19 | 85.17 | 108.36 |
| Coarse | 7.38 | 171.11 | 178.49 |

Counts and errors reflect only five independent scenes per geometry. Particle-level errors within one frame may be correlated. This benchmark makes no claims about statistical significance or generalization to experimental images.
