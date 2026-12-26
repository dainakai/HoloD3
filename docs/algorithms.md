# From a hologram to a particle measurement

HoloD3 first finds candidate lateral positions in a projection. It then asks which propagation distance brings each position into focus and how much of the focused patch belongs to a particle. Each detection produces its own measurement. `track_id` gives no identity across frames.

The [particle benchmark](particle-benchmark.md) follows these steps from raw images to the exported CSV. For a particular run, check `pipeline_summary.json` for the camera mode, preset, detector, checkpoint hashes and actual projection method. The [model card](model-card.md) describes the training domain.

## Optical reconstruction

Let $p$ be the pixel pitch and $\lambda$ the wavelength in the same medium and length units. With spatial frequencies $f_x,f_y$ in cycles per unit length, angular-spectrum propagation of a complex wave $U$ by distance $s$ uses

$$
P_s(U) = \mathcal F^{-1}\left[\mathcal F(U)\,
  \exp\left(\frac{2\pi i s}{\lambda}
  \sqrt{1-\lambda^2(f_x^2+f_y^2)}\right)\right].
$$

The [wavefront code](../holod3/reconstruction.py) uses the frequency spacing of the FFT grid and a negative propagation distance to return from the sensor to a particle.

- **Single Gabor.** Start with $U=\sqrt{\max(I_1,0)}$ and zero phase. Both the true image and its conjugate can contribute structure to a focus curve.
- **Dual phase retrieval.** Register the second view, propagate to its plane, replace the computed magnitude with $\sqrt{I_2}$ while retaining phase, propagate back and impose $\sqrt{I_1}$. Repeat for the configured number of iterations. This requires a second measurement and the plane separation. A misregistration can create false edges.

Pad the wave with its mean before the axial scan. Slice $k$ is one-based and has absolute depth $z_k=z_0+(k-1)\Delta z$. Crop the reconstructed field back to the image and form a minimum intensity projection over the requested subset $S$,

$$
M(x,y)=\min_{k\in S}|P_{-z_k}(U)(x,y)|^2.
$$

Dark particles can appear at different depths in one projection. The minimum discards the identity of the winning plane, so depth is estimated separately. A precomputed MinIP skips this stage. `minip_slice_step` controls projection sampling, while `reconstruction.slice_step` controls the subsequent focus search. The suffix `i56` denotes a 56-tap interpolation option for the **projection**. It does not count depth planes or phase-retrieval iterations. See [projection acceleration](inference.md#phase-overlap-presets) for grid requirements and fallback behavior.

## Lateral detection and initial size

All three detectors produce a center, box and confidence. Defaults below are for the released weights with 1,024-pixel inputs and a cap of 600 predictions. Changing a backend can change both the input intensities and the center used for a depth crop.

| Backend | Detector input | Score floor | How a proposal survives |
|---|---|---:|---|
| YOLO26-L | Clip the 8-bit projection at 75, stretch to 255 and repeat in three channels | 0.10 | Ultralytics detector with configured IoU threshold 0.15 |
| [HoloD3 Center](center.md) | Original grayscale, internally normalized by $(M-48)/24$ | 0.25 | Local maxima on a stride-two heatmap, shifted-view fusion and patch refinement |
| [RF-DETR Large](rfdetr.md) | Original intensity repeated in three channels | 0.25 | Single-class transformer queries, background rejection and center-aware suppression with IoU threshold 0.50 or 90% coverage of the smaller box |

The [Center network](../holod3/center_backend.py) preserves all four samples of each $2\times2$ cell by rearranging them into channels. Four scales of widths 32, 64, 96 and 144 use two residual blocks each. The decoder combines skip features and predicts a center heatmap, subpixel offsets, log width and height, and quality. The reference network has 2,023,654 parameters. A second pass shifts the input one pixel on both axes. Two regressors refine proposals using $7\times7$ sampled patches. RF-DETR keeps nearby but distinct centers by applying its overlap rule only within 35% of the smaller box's longest side.

The [ROI measurement](../src/detection/raw_detections_depth_input.py) smooths the local projection with a $3\times3$ Gaussian kernel. It estimates background at the 90th percentile, takes the positive darkness relative to that background, and thresholds at 70% of the core's 95th percentile darkness. A connected component of area $A$ pixels gives the initial diameter $2p\sqrt{A/\pi}$. An unusable component or a centroid more than two pixels from the proposal triggers a box-based fallback. Center retains the learned center for the crop. Other detectors can use the component centroid.

**Which coordinates to use.** `xc,yc` are detector coordinates. `seg_xc,seg_yc` locate the measurement crop and map to `x_um,y_um` via $p$. The benchmark evaluates detector centers. A downstream measurement pipeline may instead need the second pair. `phase_x_px,phase_y_px` are separate mask diagnostics.

## Original depth and diameter models

The `portable-torch` preset uses PyTorch, and `production` runs the same model family with TensorRT. The benchmark pins PyTorch for all three releases.

1. At each sampled plane, extract a $64\times64$ intensity crop per detection. The two [FocusScoreNet](../src/detection/depth_runtime.py) checkpoints take one image channel and a scalar diameter condition. The reference backbone has a 16-channel stem and six depthwise-separable blocks with output widths 32, 32, 48, 64, 80 and 96. Spatial averaging, concatenation with the condition and a 64-unit hidden layer produce a scalar focus score. Training compares planes of the same particle. The argmax selects a slice. A score has no calibrated probability interpretation.
2. If the initial size required a fallback and is at most 75 µm, the enabled depth router uses a separate small-particle scorer. The CSV records the route. On the full reference grid this search evaluates 1,024 planes per detection.
3. At the selected focus, [SliceDiamModel](../src/diam/model.py) uses a convolutional stem, seven residual blocks ending at 192 channels, global means and a two-head regressor for log diameter and its uncertainty. A large-box safeguard replaces a learned diameter below 35% of the mean box side when that side is at least 250 µm. Inspect `final_diameter_source` before interpreting the result.

The regressor learns diameter in µm at the training pitch $p_t$ (10 µm/px for the packaged weights). At acquisition pitch $p$, the same pixel width represents a diameter $d=(p/p_t)d_t$. After any four-view calibration, HoloD3 applies this factor to the learned diameter and its uncertainty, **before** testing the large-box safeguard. The contrast measurement already has physical units. The [pitch experiment](particle-benchmark.md#sampling-and-diameter) compares this behavior with the original release outputs. The conversion does not compensate for blur, different particle shapes or inconsistent magnification.

## Phase-overlap estimator in v0.3.0

The [original phase-overlap preset](../configs/inference/phase-overlap.yaml) needs a 1,024 × 1,024 image, 10 µm/px, wavelength 0.6328 µm and 1,024 planes spaced 100 µm apart. It uses five files in addition to a detector. [Checkpoint identities](../models/production/manifest.json) and [the training and inference details](radial-depth.md) identify the compatible set.

On main, [optical scaling](optical-scaling.md) adapts the same five models to different sensor dimensions and optical sampling. The distances and bounds in this table are in reference units.

| File | Computation |
|---|---|
| `complex-mixed16.pt` | Rank a coarse scan at stride 16 including the last plane, giving 65 samples. Sixteen annuli supply mean, standard deviation and two harmonic magnitudes each. Neighboring planes and detection features condition the ranker. Rescore up to 13 separated peaks using aligned complex fields. |
| `axial-mixed16.pt` | Refine the fractional focus from intensity, real and imaginary crops plus four position, score and size features. Local propagation gives the field at the refined depth. |
| `area-phase.pt` | Estimate soft particle occupancy and a diameter uncertainty from intensity, phase-aligned real and imaginary parts and radial position. |
| `pair-overlap.json` | For low-quality choices with at least three alternatives including the initial peak, compare the choice to two challengers. An ensemble of 96 depth-five trees considers mask geometry, alignment, size, uncertainty and focus scores. The original wins ties. |
| `rim-large.pt` | Sample intensity and complex features around the predicted rim. The correction is bounded by 100 µm in depth and 2.5 µm in diameter, with depth clipped to the scan. |

Each cell of the $16\times16$ occupancy map spans $4\times4$ pixels. If $a_j$ is its logit, the area head estimates the disk-equivalent diameter as $8p\sqrt{(\sum_j \sigma(a_j)+10^{-5})/\pi}$. Object shape, overlap and a wrong focal plane all affect this estimate. The uncertainty head conditions on the selected crop and cannot account for missed particles.

Use `rim_depth_um` and `rim_diameter_um` together when present. Otherwise use `depth_um` and `final_diameter_um`. `z_um` and `rim_z_um` omit the start distance. [Output definitions](inference.md) also describe fallback flags and focus-comparison margins. Auto can select phase overlap for a supported dual-camera acquisition. The single-view experiment explicitly requests it and tests transfer beyond its training domain.
