# Other sensors and optics

Use the dimensions, wavelength and effective pixel pitch of your instrument. On main, `--phase-overlap` lets the five phase models work with other image sizes, depth intervals and wavelengths. The option is experimental. The [measurements below](#measured-accuracy) use synthetic holograms.

## Try a rectangular sensor

The repository includes [primary](../data/demo/green/primary/0001.png) and [secondary](../data/demo/green/secondary/0001.png) 768 × 640 holograms, a [dual-camera acquisition](../data/demo/green/dual.yaml) and the [positions and diameters of 60 disks](../data/demo/green/truth.csv). They use 532 nm light and a pitch of 6.5 µm/px. The [single-camera file](../data/demo/green/single.yaml) uses the same primary exposure. You can validate the images and inspect the configuration without model weights.

```bash
A=data/demo/green/dual.yaml
uv run holod3 validate-acquisition "$A"
uv run holod3 config --acquisition "$A" --phase-overlap --detector center
```

For inference, install the [Center checkpoint and five phase files](../models/README.md) separately. The production download omits these optional models. No retraining is needed to run this example.

```bash
uv run holod3 verify --detector center --phase-overlap
uv run holod3 infer --acquisition "$A" --phase-overlap \
  --detector center --run-dir runs/green
```

Open `runs/green/particles_3d.csv`. Use **`rim_depth_um` and `rim_diameter_um`** for the final estimates. The depth includes the first plane's physical distance. `rim_z_um` measures distance from that plane. The diameters already include the pitch conversion. The simulated truth uses zero-based pixel centers and absolute depth.

## Choose the estimator

| Selection | Effect |
| --- | --- |
| Auto, the default | Keeps the original policy. Phase overlap runs only on the reference grid with positive dual-camera phase retrieval and installed weights. Other acquisitions use the original models. |
| `--phase-overlap` | Uses `phase-overlap-i56` on the reference grid. Selects `phase-overlap-scaled` elsewhere. Both accept a single Gabor image or two views. |
| `--preset phase-overlap-scaled` | Always uses the scaled search and direct minimum intensity projection (MinIP). The measurements below use this setting, including on Reference. |
| `--no-phase-overlap` | Keeps the original estimator. For a portable PyTorch run, choose `--preset portable-torch`. |

The reference grid is 1,024 × 1,024 px at 10 µm/px, with wavelength 632.8 nm and 1,024 planes spaced 100 µm apart. The original `phase-overlap`, `phase-overlap-i32` and `phase-overlap-i56` presets keep their [sampling requirements](inference.md#phase-overlap-presets). The 56-tap interpolation accelerator also needs 1,536 px padding, a projection step of two and a compatible GPU. Scaling uses the supplied MinIP when present or computes the requested projection planes directly.

In the [Web UI](web-ui.md), choose **On**. In Python use `HoloD3Pipeline(phase_overlap=True)`. For CPU use or a custom detector, check the [Python API](integration.md). A named preset pins the configuration. The [original fallback](inference.md#presets) for `infer` and Python uses TensorRT.

## Set the acquisition

Set the [acquisition fields](acquisitions.md) after any transforms. For example, the dual-camera sample uses

```yaml
optics:
  image_size_px: [768, 640]  # [width, height], or a single side for a square
  wavelength_um: 0.532
  pixel_pitch_um: 6.5
  reconstruction_start_um: 40300
  slice_spacing_um: 60
  slice_count: 512
  phase_retrieval_distance_um: 16500
reconstruction:
  phase_retrieval_iterations: 3
  fft_padding_side: auto  # resolves to 1152 for this example
  minip_slice_step: 2
```

Use the wavelength in the propagation medium and the effective pitch in the plane being reconstructed. Account for magnification and binning. The two axes must have equal pitch. Use `fft_padding_side: auto` for about 1.5 times the longer side or enter a padded size with the same parity as that side. Both sensors must map to the same pixel grid after registration.

The [reconstruction](../holod3/reconstruction.py) imposes amplitude constraints over the measured rectangle. It then fills the square working field with the mean complex amplitude outside that rectangle and crops the projection back to the sensor. The top-left pixel stays at the origin. Particle crops exclude the extra border from the valid aperture. Rectangular images use PyTorch for crop and profile operations on the selected device.

The full pipeline preserves the image aspect ratio. Center and RF-DETR get mean padding on the short side. YOLO uses its own letterboxing. The scaled preset enables `detection.use_native_size` for Center (long side rounded up to an even integer) and YOLO (multiple of 32). RF-DETR keeps its configured resolution. Set `detection.use_native_size` to `false` in a saved inference YAML to use `detection.image_size` instead. Verify detector recall again after changing resolution.

Detector choice matters. On the single example pair above, Center and RF-DETR each matched 60 of 60 targets at 4 px, with no false positives. The default YOLO detector matched 57 targets and returned eight additional detections. This one-frame check illustrates why the results below hold the detector fixed.

## Measured accuracy

Six setups cover a range of pitches, wavelengths, depths and particle sizes. Each row below uses five scenes. Single and dual views of a given setup share the primary images and ground truth. Each pair compares `portable-torch` and `phase-overlap-scaled` on the same native-size Center detector, with no weight updates or per-case calibration. The original estimator includes the [pitch conversion](inference.md#diameter-units).

At a 4 px gate the scaled estimator reduced mean absolute error in both depth and diameter for all ten combinations. Both runs matched 5,461 of 5,470 target observations with no false positives. A particle seen in both modes contributes once per mode. In the 768 × 640 dual-camera case, the 95th percentile of absolute depth error fell from 146.77 to 17.80 µm. The largest remaining depth MAE was 40.73 µm in the Coarse single-camera case.

| Case | View | Matched / truth | Depth MAE (µm) | Diameter MAE (µm) |
| --- | --- | ---: | ---: | ---: |
| Small | single | 156 / 160 | 16.07 → 4.79 | 0.406 → 0.144 |
| Small | dual | 160 / 160 | 19.09 → 3.40 | 0.728 → 0.100 |
| Green | single | 300 / 300 | 40.04 → 12.03 | 0.808 → 0.226 |
| Green | dual | 300 / 300 | 43.44 → 6.32 | 1.371 → 0.161 |
| Wide | single | 899 / 900 | 68.20 → 23.52 | 1.217 → 0.338 |
| Wide | dual | 900 / 900 | 66.96 → 12.58 | 2.120 → 0.242 |
| Fine | single | 450 / 450 | 16.23 → 3.86 | 0.872 → 0.201 |
| Reference | single | 696 / 700 | 67.93 → 21.73 | 1.266 → 0.349 |
| Reference | dual | 700 / 700 | 76.41 → 12.09 | 2.075 → 0.255 |
| Coarse | single | 900 / 900 | 123.22 → 40.73 | 1.399 → 0.438 |

Values are ordered **original → scaled**. Each XY gate uses a fresh [one-to-one assignment](particle-benchmark.md#matching-distributions-and-interpretation) of detector centers to targets. Depth and diameter errors include matched particles only. Two frames can have the same recall and very different depth errors. Check the 95th percentile as well as the mean.

[Download all five gates and error summaries](benchmarks/particles/optics.csv) for recall, precision, F1, XY distance, depth and diameter errors. Pipeline time is elapsed seconds from `pipeline_summary.json` divided by five on one RTX 4060 Ti. It includes preparation, detection and measurement, with visualization disabled. Each preset ran once per condition on a shared workstation. Treat timings as indicative. The two presets also differ in batching, process startup and runtime optimizations. These times have a different boundary from the end-to-end CLI timings in the [release comparison](particle-benchmark.md).

## Test conditions

| Case | Sensor (px) | λ (nm) | Pitch (µm/px) | Depth (mm) | Planes × step (µm) | Diameter (µm) | Disks/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 512 × 512 | 532 | 3.45 | 11–21.98 | 550 × 20 | 14–69 | 32 |
| Green | 768 × 640 | 532 | 6.5 | 40.30–70.96 | 512 × 60 | 26–130 | 60 |
| Wide | 1536 × 1024 | 532 | 10 | 94–190.25 | 771 × 125 | 40–200 | 180 |
| Fine | 1024 × 1024 | 632.8 | 5 | 15–27.75 | 256 × 50 | 20–65 | 90 |
| Reference | 1024 × 1024 | 632.8 | 10 | 80.20–182.50 | 1024 × 100 | 40–200 | 140 |
| Coarse | 1024 × 1024 | 632.8 | 15 | 130–206.50 | 256 × 300 | 120–375 | 180 |

Fine and Coarse have only the primary exposure. The dual-camera runs use separations of 4.7, 16.5, 39 and 33.05 mm for Small, Green, Wide and Reference respectively. Each uses three retrieval iterations. All runs use every second acquisition plane for the MinIP. The [generator](../benchmarks/particles/optics.py) reuses the [disk simulation](particle-benchmark.md) with independent random streams for the three new cases. See the [reproduction commands](../benchmarks/particles/README.md#optical-scaling-study).

**What transfers to a new instrument?** The tests cover opaque disks about 4–25 pixels across, sampled away from the border. Particle centers have a minimum separation of the sum of their radii plus two pixels. Five simulated scenes per setup cannot establish an operating envelope for real sensors. Compare known diameters and depths at the near, middle and far planes. Inspect missed particles, signed bias and large errors by size. Check registration, background, aperture, noise, crowding and twin images in single Gabor measurements. Keep Auto or the original Torch preset if the comparison on your targets favors it.

## How the conversion works

The [angular spectrum method](algorithms.md#optical-reconstruction) uses the actual wavelength, pixel pitch, camera separation and first-plane distance. The [search grid](../holod3/phase_grid.py) converts between the model's reference units and physical lengths. With $p$ and $\lambda$ in micrometres, the two factors are

$$
S_{xy}=\frac{p}{10},\qquad
S_z=S_{xy}^2\frac{0.6328}{\lambda}.
$$

The axial scale preserves $\lambda\,\Delta z/p^2$ for each defocus step in the Fresnel approximation. Higher spatial frequencies in the exact angular spectrum can still differ. The physical start distance $z_0$ remains unchanged.

- **Search.** One model step is $100 S_z$ µm. The coarse scan visits planes $1600 S_z$ µm apart and includes the exact final depth, even for a fractional last step. The same units govern peak separation, local refocusing and axial corrections. The ±360 µm axial limit becomes ±$360 S_z$ µm.
- **Size.** Model inputs use the measured ROI diameter divided by $S_{xy}$. Image coordinates stay in pixels. The phase area diameter and its linear uncertainty are multiplied by $S_{xy}$ before the physical fallback rule. A fallback diameter is already physical.
- **Rim.** The final correction is bounded by $100 S_z$ µm in depth and $2.5 S_{xy}$ µm in diameter. Depth is clipped to the actual interval $[z_0,z_0+(N-1)\Delta z]$. The original estimates remain available.
- **Output.** `coarse_slice`, `slice_before_axial` and `slice_refined` use the one-based acquisition grid and can be fractional. `slice` is the nearest acquisition plane. The `phase_scaling` field in `pipeline_summary.json` records the two factors, effective step, coarse interval, sampled plane count and depth span.

For Green, one model step is 50.255 µm. The search uses 40 coarse planes over 30.66 mm. The input file still describes 512 planes at 60 µm spacing. Do not apply the factors again to CSV coordinates or diameters.

## Memory and limits

Use the full acquisition range with at least two planes. The optional frame correction and interpolated projection are unavailable in scaled mode. The five matching [phase checkpoints](inference.md#phase-overlap-presets) remain required. Other experimental heads retain their training grids.

For $P$ coarse planes, longer dimension $L$ and padded side $M$, the complex field cache needs $8P\min(M,L+128)^2$ bytes. The 4,096 MiB default is an upper limit. FFT buffers, model weights and other working memory are additional. A smaller pitch or a longer depth range can increase $P$ substantially. For a large scan, save `holod3 config --preset phase-overlap-scaled` to a YAML file, adjust `runtime.complex_field_cache_mib` to the available memory and pass its path to `--preset`. A shorter physical interval also reduces memory use.
