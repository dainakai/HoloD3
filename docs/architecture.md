# Architecture

HoloD3 separates portable acquisition geometry from model/runtime policy and converges all interfaces on one executable pipeline.

```mermaid
flowchart TD
    A[acquisition.yaml] --> BG[optional temporal background correction per camera]
    BG --> B{holography mode}
    B -->|dual_phase_retrieval| C[primary + registered secondary intensity]
    B -->|single_gabor| D[single intensity image]
    C --> E[alternating amplitude constraints]
    D --> F[zero-phase sqrt intensity wavefront]
    E --> G[angular-spectrum propagation]
    F --> G
    A --> H{MinIP supplied?}
    H -->|yes| I[ordered MinIP transforms]
    H -->|no| G
    G --> J[minimum intensity projection]
    I --> K[model-ready MinIP]
    J --> K
    K --> L[YOLO26-L, HoloD3 Center or RF-DETR Large]
    L --> M[depth crop center and conditioning diameter]
    M --> N[primary depth score over selected slices]
    N --> O{small fallback route?}
    O -->|yes| P[fallback depth score]
    O -->|no| Q[selected slice]
    P --> Q
    Q --> R[diameter model at selected slice]
    R --> S{large underprediction rule?}
    S -->|yes| T[contrast-area diameter]
    S -->|no| U[learned diameter]
    T --> V[particles_3d.csv]
    U --> V
    V --> W[particles_3d.html]
```

The diagram shows the original focus and diameter route. The [algorithm guide](algorithms.md) also covers the phase-overlap path, which refines competing complex fields and corrects the final measurement at the rim. See the [particle benchmark](particle-benchmark.md) for a controlled comparison of both routes.

## Public package

- `holod3/acquisition.py` validates acquisition schema, resolves relative paths, synchronizes image stems, and selects frames.
- `holod3/transforms.py` normalizes images and resolves built-in or user-provided transform functions.
- `holod3/background.py` prepares corrected holograms and a shared acquisition for MinIP and depth/diameter inference.
- `holod3/reconstruction.py` implements shared dual-camera phase retrieval, single-Gabor initialization, propagation setup, distortion calibration, and MinIP generation.
- `holod3/minip_interpolation.py` plans the optional 32-tap complex-field approximation and checks its spectral response. `src/common/cuda_minip_interpolation.py` retains a ring of measured planes on the GPU. Only MinIP preparation uses this buffer.
- `holod3/config.py` validates inference model/runtime/fallback policy.
- `holod3/pipeline.py` exposes the Python facade and invokes the executable core.
- `holod3/detector.py` shares MinIP preprocessing and batch inference between the direct API and the pipeline. `holod3/center_backend.py` decodes peaks and refines boxes, with shifted-view merging in `holod3/center_shift.py`. `holod3/rfdetr_backend.py` loads the RF-DETR particle checkpoint and removes duplicate queries.
- `holod3/visualization.py` builds self-contained Plotly animations.
- `holod3/datasets.py` installs private dataset bundles safely and atomically.
- `holod3/web.py` provides the trusted-local asynchronous Web workflow.

## Executable core

`src/pipeline/run_pipeline_fused.py` is the only complete pipeline entry point. It optionally corrects temporal backgrounds, prepares MinIP inputs, runs detector and ROI measurement stages, and invokes the fused depth/diameter core. The original presets use direct MinIP reconstruction. The [approximation requested by phase-overlap-i56](inference.md#approximate-minip-for-both-camera-modes) can change detector outputs. Background estimation uses the complete acquisition while later stages process the selected frames. `src/preprocessing/` contains the two-pass numerical correction and optional CUDA median kernels.

The ROI stage uses the predicted center for [HoloD3 Center](center.md) and the contrast centroid when available for YOLO26-L and [RF-DETR](rfdetr.md). All three use the contrast-area measurement for the conditioning diameter when available.

`src/detection/depth_and_slice_fused.py` groups rows by frame, loads transformed raw holograms, creates a mode-specific wavefront, propagates through configured slices, crops particle regions, evaluates depth scores, selects a slice, and evaluates diameter without materializing a full 3D volume on disk.

The fused core receives all optical values from `AcquisitionConfig`; camera IDs, scene numbers, workspace names, fixed acquisition directories, and hard-coded physical scales are not part of its interface.

## Reconstruction conventions

Inputs represent intensity. Dual-camera mode uses square-root amplitude constraints at two planes for the configured iteration count. Single-Gabor mode uses square-root amplitude and zero phase at one plane.

Both paths use angular-spectrum transfer functions. The wavefront is mean-padded to `fft_padding_side`, propagated to `reconstruction_start_um`, and advanced by `slice_spacing_um`. Central `image_size_px × image_size_px` planes feed learned crop scoring.

The public coordinate convention is:

- `x_um = seg_xc × pixel_pitch_um`
- `y_um = seg_yc × pixel_pitch_um`
- `z_um = (position - 1) × slice_spacing_um`
- `depth_um = reconstruction_start_um + z_um`

The position is `slice` in the original presets. [Local refinement](refinement.md) uses `slice_refined` for physical coordinates and keeps a rounded integer `slice` for indexing. It propagates a small complex patch to the continuous position for the diameter input.

## Model roles

The four model roles use the following default filenames. The [model directory](../models/README.md) lists the optional detector paths.

- `detector.pt`
- `depth-primary.pt`
- `depth-fallback.pt`
- `diameter.pt`

The primary and fallback depth checkpoints share the FocusScoreNet family but differ in training data and routing role. The diameter checkpoint is a combined focused/dense SliceDiamModel.

## Fallback boundaries

Fallbacks operate on row-level measurement metadata and remain optional. They never silently replace a missing checkpoint or failed backend. Backend requirements and model-file integrity are validated separately.

Every final row records the selected depth checkpoint, depth route, conditioning-diameter method, learned diameter, fallback decision, final diameter source, and the exact checkpoint SHA-256/byte size. Run JSON uses portable path identifiers so sharing a result does not expose the workstation root.

## Extension points

- Add instrument preprocessing through transform plugins, not core forks.
- Add acquisition modes in `holod3/reconstruction.py` while preserving the normalized wavefront contract.
- Add model variants through inference YAML or API model overrides.
- Add downstream analysis from `particles_3d.csv`; temporal tracking is intentionally outside this repository.

Unit tests exercise each boundary independently. Full GPU smoke tests verify that the public facade and executable core use the same acquisition and model policy.
