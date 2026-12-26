# Web UI

## Start the trusted-local server

```bash
uv run hf auth login
uv run holod3 fetch-models --scope production
uv run holod3 web
```

Open <http://127.0.0.1:7860>. The server opens with the experimental acquisition and **Phase overlap** set to **Auto**. Each job selects `phase-overlap-i56` for compatible dual-camera phase retrieval with installed weights and `portable-torch` otherwise. **On** enables the estimator for either mode. Outside the reference grid it selects [experimental optical scaling](optical-scaling.md), including for rectangular images. **Off** selects `portable-torch`. Starting the server with an explicit preset pins that preset and hides this selector.

The job result reports its effective preset and a warning for single Gabor or experimental scaling. The supplied weights were trained on dual-camera data. See [model files and optical requirements](inference.md#phase-overlap-presets).

The UI has no user accounts, authentication, or path sandbox. It can read paths visible to the HoloD3 process and execute GPU work. Detector checkpoints can contain executable pickle data, so use only checkpoints you created or obtained from a trusted source. Keep the default loopback binding. Do not use `--host 0.0.0.0` on an untrusted network.

The server accepts at most one queued/running full-pipeline job and rejects decoded detector images above 16,777,216 pixels. These resource guards are not an authentication boundary.

The **Particle detector** selector applies to both workflows. The default is YOLO26-L. [HoloD3 Center](center.md) uses the core installation and a local particle checkpoint. Start with `holod3 web --detector center` to select it on page load. For [RF-DETR Large](rfdetr.md), install its extra, supply its checkpoint and use `holod3 web --detector rfdetr`. Only the selected detector needs to be installed for each request.

## Detector-only workflow

1. In **MinIP particle detection**, either select an image upload or enter a local image path.
2. If both are supplied, the upload is used.
3. Select **Run detection**.
4. Wait for the status to report a detection count.
5. Inspect the annotated image and detection JSON shown below the form.

This route runs only the detector. It cannot infer depth or diameter from a MinIP image alone.

## Included full-pipeline demo

1. Leave **Acquisition YAML** set to the included `data/demo/experimental/acquisition.yaml` path.
2. Leave **Output directory** empty for a unique timestamped directory below `runs/web/`, or enter a new path.
3. Keep **Frame limit** at `1` for a quick check. Enter `0` for all six demo frames.
4. Leave the fallback controls unchanged. Depth routing applies only to the original depth models.
5. Leave the four checkpoint paths unchanged.
6. Select **Start full pipeline**.
7. The page polls the background job and shows `queued`, `running`, `complete`, or `failed` with a message.
8. On completion, use **Download particle CSV**, **Download run summary**, **Open animated 3D scatter**, and **Download run log**.

The browser may be closed after a job starts, but jobs are held only in server memory. Restarting the Web process clears the job list; files already written in the run directory remain.

## Custom acquisition

Create and validate an acquisition YAML from a template first:

```bash
cp configs/acquisitions/dual-camera-template.yaml my-acquisition/acquisition.yaml
uv run holod3 validate-acquisition my-acquisition/acquisition.yaml
```

Enter the resulting YAML path in **Acquisition YAML**. The YAML supplies image directories, optics, calibration, holography mode, and optional transforms; the Web form does not duplicate those scientific parameters.

## Custom checkpoints

Under **Auto**, leave depth and diameter fields empty to use the selected preset. A custom depth or diameter path selects the original pipeline. A detector override alone keeps automatic selection.

Detector-only inference uses the checkpoint configured at server startup for the selected detector. To set a custom checkpoint, use `holod3 web --detector center --detector-weights path/to/center.pt` or `holod3 web --detector rfdetr --detector-weights path/to/particles.pth`. The full pipeline accepts overrides under **Model checkpoint paths** for these roles.

- detector;
- primary depth scorer;
- fallback depth scorer; and
- diameter regressor.

Paths may be repository-relative or absolute. HoloD3 checks every checkpoint needed by the enabled routes before inference; the fallback depth checkpoint is optional when the depth router is disabled. The Web UI does not upload checkpoint files; large or untrusted model uploads are intentionally excluded.

## Gabor workflow

Use a validated `single_gabor` acquisition YAML in the same full-pipeline form. A warning in CLI validation and documentation indicates that packaged dual-camera-trained depth/diameter checkpoints are not scientifically calibrated for Gabor-domain crops. The Web UI executes the selected weights exactly; it does not suppress that domain limitation.

## Failure diagnosis

- **Missing checkpoint** — Use `holod3 fetch-models` for the production weights or `holod3 fetch-models --scope reconstruction` for just the depth and diameter weights. Supply the Center or RF-DETR checkpoint locally.
- **Acquisition schema/path error:** run `holod3 validate-acquisition` in a terminal for a focused diagnostic.
- **Existing output directory:** choose a new directory. Web jobs never overwrite prior results.
- **Backend error:** restart with `--preset portable-torch`; use `production` only with a compatible CUDA/TensorRT environment.
- **Long runtime:** reduce the frame limit. A full 1,024-plane reconstruction evaluates many particle crops.

The downloadable log contains internal command output but never needs an access token. Review logs before sharing because acquisition paths can reveal your own local directory choices.
