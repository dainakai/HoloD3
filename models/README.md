# Model artifacts

Checkpoint binaries are excluded from Git. Download the default production files from the pinned private Hugging Face revision.

```bash
uv run hf auth login
uv run holod3 fetch-models --scope production
uv run holod3 verify
```

## Semantic paths

| Role | Local path | Download scope |
| --- | --- | --- |
| YOLO26-L detector | `models/production/detector.pt` | production |
| [Optional HoloD3 Center detector](../docs/center.md) | `models/optional/center.pt` | local file only |
| [Optional RF-DETR Large detector](../docs/rfdetr.md) | `models/optional/rfdetr-large.pth` | local file only |
| Primary depth scorer | `models/production/depth-primary.pt` | production, reconstruction |
| Small-particle depth fallback | `models/production/depth-fallback.pt` | production, reconstruction |
| Diameter regressor | `models/production/diameter.pt` | production, reconstruction |
| Detector architecture initializer | `models/initializers/detector-architecture.pt` | reproduction |
| Detector fine-tuning initializer | `models/initializers/detector-baseline.pt` | reproduction |

`models/remote_manifest.json` pins remote paths, revision, byte sizes, SHA-256, and scopes. `models/production/manifest.json` records model roles, frameworks, training bundle IDs, selection notes, and training-input hashes.

`reconstruction` selects only the three depth and diameter weights. `production` adds YOLO26-L. `reproduction` downloads those four plus two detector initializers. `all` covers every artifact in the remote manifest.

For an optional detector, provide its checkpoint separately. Run `holod3 verify --detector center` or `holod3 verify --detector rfdetr` to check the selected reference checkpoint and the three reconstruction files.

## Phase-overlap inference

Install the [five reference files](../docs/inference.md#phase-overlap-presets) together under `models/experimental/phase-overlap/`. Their filenames, byte sizes and hashes are in the `phase_overlap` section of the [reference manifest](production/manifest.json). The optional detectors and phase-overlap files are supplied separately from the pinned production download and GitHub source archives. Use only trusted checkpoints.

```bash
uv run holod3 verify --detector center --phase-overlap
uv run holod3 config --detector center --acquisition data/demo/experimental/acquisition.yaml
```

This verification selects one detector and the five phase-overlap files. Use `--detector yolo` or `--detector rfdetr` to check another combination. The original depth and diameter models are required when falling back to an original preset. On dual-camera data, the optional `measurement-quality-large.json` scorer is specific to its training configuration, including the detector. It is unnecessary for inference.

Private repository access is not redistribution permission. Never commit an access token or model binary.
