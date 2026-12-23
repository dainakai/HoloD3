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

Private repository access is not redistribution permission. Never commit an access token or model binary.
