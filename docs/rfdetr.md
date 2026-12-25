# Optional RF-DETR Large particle detector

Select `--detector rfdetr` to use RF-DETR for MinIP particle detection. The depth and diameter models, acquisition, fallback policy and particle CSV format stay the same. Existing presets and YAML files without a detector selection use YOLO26-L.

## Checkpoint

Place the trusted, single-class particle checkpoint at `models/optional/rfdetr-large.pth`. Its reference SHA-256 is recorded in [the model manifest](../models/production/manifest.json). This local file is outside the Git repository and the pinned Hugging Face download. A generic COCO checkpoint has the wrong class and query layout. The supported model is RF-DETR Large with one particle class, 600 queries, 600 selections and five training groups at 1,024 pixels.

For a compatible custom checkpoint, pass `--detector-weights path/to/particles.pth`. Verify its provenance and integrity yourself. The `verify` command checks the manifest paths and hashes. The pipeline verifies reference files that are still selected and checks that custom files exist. Detector checkpoints may contain executable pickle data.

## Installation without Ultralytics

Run these commands from the checkout. A separate environment keeps the default installation intact. Authenticate to the private model repository if you need the three reconstruction checkpoints. Skip the download if those files are already present.

```bash
UV_PROJECT_ENVIRONMENT=tmp/rf-only uv sync --frozen --no-default-groups --extra rfdetr
tmp/rf-only/bin/holod3 fetch-models --scope reconstruction
tmp/rf-only/bin/holod3 verify --detector rfdetr
tmp/rf-only/bin/holod3 demo --preset portable-torch --detector rfdetr --limit 1 --run-dir runs/demo-rfdetr
```

These commands use the portable Torch preset. The first command and the local detector checkpoint are sufficient for detector-only inference. On Windows use `tmp/rf-only/Scripts/holod3.exe` and set `UV_PROJECT_ENVIRONMENT` in your shell. For pip, use `pip install -e '.[rfdetr]'` in a fresh environment. A plain pip installation includes the shared package only. See [third-party notices](../THIRD_PARTY_NOTICES.md) for licensing and distribution limits.

## Switching detectors

The core installation supports [HoloD3 Center](center.md) with its local checkpoint. The default uv groups include YOLO. Add the RF-DETR extra to choose among all three detectors at runtime. Use a fresh output directory for each run.

```bash
uv run --frozen --extra rfdetr holod3 detect data/demo/experimental/minip/005302.png \
  --detector rfdetr --output runs/rf/detections.json --annotated-output runs/rf/particles.png
uv run --frozen --extra rfdetr holod3 infer --preset portable-torch \
  --acquisition data/demo/experimental/acquisition.yaml --detector rfdetr --run-dir runs/rf-pipeline
uv run --frozen --extra rfdetr holod3 web --detector rfdetr
```

Use `--detector yolo` to switch back. The [Web UI](web-ui.md) has one detector selector for both forms. For Python, configure both interfaces with the same object.

```python
from holod3 import HoloD3Pipeline, ParticleDetector, PipelineConfig

config = PipelineConfig.preset("portable-torch").with_detector("rfdetr")
boxes = ParticleDetector(config=config).predict("data/demo/experimental/minip/005302.png")
pipeline = HoloD3Pipeline(config)
```

## Detector settings

| Setting | YOLO26-L | RF-DETR Large |
| --- | ---: | ---: |
| MinIP upper intensity mapped to 255 | 75 | 255 |
| Confidence threshold | 0.10 | 0.25 |
| Overlap threshold | 0.15 | 0.50 |
| Default input side [px] | 1024 | 1024 |
| Maximum predictions per frame | 600 | 600 |

RF-DETR receives the original 8-bit MinIP intensity in three identical channels and runs in FP32. Queries for the background class are removed. A lower-scoring box is suppressed when the center distance is at most 35% of the smaller box's longest side and either IoU reaches the overlap threshold or at least 90% of the smaller area is covered. This keeps nearby particles with distinct centers. The 600-query limit remains even when the configured output cap is higher.

Switching detectors replaces the three detector-specific intensity, confidence and overlap defaults. Other settings carry over. To customize them, export a starting configuration with `holod3 config --preset portable-torch --detector rfdetr > my-rf.yaml`, edit the `detection` section, and pass `--preset my-rf.yaml`. Explicit YAML values take precedence for the selected backend. An RF-DETR-only YAML may omit `models.yolo`. The compatible `runtime.yolo_device` key controls the selected detector. Use `--detector-device` with `demo` or `infer` to override it.

## What to validate

In a local comparison, center-matched F1 on nine experimental validation frames was 0.985 for RF-DETR, 0.979 for default YOLO and 0.988 for YOLO with unmodified MinIP intensities. These frames contributed to model selection. On the 12-frame synthetic benchmark, RF-DETR detected 174 of 334 particles in the 25–60 µm bin and 860 of 1,012 in the 400–500 µm bin. Default YOLO detected 258 and 486, respectively. Matches used a one-to-one assignment within 8 pixels. Check the target diameter distribution and false positives on representative data before switching. The RF-DETR option covers inference. The existing YOLO training reproduction workflow is unchanged.
