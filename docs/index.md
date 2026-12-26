# Holographic particle measurement

HoloD3 measures particle position, depth and diameter from inline holograms. It accepts a single exposure or two synchronized camera views. Each output row describes one particle in one frame.

<!-- particle-figure -->

## Run one frame

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The demo images are in the repository. The production weights require access to the [private model repository](../models/README.md). To inspect results without the weights, open the [interactive benchmark](benchmarks/particles/index.html).

```bash
git clone https://github.com/dainakai/HoloD3.git
cd HoloD3
uv sync --frozen
uv run hf auth login
uv run holod3 fetch-models --scope production
uv run holod3 verify
uv run holod3 demo --limit 1
```

Open `runs/demo/particles_3d.html` to inspect the reconstruction. The numeric measurements are in `particles_3d.csv`. With the production weights alone, the demo uses PyTorch. A CUDA GPU is useful for the full 1,024-plane scan.

## Measure your own images

Start with [acquisition configuration](acquisitions.md). Enter the effective pixel pitch in the object plane, the wavelength and the reconstruction range. Check the [inference settings](inference.md) before processing a sequence. The [Python API](integration.md) and [Web UI](web-ui.md) share this pipeline.

For a rectangular sensor use `image_size_px: [width, height]`. The [other sensors and optics guide](optical-scaling.md) includes a 532 nm example and measured errors for six optical setups. Use `--phase-overlap` to try the scaled estimator outside the reference grid.

| Quantity | CSV columns | Interpretation |
| --- | --- | --- |
| Lateral position | `x_um`, `y_um` | Position in the image plane |
| Depth | `depth_um` | Distance including the reconstruction start |
| Diameter | `final_diameter_um` | Physical size after the fallback rule |

With phase overlap, read `rim_depth_um` and `rim_diameter_um` as a pair. On main, the intensity regressor converts its output to the [acquisition pitch](inference.md#diameter-units) automatically. Read the CSV directly, including when the pitch differs from 10 µm/px.

## Evaluate the measurements

The [methods guide](algorithms.md) describes wave propagation, lateral detection, focus selection and size estimation. The [model card](model-card.md) identifies the training data and limitations of each estimator.

The [particle benchmark](particle-benchmark.md) uses the same simulated targets to compare HoloD3 revisions and the public RIHVR implementation. In the [interactive figures](benchmarks/particles/index.html), change the distance gate, compare the tails of the error distributions and inspect individual detections. You can [download the input images and ground truth](benchmarks/particles/HoloD3-synthetic-v1.zip) to score another method.

## Citation

Cite the [archived HoloD3 release](https://doi.org/10.5281/zenodo.22125418) and record the commit, detector, preset, checkpoint hashes and acquisition settings with your results. The [reproduction guide](../benchmarks/particles/README.md) lists the versions used for the benchmark.
