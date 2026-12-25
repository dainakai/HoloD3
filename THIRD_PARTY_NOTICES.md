# Third-party notices

HoloD3 depends on third-party Python packages. Direct and transitive versions are recorded in `pyproject.toml` and `uv.lock`; each package remains subject to its upstream license.

The Git repository and its source archives do not contain model checkpoints. The production detector and its two training initializers are Ultralytics YOLO checkpoints downloaded separately from a private model repository. Embedded checkpoint metadata reports Ultralytics versions and applicable upstream terms. The HoloD3 MIT License does not replace or relax those terms.

The default uv environment includes Ultralytics. Review the [Ultralytics licensing options](https://www.ultralytics.com/license) for its AGPL-3.0 and Enterprise terms. The [optional RF-DETR installation](docs/rfdetr.md) can omit Ultralytics and its detector weights entirely.

[HoloD3 Center](docs/center.md) is a project-specific PyTorch implementation. Its training starts from random initialization and uses no Ultralytics or RF-DETR weights. The [HoloD3 software license](LICENSE.md) covers the source code. The local particle checkpoint is excluded from the repository and has no public redistribution grant here.

Roboflow lists [RF-DETR Large and the RF-DETR 1.8.3 package](https://pypi.org/project/rfdetr/1.8.3/) under [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Check the [upstream model table](https://github.com/roboflow/rf-detr) before using other variants. Preserve the applicable license, attribution and notices when redistributing covered components. The local particle fine-tune has no public distribution grant in this repository. Review its provenance and permissions separately from the upstream code and weights.

The Git-tracked experimental demo, private experimental annotations, and training/evaluation datasets are not covered by the HoloD3 MIT License and do not have a public redistribution grant in this repository. Repository or Hugging Face access does not imply permission to redistribute them.

Review upstream notices for Torch, Torch-TensorRT, Ultralytics, OpenCV, Flask, Plotly, NumPy, pandas, Pillow, SciPy, Matplotlib, PyYAML, Hugging Face Hub, zstandard, and other packages resolved in `uv.lock` before redistribution or deployment.
