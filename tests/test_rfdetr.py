"""RF-DETR integration contracts, including installations without Ultralytics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from holod3.artifacts import load_remote_manifest
from holod3.cli import main
from holod3.config import PipelineConfig, repository_root
from holod3.detector import ParticleDetector
from holod3.rfdetr_backend import particle_boxes
from holod3.web import create_app
from src.detection import raw_detect_best


def predictions(*rows: tuple[float, ...]) -> SimpleNamespace:
    data = np.asarray(rows, dtype=float).reshape(-1, 6)
    return SimpleNamespace(xyxy=data[:, :4], confidence=data[:, 4], class_id=data[:, 5].astype(int))


def test_rfdetr_config_does_not_require_yolo(tmp_path: Path) -> None:
    value = PipelineConfig.preset("portable-torch").to_dict()
    del value["models"]["yolo"]
    value["models"]["rfdetr"] = "particles.pth"
    value["detection"] = {"backend": "rfdetr"}
    config = PipelineConfig.from_mapping(value)
    assert config.detection.confidence == 0.25
    assert config.detection.nms_iou == 0.5
    assert config.detection.contrast_input_max == 255
    for name in config.models.paths().values():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert "yolo" not in config.require_model_files(tmp_path)
    assert PipelineConfig.from_mapping(config.to_dict()) == config
    assert config.with_detector("yolo").detection.confidence == 0.10
    with pytest.raises(ValueError, match="Unknown detector"):
        config.with_detector("other")
    with pytest.raises(ValueError, match="models.rfdetr"):
        config.with_models(rfdetr=None)
    with pytest.raises(FileNotFoundError, match="rfdetr"):
        config.with_detector("rfdetr", weights="missing.pth").require_model_files(tmp_path)


def test_reconstruction_download_excludes_detector_checkpoints() -> None:
    entries = load_remote_manifest()["artifacts"]
    assert {Path(item["path"]).stem for item in entries if "reconstruction" in item["scopes"]} == {
        "depth-primary",
        "depth-fallback",
        "diameter",
    }


def test_particle_query_suppression() -> None:
    result = predictions(
        (1, 0, 11, 10, 0.70, 0),  # near duplicate
        (0, 0, 10, 10, 0.95, 0),
        (4, 4, 6, 6, 0.92, 0),  # contained and concentric
        (8, 4, 10, 6, 0.90, 0),  # contained but a different center
        (12, 0, 21, 10, 0.96, 1),  # background slot
        (22, 0, 30, 10, 0.80, 0),
        (40, 0, 40, 10, 0.99, 0),  # degenerate
        (50, 0, 52, 10, 0.12, 0),
    )
    boxes, scores, classes = particle_boxes(result, confidence=0.25, iou=0.5, max_detections=2)
    np.testing.assert_array_equal(scores, [0.95, 0.90])
    np.testing.assert_array_equal(boxes, [[0, 0, 10, 10], [8, 4, 10, 6]])
    np.testing.assert_array_equal(classes, [0, 0])
    assert len(particle_boxes(predictions(), confidence=0.25, iou=0.5, max_detections=10)[0]) == 0


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    weights = tmp_path / "particle.pth"
    weights.touch()

    class FakeRFDETR:
        model_config = SimpleNamespace(num_classes=1, model_name="RFDETRLarge")

        @classmethod
        def from_checkpoint(cls, path: Path, **kwargs: object) -> FakeRFDETR:
            assert path == weights
            assert kwargs == dict(device="cpu", resolution=1024, num_queries=600, num_select=600, group_detr=5)
            return cls()

        def predict(self, images: list[np.ndarray], **kwargs: object) -> object:
            assert kwargs == dict(threshold=0.25, shape=(1024, 1024), include_source_image=False)
            outputs = []
            for image in images:
                assert image.shape == (24, 32, 3)
                if image.max() == 0:
                    outputs.append(predictions())
                else:
                    assert image.max() == 60
                    outputs.append(predictions((2, 3, 14, 9, 0.9, 0), (2, 3, 15, 9, 0.8, 0)))
            return outputs[0] if len(images) == 1 else outputs

    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETR=FakeRFDETR))
    return weights


def test_direct_and_raw_batch_agree_without_ultralytics(
    fake_model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = PipelineConfig.preset("portable-torch").with_detector("rfdetr", weights=fake_model)
    detector = ParticleDetector(config=config, device="cpu")
    images = tmp_path / "frames"
    images.mkdir()
    for number, pixel in [(1, 60), (2, 0), (10, 60)]:
        assert cv2.imwrite(str(images / f"{number}.png"), np.full((24, 32), pixel, dtype=np.uint8))
    direct = detector.predict_directory(images)
    assert direct.attrs["image_count"] == 3
    assert direct["center_x"].tolist() == [8.0, 8.0]
    assert direct["center_y"].tolist() == [6.0, 6.0]
    output = tmp_path / "raw.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "raw_detect_best.py",
            "--detector",
            "rfdetr",
            "--device",
            "cpu",
            "--weights",
            str(fake_model),
            "--image-dir",
            str(images),
            "--batch-size",
            "2",
            "--out-csv",
            str(output),
        ],
    )
    raw_detect_best.main()
    raw = pd.read_csv(output)
    assert raw["frame"].tolist() == [0, 2]
    assert raw["file"].tolist() == direct["file"].tolist() == ["1.png", "10.png"]
    assert raw["raw_row_id"].tolist() == [0, 1]
    assert raw["raw_det_id"].tolist() == [0, 0]
    np.testing.assert_allclose(raw[["xcn", "ycn", "wn", "hn"]], [[0.25, 0.25, 0.375, 0.25]] * 2)
    assert pd.read_csv(tmp_path / "frame_stats.csv")["n_detections"].tolist() == [1, 0, 1]
    assert json.loads((tmp_path / "raw_detection_summary.json").read_text())["detector"] == "rfdetr"


def test_cli_and_pipeline_select_only_the_configured_models(
    fake_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = PipelineConfig.preset("portable-torch").with_detector("rfdetr", weights=fake_model)
    assert config.required_model_fields() == {"rfdetr", "depth_primary", "depth_fallback", "diameter"}
    args = [
        "infer",
        "--preset",
        "portable-torch",
        "--detector",
        "rfdetr",
        "--device",
        "cpu",
        "--dry-run",
        "--acquisition",
        str(repository_root() / "data/demo/experimental/acquisition.yaml"),
        "--run-dir",
        str(tmp_path / "run"),
        "--detector-weights",
        str(fake_model),
        "--depth-primary-weights",
        str(fake_model),
        "--depth-fallback-weights",
        str(fake_model),
        "--diameter-weights",
        str(fake_model),
    ]
    assert main(args) == 0
    command = capsys.readouterr().out
    assert "--detector rfdetr" in command and "--detector-device cpu" in command
    assert "--yolo" not in command and "detector.pt" not in command
    assert "--conf 0.25" in command and "--iou 0.5" in command and "--contrast-in-max 255" in command
    assert main(["demo", "--detector", "rfdetr", "--yolo-weights", "wrong.pt"]) == 2


def test_web_request_switches_detector_without_changing_default(fake_model: Path, tmp_path: Path) -> None:
    config = PipelineConfig.preset("portable-torch").with_models(rfdetr=str(fake_model)).with_runtime(yolo_device="cpu")
    app = create_app(config=config, run_root=tmp_path)
    image = tmp_path / "image.png"
    assert cv2.imwrite(str(image), np.full((24, 32), 60, dtype=np.uint8))
    client = app.test_client()
    assert "RF-DETR Large" in client.get("/").get_data(as_text=True)
    result = client.post("/api/detect", json={"image_path": str(image), "detector": "rfdetr"})
    assert result.status_code == 200
    assert result.json["detector"] == "rfdetr" and result.json["count"] == 1
    assert app.extensions["holod3_detector"].backend == "yolo"
    assert client.post("/api/detect", json={"detector": "unknown"}).status_code == 400
    assert client.post("/api/pipeline", json={"acquisition": "demo", "detector": "unknown"}).status_code == 400


def test_reference_manifest_switches_only_the_detector() -> None:
    from holod3.artifacts import load_production_manifest

    original = load_production_manifest()["artifacts"]
    alternate = load_production_manifest(detector="rfdetr")["artifacts"]
    assert original[0]["path"] == "models/production/detector.pt"
    assert alternate[0]["path"] == PipelineConfig.preset().with_detector("rfdetr").models.rfdetr
    assert len(alternate[0]["sha256"]) == 64
    assert original[1:] == alternate[1:]


@pytest.mark.integration
def test_local_rfdetr_particle_checkpoint() -> None:
    config = PipelineConfig.preset("portable-torch").with_detector("rfdetr")
    detector = ParticleDetector(config=config, device="cpu")
    if not detector.weights.exists():
        pytest.skip("optional RF-DETR particle checkpoint is unavailable")
    pytest.importorskip("rfdetr")
    detections = detector.predict(repository_root() / "data/demo/experimental/minip/005302.png")
    assert 300 < len(detections) <= config.detection.max_detections
    assert all(
        box.class_id == 0
        and box.confidence >= config.detection.confidence
        and 0 <= box.x1 < box.x2 <= box.image_width
        and 0 <= box.y1 < box.y2 <= box.image_height
        for box in detections
    )
