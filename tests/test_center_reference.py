"""Check the Center reference files independently of the other detector backends."""

from __future__ import annotations

import sys

import pytest

from holod3 import ParticleDetector, PipelineConfig
from holod3.artifacts import load_production_manifest, load_remote_manifest, verify_production_artifacts
from holod3.config import repository_root


def test_center_manifest_switches_only_the_detector() -> None:
    default = load_production_manifest()["artifacts"]
    center = load_production_manifest(detector="center")["artifacts"]
    config = PipelineConfig.preset("portable-torch")
    assert config.detection.backend == "yolo"
    assert default[0]["path"] == config.models.yolo
    assert center[0]["path"] == config.with_detector("center").models.center == "models/optional/center.pt"
    assert center[0]["id"] == "detector"
    assert len(bytes.fromhex(center[0]["sha256"])) == 32
    assert center[0]["bytes"] > 0
    assert center[1:] == default[1:]
    assert center[0]["path"] not in {item["path"] for item in load_remote_manifest()["artifacts"]}


@pytest.mark.integration
def test_local_center_checkpoint_on_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    config = PipelineConfig.preset("portable-torch").with_detector("center").with_models(yolo=None, rfdetr=None)
    detector = ParticleDetector(config=config, device="cpu")
    if not detector.weights.is_file():
        pytest.skip("Optional Center checkpoint is unavailable")
    (status,) = verify_production_artifacts(detector="center", artifact_ids=["detector"])
    assert status.ok and status.path == detector.weights
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setitem(sys.modules, "rfdetr", None)
    boxes = detector.predict(repository_root() / "data/demo/experimental/minip/005302.png")
    assert 0 < len(boxes) <= config.detection.max_detections
    assert all(
        box.class_id == 0
        and config.detection.confidence <= box.confidence <= 1
        and 0 <= box.x1 < box.x2 <= box.image_width
        and 0 <= box.y1 < box.y2 <= box.image_height
        for box in boxes
    )
