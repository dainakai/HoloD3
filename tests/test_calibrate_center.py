"""Checks for fitting Center's optional patch regressor on training images only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from holod3.center_backend import CenterBackend, CenterDetector, _refinement_features
from src.detection.calibrate_center import _estimate_correction, _examples, _overlaps, _pairs, calibrate, main
from src.detection.center_data import _normalized_labels


def test_estimated_correction_uses_only_reciprocal_confident_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = SimpleNamespace(model=lambda x: x, bf16=False, device=torch.device("cpu"))
    image = np.zeros((128, 128), np.uint8)
    labels = np.array(
        [
            [8.125, 8.5, 8, 9],
            [9, 8, 7, 9],
            [16.375, 16, 12, 8],
            [32, 32, 1, 5],
            [48, 48, 6, 6],
            [64, 64, 6, 6],
            [84, 84, 6, 6],
            [100, 100, 6, 6],
        ],
        np.float64,
    )
    rows = np.array(
        [
            [8, 8, 8, 6, 0.30],
            [16, 16, 8, 8, 0.95],
            [32, 32, 3, 5, 0.8],
            [53, 48, 6, 6, 0.9],
            [64, 64, 6, 6, 0.29],
            [84, 84, 0.5, 6, 0.8],
            [100, 100, np.inf, 6, 0.9],
        ],
        np.float32,
    )
    batches = []

    def peaks(x, limit):
        assert limit == 600
        batches.append(len(x))
        return np.stack([rows] * len(x))

    monkeypatch.setattr("src.detection.calibrate_center._peaks", peaks)
    correction, n = _estimate_correction(detector, [(image, labels)] * 5)
    assert n == 10 and batches == [4, 1]
    np.testing.assert_array_equal(correction, [0.25, 0.25, 1.25, 1.25])
    with pytest.raises(ValueError, match="No experimental"):
        _estimate_correction(detector, [(image, labels[3:])])


def test_estimator_preserves_text_precision_and_excludes_manual_correction(tmp_path: Path) -> None:
    path = tmp_path / "experiment.txt"
    path.write_text("0 0.501234567891 0.25 0.008 0.008\n")
    precise = _normalized_labels(path, precise=True)
    usual = _normalized_labels(path)
    assert precise.dtype == np.float64 and usual.dtype == np.float32
    assert precise[0, 0] == 0.501234567891 * 1024 and precise[0, 0] != float(usual[0, 0])
    np.testing.assert_array_equal(precise.astype(np.float32), usual)
    with pytest.raises(SystemExit) as exc:
        main(["--weights", "a.pt", "--run-dir", "b", "--estimate-correction", "--correction", "0", "0", "1", "1"])
    assert exc.value.code == 2


def test_reciprocal_matching_excludes_ambiguous_far_and_truncated_boxes() -> None:
    labels = np.array([[50, 52, 6, 7], [50, 53, 6, 7], [5, 8, 10, 3], [600, 550, 30, 30]], np.float32)
    pred = np.array([[50, 52.1, 7, 7, 0.8], [4, 8, 9, 3, 0.9], [600, 556, 30, 30, 0.9]], np.float32)
    actual, detected = _pairs(labels, pred)
    np.testing.assert_array_equal(actual, labels[:1])
    np.testing.assert_array_equal(detected, pred[:1])
    for a, b in [(labels, pred[:0]), (labels[:0], pred)]:
        assert [q.shape for q in _pairs(a, b)] == [(0, 4), (0, 5)]


def test_features_preserve_phase_and_center_samples() -> None:
    frame = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    pred = np.array([[12, 15, 8, 6, 0.8], [12.25, 16, 8, 6, 0.5]], np.float32)
    plain = _refinement_features(frame, pred, edge_quality=False)
    phase = _refinement_features(frame, pred, edge_quality=True)
    assert phase.shape == (2, 60)
    np.testing.assert_array_equal(phase[:, :52], plain)
    np.testing.assert_array_equal(plain[:, 3 + 24], [12, 12])
    np.testing.assert_allclose(phase[0, -8:], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(phase[1, -8:], [1, 0, 1, 0, 0, 1, 0, 1], atol=1.0e-6)


def test_overlap_in_native_pixels() -> None:
    boxes = torch.tensor([[8.0, 9, 12, 8, 0.8], [2.0, 2, 1, 1, 0.5]])
    offset = torch.tensor([[3.0, 0, 0, 0], [1.0, 0, 0, 0]])
    torch.testing.assert_close(_overlaps(boxes, boxes[:, :4], offset), torch.tensor([0.6, 0.0]))


def test_calibration_preserves_detector_and_refuses_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "training"
    for sub in ("images", "labels"):
        (data / "train" / sub).mkdir(parents=True)
    image = np.full((1024, 1024), 64, np.uint8)
    for prefix, value in [("experiment", 18), ("synthetic_1", 22)]:
        image[508:516, 508:516] = value
        assert cv2.imwrite(str(data / "train/images" / f"{prefix}.png"), image)
        (data / "train/labels" / f"{prefix}.txt").write_text("0 0.5 0.5 0.0078125 0.0078125\n")
    arch = {"widths": [4, 4, 4, 4], "blocks": [1, 1, 1, 1]}
    net = CenterDetector(**arch)
    weights = tmp_path / "base.pt"
    torch.save({"schema": "holod3_center_v1", "arch": arch, "state": net.state_dict()}, weights)
    raw = np.array([[512.15, 512.1, 8, 8, 0.8]], np.float32)

    def predict(self, images, **options):
        assert len(images) == 1 and options["confidence"] == 0.25
        return [raw.copy()]

    monkeypatch.setattr(CenterBackend, "predict", predict)
    destination = tmp_path / "calibrated"
    with pytest.raises(ValueError, match="matched particles"):
        _examples(CenterBackend(weights, "cpu"), [[(image, raw[:, :4])], []])
    calibrate(weights, data, [], destination, "cpu")
    report = json.loads((destination / "calibration.json").read_text())
    assert report["frames"] == [1, 1] and report["experimental_matches"] == report["synthetic_matches"] == 1
    path = destination / "center.pt"
    assert report["source_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    backend = CenterBackend(path, "cpu")
    assert backend.framewise and backend.refiner.edge_quality
    assert backend.refiner.quality_blend == report["quality_blend"] == 0.55
    with pytest.raises(ValueError, match="quality weight"):
        calibrate(weights, data, [], tmp_path / "bad-weight", "cpu", quality_blend=1.01)
    torch.testing.assert_close(net.state_dict(), backend.model.state_dict(), atol=0, rtol=0)
    refined = raw.copy()
    backend.refiner.apply(image, refined)
    assert np.isfinite(refined).all() and refined[0, 4] >= 0.25
    assert (np.abs(refined[:, :2] - raw[:, :2]) <= 0.451).all()
    with pytest.raises(FileExistsError):
        calibrate(weights, data, [], destination, "cpu")
    with pytest.raises(ValueError, match="base Center"):
        calibrate(path, data, [], tmp_path / "duplicate", "cpu")
    with pytest.raises(ValueError, match="positive"):
        calibrate(weights, data, [], tmp_path / "invalid", "cpu", [0.25, -0.125, 0, 1])
    correction = [0.25, -0.125, 0.95, 1.05]
    target = tmp_path / "with-offset"

    def corrected(self, images, **options):
        np.testing.assert_array_equal(self.correction, correction)
        return predict(self, images, **options)

    monkeypatch.setattr(CenterBackend, "predict", corrected)
    calibrate(weights, data, [], target, "cpu", correction)
    np.testing.assert_array_equal(CenterBackend(target / "center.pt", "cpu").correction, correction)
    assert json.loads((target / "calibration.json").read_text())["correction"] == correction
    shifted = tmp_path / "shifted"
    calibrate(weights, data, [], shifted, "cpu", correction, shifted=True, quality_blend=0.75)
    combined = CenterBackend(shifted / "center.pt", "cpu")
    assert combined.framewise and combined.refine_after_shift and combined.refiner.edge_quality
    assert json.loads((shifted / "calibration.json").read_text())["shifted"] is True
    assert combined.refiner.quality_blend == 0.75
    assert not combined.refiner.paired
    with pytest.raises(ValueError, match="boolean"):
        calibrate(weights, data, [], tmp_path / "invalid-bool", "cpu", paired_refinement="yes")
    target = tmp_path / "paired"
    calibrate(weights, data, [], target, "cpu", correction, shifted=True, quality_blend=0.75, paired_refinement=True)
    bundle = CenterBackend(target / "center.pt", "cpu")
    assert bundle.refiner.paired and bundle.refiner.quality_blend == 0.75
    assert json.loads((target / "calibration.json").read_text())["paired_refinement"] is True
    first, second = bundle.refiner.layers
    assert not np.array_equal(first[0][0], second[0][0])
    refined = raw.copy()
    bundle.refiner.apply(image, refined)
    assert np.isfinite(refined).all() and refined[0, 4] >= 0.25
