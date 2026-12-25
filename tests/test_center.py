"""Contracts for single-channel particle detection without optional detector libraries."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from holod3.center_backend import (
    CenterBackend,
    CenterDetector,
    _align_small_boxes,
    _BoxRefinement,
    _discount_neighbors,
    _peaks,
)
from holod3.center_shift import _shared, merge_shifted
from holod3.config import PipelineConfig
from holod3.detector import ParticleDetector, contrast_stretch_0_75_to_255, prepare_minip
from holod3.web import create_app
from src.detection import raw_detect_best, raw_detections_depth_input


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.pt"
    arch = {"widths": [4, 4, 4, 4], "blocks": [1, 1, 1, 1]}
    model = CenterDetector(**arch)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.center[-1].bias.fill_(-12)
    torch.save(
        {
            "schema": "holod3_center_v1",
            "arch": arch,
            "state": model.state_dict(),
            "inference": {"correction": [0.25, -0.5, 1, 1], "size_power": 0.5, "bf16": True},
        },
        path,
    )
    return path


def test_switch_backends_and_restore_defaults(checkpoint: Path) -> None:
    config = PipelineConfig.preset("portable-torch")
    center = config.with_detector("center", weights=checkpoint).with_models(yolo=None)
    assert center.detection.contrast_input_max == 255
    assert center.detection.nms_iou == 1.0
    assert center.required_model_fields() == {"center", "depth_primary", "depth_fallback", "diameter"}
    assert PipelineConfig.from_mapping(center.to_dict()) == center
    assert center.with_detector("yolo").detection == config.detection
    assert center.with_detector("rfdetr").detection == config.with_detector("rfdetr").detection
    data = center.to_dict()
    data["detection"]["image_size"] = 31
    with pytest.raises(ValueError, match="even"):
        PipelineConfig.from_mapping(data)
    with pytest.raises(ValueError, match="models.center"):
        center.with_models(center=None)


@pytest.mark.parametrize("input_max", [75, 255])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_single_channel_contrast_matches_triplets(input_max: int, dtype: type) -> None:
    values = np.arange(512).reshape(16, 32).astype(dtype)[:, ::-1]
    bgr = np.stack([values, values // 2, values // 3], axis=2)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    for raw in (values, bgr, bgra):
        gray = values if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        expected = contrast_stretch_0_75_to_255(gray, input_max)
        single = prepare_minip(raw, input_max, single_channel=True)
        triplets = prepare_minip(raw, input_max)
        np.testing.assert_array_equal(single, expected)
        np.testing.assert_array_equal(triplets, cv2.cvtColor(expected, cv2.COLOR_GRAY2BGR))
        assert not np.shares_memory(triplets, raw)
    if input_max == 255 and dtype == np.uint8:
        assert prepare_minip(values, input_max, single_channel=True) is values


def test_quantized_plateau_has_one_peak_and_close_neighbors_survive() -> None:
    values = torch.zeros((2, 6, 16, 20), dtype=torch.bfloat16)
    values[:, 0] = -12
    values[0, 0, 7, 8:10] = 3.0
    values[0, 0, 7, 11] = 2.5
    first, empty = _peaks(values, 10)
    found = first[first[:, 4] > 0.5]
    np.testing.assert_allclose(found[:, :4], [[17, 15, 12, 12], [23, 15, 12, 12]])
    np.testing.assert_allclose(found[:, 4], [0.7 / (1 + math.exp(-x)) for x in (3, 2.5)], rtol=1e-6)
    assert not (empty[:, 4] > 0.5).any()


def test_calibration_then_sort_and_map_to_original_pixels(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    detector = ParticleDetector(
        config=PipelineConfig.preset().with_detector("center", weights=checkpoint), device="cpu"
    )
    assert not detector.model.bf16

    def predict_fields(images: torch.Tensor) -> torch.Tensor:
        assert images.shape == (2, 1, 32, 32)
        assert images[0].max() == 81
        output = torch.zeros((2, 5, 16, 16))
        output[:, 0] = -12
        output[0, 0, 3, 4] = 7
        output[0, 3:5, 3, 4] = math.log(2 / 12)
        output[0, 0, 8, 9] = 4
        return output

    monkeypatch.setattr(detector.model, "model", predict_fields)
    first, empty = detector.predict_prepared_batch(
        [np.full((16, 64, 3), 81, np.uint8), np.zeros((32, 32, 3), np.uint8)],
        image_size=32,
        confidence=0.25,
        nms_iou=1.0,
        max_detections=1,
    )
    np.testing.assert_allclose(first.xywh, [[38.5, 8.25, 24, 6]])
    np.testing.assert_allclose(first.xyxy, [[26.5, 5.25, 50.5, 11.25]])
    assert first.classes.tolist() == [0] and first.scores[0] > 0.98
    assert empty.xywh.shape == empty.xyxy.shape == (0, 4)
    assert empty.scores.shape == empty.classes.shape == (0,)
    (gray_first, _) = detector.predict_prepared_batch(
        [np.full((16, 64), 81, np.uint8), np.zeros((32, 32), np.uint8)],
        image_size=32,
        confidence=0.25,
        nms_iou=1.0,
        max_detections=1,
    )
    np.testing.assert_array_equal(gray_first.xywh, first.xywh)
    np.testing.assert_array_equal(gray_first.scores, first.scores)


def test_cpu_without_other_detectors(checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setitem(sys.modules, "rfdetr", None)
    settings = PipelineConfig.preset("portable-torch").with_detector("center", weights=checkpoint).to_dict()
    settings["detection"]["image_size"] = 32
    config = PipelineConfig.from_mapping(settings).with_runtime(yolo_device="cpu")
    detector = ParticleDetector(config=config)
    image = np.ones((18, 32), np.uint8)
    assert detector.predict(image) == []
    with pytest.raises(ValueError, match="IoU"):
        detector.predict(image, nms_iou=0.2)
    path = tmp_path / "input.png"
    assert cv2.imwrite(str(path), image)
    app = create_app(config=config)
    client = app.test_client()
    assert "HoloD3 Center" in client.get("/").get_data(as_text=True)
    response = client.post("/api/detect", json={"detector": "center", "image_path": str(path)})
    assert response.status_code == 200
    assert response.json["detector"] == "center" and response.json["count"] == 0


@pytest.mark.parametrize("workers", [0, 2])
def test_raw_pipeline_preserves_center_kernel_policy(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    # Exercise the CUDA-host policy without requiring a GPU on the test machine.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    assert cv2.imwrite(str(tmp_path / "frame.png"), np.zeros((32, 32), np.uint8))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "raw_detect_best.py",
            "--detector",
            "center",
            "--weights",
            str(checkpoint),
            "--image-dir",
            str(tmp_path),
            "--out-csv",
            str(tmp_path / "raw.csv"),
            "--imgsz",
            "32",
            "--device",
            "cpu",
            "--image-load-workers",
            str(workers),
        ],
    )
    raw_detect_best.main()
    assert not torch.backends.cudnn.benchmark
    summary = json.loads((tmp_path / "raw_detection_summary.json").read_text())
    assert summary["detector"] == "center" and summary["n_frames"] == 1
    assert summary["total_detections"] == 0 and summary["contrast_in_max"] == 255


def test_depth_crop_can_keep_detector_center_and_contrast_diameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    disk = np.full((96, 96), 80, dtype=np.uint8)
    cv2.circle(disk, (49, 51), 8, 10, -1)
    assert cv2.imwrite(str(images / "disk.png"), disk)
    assert cv2.imwrite(str(images / "blank.png"), np.zeros_like(disk))
    raw = tmp_path / "detections.csv"
    pd.DataFrame(
        {
            "frame": [0, 1],
            "file": ["disk.png", "blank.png"],
            "conf": 0.9,
            "x1": 40.25,
            "y1": 41.125,
            "x2": 58.25,
            "y2": 59.125,
            "xc": 49.25,
            "yc": 50.125,
            "w": 18,
            "h": 18,
            "img_w": 96,
            "img_h": 96,
        }
    ).to_csv(raw, index=False)

    def measure(name: str, *flags: str) -> pd.DataFrame:
        output = tmp_path / f"{name}.csv"
        command = [
            "raw_detections_depth_input.py",
            "--raw-csv",
            str(raw),
            "--image-dir",
            str(images),
            "--out-csv",
            str(output),
            "--device",
            "cpu",
            *flags,
        ]
        monkeypatch.setattr(sys, "argv", command)
        raw_detections_depth_input.main()
        summary = json.loads(output.with_suffix(".summary.json").read_text())
        assert summary["roi_center"] == ("detector" if flags else "contrast")
        assert summary["bbox_fallback_rows"] == 1
        return pd.read_csv(output)

    original = measure("original")
    anchored = measure("anchored", "--roi-center", "detector")
    positions = ["seg_xc", "seg_yc"]
    pd.testing.assert_frame_equal(original.drop(columns=positions), anchored.drop(columns=positions))
    np.testing.assert_allclose(original[positions].iloc[0], [49, 51])
    np.testing.assert_allclose(anchored[positions], anchored[["xc", "yc"]])
    assert "component" in anchored.diameter_method.iloc[0] and anchored.diameter_px.iloc[0] != 18
    assert "bbox_fallback" in anchored.diameter_method.iloc[1] and anchored.diameter_px.iloc[1] == 18
    filtered = measure("filtered", "--roi-center", "detector", "--no-bbox-fallback")
    pd.testing.assert_frame_equal(filtered, anchored.iloc[:1])


def test_wrong_checkpoint_schema(tmp_path: Path) -> None:
    path = tmp_path / "other.pt"
    torch.save({"schema": "some_other_model"}, path)
    with pytest.raises(ValueError, match="center detector checkpoint"):
        CenterBackend(path, "cpu")


@pytest.mark.parametrize("framewise", [True, False])
def test_framewise_convolutions_keep_image_order_and_decode_as_one_batch(
    checkpoint: Path, monkeypatch: pytest.MonkeyPatch, framewise: bool
) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = {"framewise": framewise}
    torch.save(state, checkpoint)
    backend = CenterBackend(checkpoint, "cpu")
    calls = []
    decoded = []

    def forward(x: torch.Tensor) -> torch.Tensor:
        calls.append(len(x))
        result = torch.zeros((len(x), 5, 16, 16))
        result[:, 0] = -12
        result[torch.arange(len(x)), 0, 8, x[:, 0, 0, 0].long()] = 10
        return result

    def decode(output: torch.Tensor, limit: int) -> np.ndarray:
        decoded.append(len(output))
        return _peaks(output, limit)

    monkeypatch.setattr(backend, "model", forward)
    monkeypatch.setattr("holod3.center_backend._peaks", decode)
    images = [np.full((32, 32), i, np.uint8) for i in [9, 4, 8]]
    results = backend.predict(images, image_size=32, confidence=0.25, max_detections=600)
    assert calls == ([1, 1, 1] if framewise else [3])
    assert decoded == [3]
    assert [p[0, 0] for p in results] == [19, 9, 17]
    single = backend.predict(images[2:], image_size=32, confidence=0.25, max_detections=600)
    np.testing.assert_array_equal(single[0], results[2])


def test_reject_non_boolean_framewise_flag(checkpoint: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"]["framewise"] = "false"
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="framewise"):
        CenterBackend(checkpoint, "cpu")


@pytest.mark.parametrize(
    "settings",
    [
        {"framewise": True, "refine_after_shift": "false"},
        {"refine_after_shift": True},
        {"framewise": True, "refine_after_shift": True, "pixel_alignment": 0.5},
    ],
)
def test_reject_incompatible_shift_options(checkpoint: Path, settings: dict) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = settings
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="refine_after_shift|Shifted"):
        CenterBackend(checkpoint, "cpu")


def test_shift_matching_agrees_with_all_pairs_and_breaks_ties_by_rank() -> None:
    rng = np.random.default_rng(18)
    for n, m in [(0, 10), (8, 0), (30, 50), (600, 600)]:
        a = rng.uniform(1, 128, (n, 5)).astype(np.float32)
        b = rng.uniform(1, 128, (m, 5)).astype(np.float32)
        if n and m:
            a[1, :2] = b[:2, :2] = a[0, :2]
            dist = np.linalg.norm(a[:, None, :2].astype(float) - b[None, :, :2], axis=2)
            nearest = dist.argmin(axis=1)
            small = np.minimum(a[:, 2:4].mean(1), b[nearest, 2:4].mean(1))
            ii = np.arange(n)
            valid = (dist.argmin(axis=0)[nearest] == ii) & (dist[ii, nearest] <= np.clip(0.33 * small, 2.5, 7.0))
            i, j = _shared(a, b)
            assert i[0] == j[0] == 0
            np.testing.assert_array_equal(i, ii[valid])
            np.testing.assert_array_equal(j, nearest[valid])
        else:
            i, j = _shared(a, b)
            assert len(i) == len(j) == 0


def test_shift_merge_preserves_border_and_keeps_unpaired_detections_at_half_score() -> None:
    a = np.array([[10, 40, 8, 8, 0.8], [50, 50, 10, 6, 0.6], [80, 70, 8, 8, 0.5]], np.float32)
    b = np.array([[10, 40, 8, 8, 1.0], [80, 80, 4, 4, 0.7], [52, 50, 6, 8, 0.2]], np.float32)
    original = a.copy(), b.copy()
    rows = merge_shifted(a, b, 128)
    np.testing.assert_allclose(
        rows,
        [
            [10, 40, 8, 8, 0.8],
            [50.5, 50, 9, 6.5, 0.4],
            [80, 80, 4, 4, 0.35],
            [80, 70, 8, 8, 0.25],
        ],
        atol=1.0e-6,
    )
    np.testing.assert_array_equal(merge_shifted(a, b, 48), a)
    assert merge_shifted(a[:0], b[:0], 128).shape == (0, 5)
    for x, y in zip((a, b), original, strict=True):
        np.testing.assert_array_equal(x, y)


def test_shifted_checkpoint_fuses_before_refining_thresholding_and_resizing(
    checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = {"framewise": True, "refine_after_shift": True}
    state["box_refinement"] = refinement_state()
    torch.save(state, checkpoint)
    backend = CenterBackend(checkpoint, "cpu")
    image = np.zeros((64, 256), np.uint8)
    image[16:24, 76:84] = 5
    other = np.zeros((128, 128, 3), np.uint8)
    seen = []

    def fake_proposals(views, floor, limit):
        assert floor == 0.02 and limit == 600 and len(views) == 2
        np.testing.assert_array_equal(views[1, 1:, 1:], views[0, :-1, :-1])
        seen.append(views[0].any())
        if not seen[-1]:
            return [np.empty((0, 5), np.float32) for _ in views]
        np.testing.assert_array_equal(views[0], cv2.resize(image, (128, 128)))
        first = np.array([[85, 80, 6, 6, 0.7], [40, 40, 8, 6, 0.6]], np.float32)
        second = np.array([[41, 41, 8, 6, 0.2]], np.float32)
        return [first, second]

    monkeypatch.setattr(backend, "_proposals", fake_proposals)
    first, empty = backend.predict([image, other], image_size=128, confidence=0.36, max_detections=1)
    assert seen == [True, False]
    np.testing.assert_allclose(first, [[80.25, 20, 16, 3, 0.40]], atol=1.0e-5)
    assert empty.shape == (0, 5)


@pytest.mark.parametrize("count", [0, 1, 10, 600])
def test_neighbor_discount_matches_all_pairs(count: int) -> None:
    rng = np.random.default_rng(42)
    rows = rng.uniform(0.0, 128.0, (count, 5)).astype(np.float32)
    rows[:, 2:4] = rng.uniform(1.0, 50.0, (count, 2))
    rows[:, 4] = np.linspace(1.0, 0.1, count)
    if count >= 3:
        rows[:3, :2] = [50, 50]  # several stronger neighbors must not compound the penalty
    expected = rows.copy()
    width = np.sqrt(rows[:, 2] * rows[:, 3])
    for i in range(1, count):
        dx, dy = (rows[:i, :2] - rows[i, :2]).T
        ratio = np.hypot(dx, dy) / ((width[:i] + width[i]) / 2)
        expected[i, 4] *= 1 - 0.4 * np.clip(1 - ratio.min() / 0.7, 0, 1) ** 1.5
    _discount_neighbors(rows, 0.4)
    np.testing.assert_allclose(rows, expected, atol=1e-7)


def test_rescoring_precedes_threshold_and_detection_limit(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = {"overlap_decay": 0.4, "large_size_power": 0.5}
    torch.save(state, checkpoint)
    backend = CenterBackend(checkpoint, "cpu")
    candidates = np.array([[[20, 20, 20, 20, 0.95], [22, 20, 20, 20, 0.90], [52, 52, 10, 10, 0.82]]], dtype=np.float32)
    monkeypatch.setattr("holod3.center_backend._peaks", lambda *_: candidates)
    images = [np.zeros((64, 64, 3), np.uint8)]
    (result,) = backend.predict(images, image_size=64, confidence=0.5, max_detections=3)
    np.testing.assert_array_equal(result[:, 0], [52, 20])
    (top,) = backend.predict(images, image_size=64, confidence=0.5, max_detections=1)
    np.testing.assert_array_equal(top, result[:1])


def test_pixel_alignment_preserves_scores_and_clipped_slivers() -> None:
    rows = np.array(
        [[4.25, 3.75, 4, 4, 0.94], [10.25, 10.25, 10, 10, 0.83], [25.2, 31, 12, 14, 0.5], [0.3, 3, 0.6, 4, 0.3]],
        dtype=np.float32,
    )
    original = rows.copy()
    _align_small_boxes(rows[:0], 0.5)
    _align_small_boxes(rows, 0.5)
    np.testing.assert_allclose(rows[0, :4], [4.125, 3.875, 4, 4])
    np.testing.assert_allclose(rows[1, :4], [10.20, 10.20, 10, 10])
    np.testing.assert_array_equal(rows[2:], original[2:])
    np.testing.assert_array_equal(rows[:, 4], original[:, 4])


def test_pixel_alignment_uses_original_image_grid(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = {"pixel_alignment": 0.5}
    torch.save(state, checkpoint)
    backend = CenterBackend(checkpoint, "cpu")
    raw = np.array([[[20.5, 20.5, 12, 14, 0.91]]], dtype=np.float32)
    monkeypatch.setattr("holod3.center_backend._peaks", lambda *_: raw)
    (rows,) = backend.predict([np.zeros((32, 32), np.uint8)], image_size=64, confidence=0.25, max_detections=1)
    np.testing.assert_allclose(rows[0], [10.125, 10.375, 6, 7, 0.91])


@pytest.mark.parametrize("key", ["size_power", "large_size_power", "overlap_decay", "pixel_alignment"])
def test_invalid_calibration(checkpoint: Path, key: str) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"][key] = float("nan")
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="calibration"):
        CenterBackend(checkpoint, "cpu")


def refinement_state() -> dict:
    # Route the intensity at the center of the patch to the horizontal offset.
    layers = [(torch.zeros(n_out, n_in), torch.zeros(n_out)) for n_in, n_out in ((52, 48), (48, 24), (24, 4))]
    layers[0][0][0, 3 + 24] = 0.1
    layers[1][0][0, 0] = 1.0
    layers[2][0][0, 0] = 1.0
    return {"mean": torch.zeros(52), "std": torch.ones(52), "layers": layers}


def test_box_refinement_preserves_clipped_boxes_scores_and_order() -> None:
    state = refinement_state()
    state["layers"][2][1][:] = torch.tensor([100.0, -100.0, 100.0, -100.0])
    refiner = _BoxRefinement(state)
    image = np.zeros((32, 32), np.uint8)
    rows = np.array(
        [[16, 16, 10, 10, 0.9], [1, 5, 2, 4, 0.7], [10, 10, 1, 1, 0.4], [16, 16, 10, 10, 0.165], [9, 9, 3, 3, 0.04]],
        dtype=np.float32,
    )
    before = rows.copy()
    refiner.apply(image, rows[:0])
    refiner.apply(image, rows)
    np.testing.assert_array_equal(rows[:, 4], before[:, 4])
    np.testing.assert_array_equal(rows[[1, 2, 4]], before[[1, 2, 4]])
    np.testing.assert_allclose(rows[0, :4], [16.45, 15.55, 10 * math.exp(0.1), 10 * math.exp(-0.1)], atol=2e-6)
    np.testing.assert_allclose(rows[3, :4], [16.225, 15.775, 10 * math.exp(0.05), 10 * math.exp(-0.05)], atol=2e-6)


def test_edge_quality_precedes_custom_threshold_and_limit(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = {}
    layers = [(torch.zeros(n_out, n_in), torch.zeros(n_out)) for n_in, n_out in ((60, 48), (48, 24), (24, 5))]
    # The sine of the left-edge phase is 1 at a quarter pixel and 0 at an integer.
    layers[0][0][0, 52] = 1
    layers[1][0][0, 0] = 1
    layers[2][0][4, 0] = 20
    layers[2][1][4] = -10
    state["box_refinement"] = {"edge_quality": True, "mean": torch.zeros(60), "std": torch.ones(60), "layers": layers}
    torch.save(state, checkpoint)
    backend = CenterBackend(checkpoint, "cpu")
    raw = np.array(
        [[[12, 8, 6, 6, 0.9], [38.25, 8, 6, 6, 0.5], [12, 48, 6, 6, 0.25], [38.25, 48, 6, 6, 0.24]]],
        dtype=np.float32,
    )
    monkeypatch.setattr("holod3.center_backend._peaks", lambda *_: raw)
    images = [np.zeros((64, 64), np.uint8)]
    (all_rows,) = backend.predict(images, image_size=64, confidence=0.1, max_detections=10)
    np.testing.assert_array_equal(all_rows[:, :4], raw[0, [1, 0, 2, 3], :4])
    np.testing.assert_allclose(all_rows[:, 4], [0.775, 0.5425, 0.25, 0.24], atol=0.0001)
    for conf, limit, count in [(0.25, 10, 3), (0.25, 1, 1), (0.70, 10, 1), (0.90, 10, 0)]:
        (out,) = backend.predict(images, image_size=64, confidence=conf, max_detections=limit)
        np.testing.assert_array_equal(out, all_rows[:count])
    state["box_refinement"]["quality_blend"] = 0.75
    torch.save(state, checkpoint)
    ranked = CenterBackend(checkpoint, "cpu")
    (updated,) = ranked.predict(images, image_size=64, confidence=0.1, max_detections=10)
    np.testing.assert_array_equal(updated[:, :4], all_rows[:, :4])
    np.testing.assert_allclose(updated[:, 4], [0.875, 0.4125, 0.25, 0.24], atol=0.0001)
    (only,) = ranked.predict(images, image_size=64, confidence=0.80, max_detections=1)
    np.testing.assert_array_equal(only, updated[:1])
    state["box_refinement"]["quality_blend"] = 0
    torch.save(state, checkpoint)
    (unchanged,) = CenterBackend(checkpoint, "cpu").predict(images, image_size=64, confidence=0.25, max_detections=10)
    np.testing.assert_array_equal(unchanged, raw[0, :3])


@pytest.mark.parametrize("value", [-0.1, 1.1, True, None, "0.75", float("nan"), 0.75])
def test_validate_ranking_weight(value: object) -> None:
    state = refinement_state()
    if value != 0.75:
        state["edge_quality"] = True
        state["mean"], state["std"] = torch.zeros(60), torch.ones(60)
        state["layers"] = [(torch.zeros(j, i), torch.zeros(j)) for i, j in ((60, 48), (48, 24), (24, 5))]
    state["quality_blend"] = value
    with pytest.raises(ValueError, match="box refinement"):
        _BoxRefinement(state)


@pytest.mark.parametrize("value", [True, "false"])
def test_reject_mismatched_edge_quality_state(value: bool | str) -> None:
    state = refinement_state()
    state["edge_quality"] = value
    with pytest.raises(ValueError, match="box refinement"):
        _BoxRefinement(state)


def test_refine_in_network_coordinates_before_rescaling(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["inference"] = {}
    state["box_refinement"] = refinement_state()
    torch.save(state, checkpoint)
    backend = CenterBackend(checkpoint, "cpu")
    candidates = np.array([[[16, 16, 10, 10, 0.95]]] * 2, dtype=np.float32)
    monkeypatch.setattr("holod3.center_backend._peaks", lambda *_: candidates)
    images = [np.zeros((16, 64), np.uint8), np.zeros((32, 32), np.uint8)]
    images[0][7:10, 30:35] = 5
    first, second = backend.predict(images, image_size=32, confidence=0.25, max_detections=1)
    np.testing.assert_allclose(first, [[32.25, 8, 20, 5, 0.95]])
    np.testing.assert_allclose(second, [[16, 16, 10, 10, 0.95]])


def paired_refiner_state() -> dict:
    state = {"edge_quality": True, "mean": torch.zeros(60), "std": torch.ones(60), "quality_blend": 0.75}
    for key in ["layers", "second_layers"]:
        state[key] = [(torch.zeros(j, i), torch.zeros(j)) for i, j in ((60, 96), (96, 48), (48, 5))]
    return state


def test_paired_corrections_average_logits_and_unclipped_offsets() -> None:
    state = paired_refiner_state()
    state["layers"][-1][1][:] = torch.tensor([5, -1, 4, 1, 4])
    state["second_layers"][-1][1][:] = torch.tensor([-3, -1, -3, 2, -2])
    boxes = np.array([[25, 25, 6, 4, 0.75], [15, 15, 6, 4, 0.1]], np.float32)
    _BoxRefinement(state).apply(np.zeros((64, 64), np.uint8), boxes)
    score = 0.25 * 0.75 + 0.75 * (0.25 + 0.75 / (1 + np.exp(-1.0)))
    np.testing.assert_allclose(boxes[0], [25.25, 24.75, 6 * np.exp(0.02), 4 * np.exp(0.06), score], atol=4e-6)
    assert boxes[1, 4] == np.float32(0.1)


@pytest.mark.parametrize("bad", ["missing", "wrong_shape", "invalid", "incomplete"])
def test_bad_paired_regressor_is_rejected(bad: str) -> None:
    state = paired_refiner_state()
    if bad == "missing":
        del state["second_layers"]
    elif bad == "wrong_shape":
        state["second_layers"][1] = (torch.zeros(24, 48), torch.zeros(24))
    elif bad == "invalid":
        state["second_layers"][-1][1][1] = float("nan")
    else:
        state["second_layers"].pop()
    with pytest.raises(ValueError, match="box refinement"):
        _BoxRefinement(state)


@pytest.mark.parametrize("paired", [False, True])
def test_box_refinement_is_independent_of_output_limit(paired: bool) -> None:
    rng = np.random.default_rng(1234)
    state = paired_refiner_state() if paired else refinement_state()
    for weight, bias in state["layers"] + state.get("second_layers", []):
        weight.copy_(torch.from_numpy(rng.normal(0, 0.08, weight.shape)))
        bias.copy_(torch.from_numpy(rng.normal(0, 0.08, bias.shape)))
    refiner = _BoxRefinement(state)
    image = rng.integers(0, 75, (128, 128), np.uint8)
    boxes = rng.uniform([16, 16, 2, 2, 0.25], [112, 112, 24, 24, 0.95], (1100, 5)).astype(np.float32)
    expected = boxes.copy()
    refiner.apply(image, expected)
    for n in [1, 37, 63, 64, 65, 127, 128, 257, 1025]:
        subset = boxes[:n].copy()
        refiner.apply(image, subset)
        np.testing.assert_array_equal(subset, expected[:n])


@pytest.mark.parametrize("field", ["mean", "std", "layers"])
def test_reject_invalid_box_refinement(field: str) -> None:
    state = refinement_state()
    state[field] = {"mean": torch.full((52,), float("nan")), "std": torch.zeros(52), "layers": []}[field]
    with pytest.raises(ValueError, match="box refinement"):
        _BoxRefinement(state)
