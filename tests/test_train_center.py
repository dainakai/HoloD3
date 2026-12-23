"""Exercise the Center training path with tiny local fixtures and no pretrained weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from holod3.center_backend import CenterBackend
from src.detection.center_data import CenterCrops, _faint_weights, _preserve_annotation_bias, collate_crops
from src.detection.train_center import CenterLoss, main


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = tmp_path / "mixed"
    (folder / "train/images").mkdir(parents=True)
    (folder / "train/labels").mkdir()
    frame = np.full((1024, 1024), 48, dtype=np.uint8)
    frame[508:516, 506:518] = 15
    assert cv2.imwrite(str(folder / "train/images/real.png"), frame)
    (folder / "train/labels/real.txt").write_text("0 0.5 0.5 0.01171875 0.0078125\n")
    return folder


def crops(folder: Path, *extra: Path) -> CenterCrops:
    return CenterCrops(folder, list(extra), count=12, crop_size=800, seed=5)


def test_training_crops_are_reproducible_and_validation_leaks_are_rejected(data: Path) -> None:
    raw = (data / "train/images/real.png").read_bytes()
    (data / "train/images/real2.png").write_bytes(raw)
    (data / "train/labels/real2.txt").write_bytes((data / "train/labels/real.txt").read_bytes())
    dataset = crops(data)
    assert [len(group) for group in dataset.sources] == [1, 0, 0]
    assert len(dataset) == 12
    image, boxes = dataset[2]
    assert boxes.shape == (1, 4)
    assert image.shape == (1, 800, 800)
    y, x = torch.where(image[0] < 30)
    torch.testing.assert_close(torch.stack([x.float().mean(), y.float().mean()]) + 0.5, boxes[0, :2], atol=0.6, rtol=0)
    dataset[0]
    torch.testing.assert_close(dataset[2], (image, boxes), atol=0, rtol=0)
    (data / "validation/images").mkdir(parents=True)
    (data / "validation/images/other.png").write_bytes(raw)
    with pytest.raises(ValueError, match="also present in validation"):
        crops(data)


def test_simulation_centers_and_empty_negatives(data: Path, tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    (sim / "minip").mkdir(parents=True)
    (sim / "labels").mkdir()
    for i in range(2):
        frame = np.full((1024, 1024), 55, dtype=np.uint8)
        frame[20, 30] = 40 + i
        assert cv2.imwrite(str(sim / f"minip/{i}.png"), frame)
    labels = sim / "labels/xy_rois.csv"
    labels.write_text("file,x_px,y_px,bbox_w,bbox_h\n0.png,30.15,20.25,4,6\n")
    frames = crops(data, sim).sources[2]
    np.testing.assert_allclose(frames[0][1], [[30.15, 20.25, 4, 6]])
    assert frames[1][1].shape == (0, 4)
    labels.write_text("file,x_px,y_px,bbox_w,bbox_h\n2.png,30.15,20.25,4,6\n")
    with pytest.raises(ValueError, match="Missing MinIP"):
        crops(data, sim)


@pytest.mark.parametrize("value", ["1 .5 .5 .1 .1", "0 .5 .5 .1", "0 nan .5 .1 .1", "0 .5 .5 .1 0", "0 .5 .5 .1 2", ""])
def test_invalid_labels_are_rejected(data: Path, value: str) -> None:
    (data / "train/labels/real.txt").write_text(value)
    with pytest.raises(ValueError):
        crops(data)


def test_missing_labels_and_incorrect_bit_depth_are_rejected(data: Path) -> None:
    source = data / "train/labels/real.txt"
    source.rename(source.with_suffix(".saved"))
    with pytest.raises(FileNotFoundError):
        crops(data)
    source.write_text("0 .5 .5 .1 .1")
    assert cv2.imwrite(str(data / "train/images/real.png"), np.ones((1024, 1024), dtype=np.uint16))
    with pytest.raises(ValueError, match="8-bit"):
        crops(data)


@pytest.mark.parametrize("empty", [True, False])
def test_peak_and_box_gradients(empty: bool) -> None:
    boxes = torch.tensor([[0.0, 0, 6, 6], [31.8, 31.8, 9, 12]])
    image = torch.zeros((1, 32, 32))
    samples = [(image, boxes[:0]), (image, boxes[:0] if empty else boxes)]
    _, labels, indices = collate_crops(samples)
    assert indices.tolist() == ([] if empty else [1, 1])
    output = torch.zeros((2, 6, 16, 16), requires_grad=True)
    loss = CenterLoss(torch.device("cpu"))(output, labels, indices)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(output.grad).all()
    assert output.grad[0, 0].min() > 0
    assert bool(output.grad[:, 1:].abs().sum() > 0) is not empty
    if not empty:
        assert output.grad[1, 0, 0, 0] < 0


def test_faint_training_uses_only_visible_small_simulations(data: Path, tmp_path: Path) -> None:
    image = np.full((1024, 1024), 75, dtype=np.uint8)
    image[512, 512] = 58
    image[32, 36] = 10
    labels = np.array([[512, 512, 5, 5], [36, 32, 4, 4], [9, 9, 6, 6], [512, 512, 12, 9]], np.float32)
    np.testing.assert_array_equal(_faint_weights(image, labels), [1, 0, 0, 0])
    sim = tmp_path / "sim"
    (sim / "minip").mkdir(parents=True)
    (sim / "labels").mkdir()
    assert cv2.imwrite(str(sim / "minip/test.png"), image)
    (sim / "labels/xy_rois.csv").write_text("file,x_px,y_px,bbox_w,bbox_h\ntest.png,512,512,5,5\n")
    samples = CenterCrops(data, [sim], count=24, crop_size=32, seed=3, faint_fraction=1, faint_gain=0.5)
    for index in range(len(samples)):
        _, boxes = samples[index]
        assert boxes.shape[1] == 5
        if np.searchsorted(samples.edges, np.random.default_rng(3_000_000 + index).random()) == 2:
            assert len(boxes) == 1 and boxes[0, 4] == 0.5
            assert (boxes[0, :2] > 10).all() and (boxes[0, :2] < 22).all()
        else:
            assert not torch.count_nonzero(boxes[:, 4])


def test_relative_faint_loss_only_changes_the_positive_cell() -> None:
    target = torch.tensor([[10.0, 14.0, 4.0, 6.0]])
    scores = torch.zeros((1, 6, 16, 16), requires_grad=True)
    indices = torch.zeros(1, dtype=torch.long)
    obj = CenterLoss(torch.device("cpu"), heat_sigma=0.045)
    a = torch.autograd.grad(obj(scores, target, indices), scores)[0]
    b = torch.autograd.grad(obj(scores, torch.cat((target, torch.ones(1, 1)), 1), indices), scores)[0]
    a[0, 0, 7, 5] *= 2
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_camera_bias_after_augmentation_preserves_sizes_and_signal() -> None:
    bias = np.array([0.25, -0.125, 0.9, 1.1])
    boxes = np.array([[32, 43, 11, 9, 0.4]], np.float32)
    result = _preserve_annotation_bias(boxes, bias, 96, 1.0, True, True, False)
    np.testing.assert_allclose(result, [[32.125, 42.625, 9, 11, 0.4]], atol=1e-6)


def test_extra_training_parameters_are_validated(data: Path) -> None:
    for extra in (
        dict(faint_gain=-1),
        dict(faint_fraction=1.2),
        dict(annotation_bias=[0, 0, 0, 1]),
        dict(faint_gain=1),
        dict(veil_probability=0.7, level_probability=0.4),
        dict(veil_probability=-0.1),
        dict(level_probability=float("nan")),
    ):
        with pytest.raises(ValueError):
            CenterCrops(data, [], count=2, crop_size=32, seed=3, **extra)
    with pytest.raises(ValueError):
        CenterLoss(torch.device("cpu"), heat_sigma=0)
    with pytest.raises(ValueError):
        CenterLoss(torch.device("cpu"), negative_quality=-0.1)


@pytest.mark.parametrize("empty", [True, False])
def test_unlabeled_peaks_affect_only_distant_background_quality(empty: bool) -> None:
    device = torch.device("cpu")
    logits = torch.zeros(2, 6, 32, 32)
    logits[:, 0].fill_(-8)
    logits[:, 0, 12, [0, 12, 14, 17, 23]] = 3
    logits[:, 0, 21, 18] = -3
    logits.requires_grad_()
    annotations = torch.tensor([[25.0, 25.0, 5.0, 5.0]])[: int(not empty)]
    indices = torch.zeros(len(annotations), dtype=torch.long)
    base = CenterLoss(device)(logits, annotations, indices)
    trial = CenterLoss(device, negative_quality=0.4)(logits, annotations, indices)
    diff = torch.autograd.grad(trial, logits)[0] - torch.autograd.grad(base, logits)[0]
    expected = torch.zeros_like(diff)
    expected[1, 5, 12, [12, 14, 17, 23]] = 0.2
    expected[0, 5, 12, [12, 14, 17, 23] if empty else [17, 23]] = 0.2
    torch.testing.assert_close(diff, expected)


def test_intensity_augmentation_preserves_labels_and_scales_contrast(data: Path) -> None:
    common = dict(count=3, crop_size=800, seed=5)
    original = CenterCrops(data, [], **common)[2]
    level = CenterCrops(data, [], **common, level_probability=1)[2]
    veil = CenterCrops(data, [], **common, veil_probability=1)[2]
    assert torch.equal(level[1], original[1]) and torch.equal(veil[1], original[1])
    shift = level[0] - original[0]
    assert 0 < abs(shift.mean().item()) <= 5 and shift.std() < 1e-5
    assert 0.80 <= (veil[0].std() / original[0].std()).item() <= 0.95


def test_train_from_scratch_then_load_inference_checkpoint(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "new"
    args = [
        "--data",
        str(data),
        "--run-dir",
        str(dest),
        "--steps",
        "2",
        "--device",
        "cpu",
        "--batch-size",
        "2",
        "--crop-size",
        "32",
        "--save-every",
        "1",
    ]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        main(args)
        report = json.loads((dest / "training.json").read_text())
        assert report["frames"] == [1, 0, 0] and len(report["data_sha256"]) == 64
        first = torch.load(dest / "step-000001.pt", map_location="cpu", weights_only=True)
        assert first["step"] == 1
        backend = CenterBackend(dest / "center.pt", "cpu")
        assert not torch.equal(backend.model.center[-1].bias, first["state"]["center.1.bias"])
        (rows,) = backend.predict([np.zeros((32, 32), np.uint8)], image_size=32, confidence=0, max_detections=6)
        assert 0 < len(rows) <= 6 and np.isfinite(rows).all()
        with pytest.raises(FileExistsError):
            main(args)
        initial = dest / "center.pt"
        fine = tmp_path / "fine"
        args[args.index(str(dest))] = str(fine)
        main(
            args
            + [
                "--initial-weights",
                str(initial),
                "--lr",
                "0.00035",
                "--negative-quality",
                "0.4",
                "--large-size-power",
                "0",
            ]
        )
        trained = json.loads((fine / "training.json").read_text())
        assert trained["initial_sha256"] == hashlib.sha256(initial.read_bytes()).hexdigest()
        updated = CenterBackend(fine / "center.pt", "cpu")
        assert updated.large_size_power == 0
        assert not torch.equal(backend.model.center[-1].bias, updated.model.center[-1].bias)
        args[args.index(str(fine))] = str(tmp_path / "invalid")
        invalid = tmp_path / "unrelated.pt"
        torch.save({"state": {}}, invalid)
        with pytest.raises(ValueError, match="architecture"):
            main(args + ["--initial-weights", str(invalid)])
        with pytest.raises(ValueError, match="learning rate"):
            main(args + ["--lr", "0"])
    finally:
        torch.set_num_threads(previous)
