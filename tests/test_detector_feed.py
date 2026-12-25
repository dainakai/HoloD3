"""Verify preprocessing, batch boundaries and byte-level raw detection output without a checkpoint."""
import csv
import io
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch


@pytest.fixture
def raw(monkeypatch):
    # Loading the real detector library patches PIL and OpenCV process-wide.
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=None))
    path = Path(__file__).resolve().parents[1] / "src/detection/raw_detect_best.py"
    spec = spec_from_file_location("isolated_detector", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("limit", [1, 31, 70, 75, 126, 255, 450])
def test_detector_lut_respects_original_float32_rounding(raw, limit):
    gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
    color = np.stack((gray, gray.T, 255 - gray), axis=-1)
    for image in (gray, color, gray[::-1, ::2], gray.astype(np.uint16) * 200):
        old = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        expected = raw.contrast_stretch_0_75_to_255(cv2.cvtColor(old, cv2.COLOR_BGR2GRAY), limit)
        np.testing.assert_array_equal(raw.apply_contrast(image, limit), cv2.cvtColor(expected, cv2.COLOR_GRAY2BGR))


@pytest.mark.parametrize("workers,overlap,fail", [(0, True, False), (2, False, False), (2, True, False), (2, True, True)])
def test_detector_batches_preserve_pixels_ids_and_offsets(raw, tmp_path, monkeypatch, workers, overlap, fail):
    folder = tmp_path / "images"
    folder.mkdir()
    names = ['partículé,01.png', 'partículé,02.png', 'partículé,03.png', 'partículé,04.png', 'partículé,05.png']
    for index, name in enumerate(names):
        assert cv2.imwrite(str(folder / name), np.full((32, 48), 15 * index, dtype=np.uint8))
    prepared = Event()
    started = Event()
    seen = []
    original = raw.load_and_prepare_image

    def read(item, contrast_in_max, *, broadcast_size, single_channel):
        assert not single_channel
        if item[0] == 2:
            prepared.set()
            if fail:
                raise RuntimeError("bad next batch")
        if item[0] == 4 and workers and overlap:
            assert started.is_set()
        return original(item, contrast_in_max, broadcast_size=broadcast_size)

    def predict(source, **kwargs):
        if not seen and workers and overlap:
            assert prepared.wait(timeout=5)
            started.set()
        results = []
        for image in source:
            index = len(seen)
            assert np.all(image == 51 * index)
            seen.append(index)
            if index in [1, 2]:
                results.append(SimpleNamespace(boxes=None))
                continue
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[2.25, 3., 15.75, 17.]]), xywh=torch.tensor([[9., 10., 13.5, 14.]]),
                conf=torch.tensor([.75]), cls=torch.tensor([1.]),
            )
            results.append(SimpleNamespace(boxes=type("Boxes", (), {"__len__": lambda self: 1, **vars(boxes)})()))
        return results

    monkeypatch.setattr(sys.modules["ultralytics"], "YOLO", lambda path: SimpleNamespace(predict=predict))
    monkeypatch.setattr(raw, "load_and_prepare_image", read)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "raw.csv"
    offsets = []

    def publish(offset):
        assert len(output.read_bytes()) == offset
        offsets.append(offset)

    weights = tmp_path / "detector.pt"
    weights.touch()
    args = ["--weights", str(weights), "--image-dir", str(folder), "--out-csv", str(output), "--device", "cpu",
            "--image-load-workers", str(workers), "--batch-size", "2"]
    if fail:
        with pytest.raises(RuntimeError, match="bad next batch"):
            raw.main(args, on_batch=publish)
        assert seen == [0, 1] and offsets == [output.stat().st_size]
        assert not (tmp_path / "raw_detection_summary.json").exists()
        return
    raw.main(args, on_batch=publish if overlap else None)
    assert seen == list(range(5))
    report = json.loads((tmp_path / "raw_detection_summary.json").read_text())
    assert report["image_batch_prefetch"] == bool(workers and overlap)
    assert report["total_detections"] == 3
    assert report["single_plane_frames"] == 0
    expected = io.StringIO(newline="")
    writer = csv.writer(expected)
    writer.writerow("frame file raw_row_id raw_det_id class_id conf x1 y1 x2 y2 xc yc w h "
                    "x1n y1n x2n y2n xcn ycn wn hn img_w img_h".split())
    lengths = []
    for row_id, frame in enumerate([0, 3, 4]):
        values = [2.25, 3., 15.75, 17., 9., 10., 13.5, 14.]
        writer.writerow([frame, names[frame], row_id, 0, 1, .75, *values,
                         *(v / dim for v, dim in zip(values, [48, 32] * 4, strict=True)), 48, 32])
        lengths.append(len(expected.getvalue().encode()))
    assert output.read_bytes() == expected.getvalue().encode()
    assert offsets == (lengths if overlap else [])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fp16", [False, True])
def test_detector_gray_batch_is_contiguous_and_exact(raw, tmp_path, device, fp16):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    plane = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    bgr = np.stack([plane, plane.T, 255 - plane], axis=2)
    images, expected = [], []
    for i, pixels in enumerate((plane, bgr, np.dstack([bgr, plane]), plane.astype(np.uint16) * 23)):
        path = tmp_path / f"image-{i}.png"
        assert cv2.imwrite(str(path), pixels)
        _, _, view, shape = raw.load_and_prepare_image((i, path), 255, broadcast_size=32)
        assert view.strides[-1] == 0 and shape == (32, 32)
        _, _, standard, _ = raw.load_and_prepare_image((i, path), 255, broadcast_size=64)
        assert standard.flags.c_contiguous and standard.flags.writeable
        np.testing.assert_array_equal(view, standard)
        images.append(view)
        expected.append(standard)
    got = raw._single_plane_batch(images, [32, 32], device, fp16)
    rgb = np.ascontiguousarray(np.stack(expected)[..., ::-1].transpose(0, 3, 1, 2))
    want = torch.from_numpy(rgb).to(device)
    want = want.half() if fp16 else want.float()
    want /= 255
    assert got.stride() == want.stride() and got.is_contiguous() and got.dtype == want.dtype
    assert torch.equal(got, want)
    for batch in ([], got, [bgr], [images[0], bgr], [images[0].astype(np.float32)], [images[0][:-1]]):
        assert raw._single_plane_batch(batch, [32, 32], device, fp16) is None
    assert raw._single_plane_batch(images, (32, 64), device, fp16) is None


@pytest.mark.parametrize("size", [None, 16])
def test_detector_float_grayscale_keeps_legacy_rounding(raw, monkeypatch, size):
    # Each input sits on a quantization boundary after stretching.
    image = np.arange(256, dtype=np.float32).reshape(16, 16) / np.float32(255 / 75)
    monkeypatch.setattr(cv2, "imread", lambda *_: image.copy())
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    old = raw.contrast_stretch_0_75_to_255(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 75)
    _, _, prepared, _ = raw.load_and_prepare_image((0, Path("float.tiff")), 75, broadcast_size=size)
    np.testing.assert_array_equal(prepared, cv2.cvtColor(old, cv2.COLOR_GRAY2BGR))
