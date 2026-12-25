"""Check that a detector batch never splits a frame or changes measurements."""

import csv
import json
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from src.detection import raw_detections_depth_input as roi


def roi_args(root: Path, target: str) -> list[str]:
    return [
        "--raw-csv", str(root / "raw.csv"), "--image-dir", str(root),
        "--out-csv", str(root / (target + ".csv")), "--device", "cpu",
        "--min-conf", "0.15", "--assign-track-ids",
    ]


def emit_detections(root: Path, publish, *, ready: Event | None = None) -> None:
    with (root / "raw.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("frame file raw_det_id conf x1 y1 x2 y2 xc yc w h img_w img_h".split())
        f.flush()
        publish(f.buffer.tell())  # no hits in the first batch
        for frame in (1, 2, 4):
            name = f"diameter-µm,{frame}.png"
            for index in (1, 0):
                writer.writerow([frame, name, index, 0.1 if frame == 2 else 0.4, 3, 4, 10, 10,
                                 6.434359564978948, 7.0, 7, 6, 16, 16])
            f.flush()
            publish(f.buffer.tell())
            if ready is not None and frame == 1:
                assert ready.wait(5), "ROI should start before detection finishes"
            publish(f.buffer.tell())  # empty batch


@pytest.mark.parametrize("prefetch,stream", [(0, False), (2, True)])
def test_overlapped_roi_preserves_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefetch: int, stream: bool
) -> None:
    for frame in (1, 4):
        assert cv2.imwrite(str(tmp_path / f"diameter-µm,{frame}.png"), np.arange(256, dtype=np.uint8).reshape(16, 16))
    opts = ["--image-prefetch-workers", str(prefetch)]
    if stream:
        opts.extend(["--stream-csv-writes", "--stream-write-queue-size", "1"])
    ready = Event()
    measure = roi.measure_particle

    def measured(*args):
        result = measure(*args)
        ready.set()
        return result

    monkeypatch.setattr(roi, "measure_particle", measured)
    (tmp_path / "raw.csv").write_text("stale\n")
    roi.overlap_detection(lambda publish: emit_detections(tmp_path, publish, ready=ready), roi_args(tmp_path, "new") + opts)
    roi.main(roi_args(tmp_path, "old") + opts)
    assert (tmp_path / "new.csv").read_bytes() == (tmp_path / "old.csv").read_bytes()
    raw = list(csv.DictReader((tmp_path / "new.csv").read_text().splitlines()))
    assert [row["track_id"] for row in raw] == ["1", "2", "3", "4"]
    assert [row["raw_det_id"] for row in raw] == ["0", "1"] * 2

    def summary(key):
        data = json.loads((tmp_path / f"{key}.summary.json").read_text())
        assert data["frame_count"] == 2 and data["frame_min"] == 1 and data["frame_max"] == 4
        return {k: v for k, v in data.items() if k not in {"elapsed_sec", "csv_writer_close_sec", "out_csv"}}

    assert summary("new") == summary("old")


def test_overlap_propagates_detector_and_measurement_errors(tmp_path: Path) -> None:
    args = roi_args(tmp_path, "new") + ["--stream-csv-writes", "--overwrite"]

    def interrupt(publish):
        raise OSError("detector stopped")

    with pytest.raises(OSError, match="detector stopped"):
        roi.overlap_detection(interrupt, args)
    with pytest.raises(FileNotFoundError, match="Image not found"):
        roi.overlap_detection(lambda publish: emit_detections(tmp_path, publish), args)
    with pytest.raises(RuntimeError, match="No rows"):
        roi.overlap_detection(lambda publish: None, args)
    with pytest.raises(ValueError, match="ROI feature"):
        roi.overlap_detection(interrupt, args + ["--roifeat-output", str(tmp_path / "out.npy")])
    assert not (tmp_path / "new.summary.json").exists()


def test_incomplete_or_reversed_csv_boundary(tmp_path: Path) -> None:
    p = tmp_path / "raw.csv"
    p.write_bytes(b"frame,file\n")
    with pytest.raises(EOFError, match="Incomplete"):
        list(roi._read_batches(p, [p.stat().st_size + 1]))
    with pytest.raises(ValueError, match="backwards"):
        list(roi._read_batches(p, [p.stat().st_size, 1]))


def test_failed_writer_does_not_wait_for_queue_space(tmp_path: Path) -> None:
    writer = roi.AsyncCsvRowsWriter(tmp_path, ["row_id"], max_queue=1)
    writer.thread.join(timeout=5)
    assert not writer.thread.is_alive()
    with pytest.raises(RuntimeError, match="writer thread failed"):
        writer.write_rows([{"row_id": 1}])
    with pytest.raises(RuntimeError, match="writer thread failed"):
        writer.close()


@pytest.mark.parametrize("backend", ["yolo", "center", "rfdetr"])
def test_inline_overlap_dispatch_and_wall_accounting(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    from types import SimpleNamespace

    from src.pipeline import runtime

    seen = []

    def detect(argv, *, on_batch):
        seen.append(argv)
        on_batch(432)

    def measure(run, argv):
        seen.append(argv)
        run(seen.append)

    modules = {
        "src.detection.raw_detections_depth_input": SimpleNamespace(overlap_detection=measure),
        "src.detection.raw_detect_best": SimpleNamespace(main=detect),
    }
    monkeypatch.setattr(runtime, "import_module", modules.__getitem__)
    monkeypatch.setattr(runtime.gc, "collect", lambda: None)
    times = iter([10.0, 11.0, 20.0, 22.0])
    monkeypatch.setattr(runtime, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    detector = ["python", str(runtime.DETECTION_DIR / "raw_detect_best.py"), "--out-csv", "input.csv"]
    measurements = ["python", str(runtime.DETECTION_DIR / "raw_detections_depth_input.py"), "--raw-csv", "input.csv"]
    steps = []
    runtime.run_overlapped_detection(detector, measurements, steps, backend=backend)
    assert seen == [measurements[2:], detector[2:], 432]
    assert steps[1]["overlapped_with"] == steps[0]["step"] == f"{backend}_raw_minip_detection"
    assert [step["elapsed_sec"] for step in steps] == [9.0, 3.0]
    with pytest.raises(ValueError, match="Only the inline detector"):
        runtime.run_step("yolo_raw_minip_detection", detector, [], on_batch=seen.append)
    with pytest.raises(ValueError, match="Only the inline detector"):
        runtime.run_step("measure_detection_roi_for_depth_input", measurements, [], inline=True, on_batch=seen.append)
