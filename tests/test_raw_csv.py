"""Detector CSV compatibility, including frame publication boundaries and UTF-8 filenames."""

import csv
import io

import numpy as np
import pytest


def test_detection_batches_match_csv_writer():
    pytest.importorskip("polars")
    from src.detection.raw_csv import write_raw_batch

    rng = np.random.default_rng(91)
    reference = io.StringIO(newline="")
    candidate = io.StringIO(newline="")
    writer = csv.writer(reference)
    row = 27
    for i, count in enumerate((0, 5, 600, 11, 0, 8, 128)):
        group = []
        initial = row
        for j, name in enumerate(("café,03.png", 'a"b.png', "c\rd.png", "e\nf.png")):
            w, h, frame = 1000 + i, 710 + j, i * 4 + j
            xyxy = rng.uniform(-1, 640, (count, 4))
            xywh = rng.uniform(0, 500, (count, 4))
            scores = rng.random(count)
            if count:
                xyxy[0] = [-0., 1e-6, 1e6, 1e-300]
                scores[0] = 1e-4
            labels = np.arange(count) % 3
            group.append((frame, name, w, h, xyxy, xywh, scores, labels))
            for idx, (a, b, score, label) in enumerate(zip(xyxy, xywh, scores, labels, strict=True)):
                coords = a.tolist() + b.tolist()
                norm = [x / size for x, size in zip(coords, [w, h] * 4, strict=True)]
                writer.writerow([frame, name, row, idx, int(label), float(score), *coords, *norm, w, h])
                row += 1
        assert write_raw_batch(candidate, group, initial) == row - initial
        assert candidate.getvalue().encode() == reference.getvalue().encode()
    assert write_raw_batch(candidate, [], row) == 0
