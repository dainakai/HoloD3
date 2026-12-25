"""Batch serialization of detector rectangles without rounding the stored measurements."""

from __future__ import annotations

from typing import TextIO

import numpy as np
import polars as pl

DetectionFrame = tuple[int, str, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _numbers(v: np.ndarray) -> np.ndarray | list[str]:
    """Use Python float spelling near scientific notation and for non-finite inputs."""
    magnitude = np.abs(v)
    if not np.isfinite(v).all() or ((magnitude > 0) & (magnitude <= 1e-4)).any() or (magnitude >= 1e6).any():
        return [str(x) for x in v.tolist()]
    return v


def write_raw_batch(output: TextIO, frames: list[DetectionFrame], first: int) -> int:
    """Emit complete frames in detector order, with the same CRLF terminator as csv.writer."""
    if not frames:
        return 0
    frame, filename, width, height, xyxy, xywh, confidence, classes = zip(*frames, strict=True)
    lengths = [len(v) for v in confidence]
    n = sum(lengths)
    if not n:
        return 0
    w = np.repeat(width, lengths)
    h = np.repeat(height, lengths)
    data = {
        "frame": np.repeat(frame, lengths),
        "file": [name for name, count in zip(filename, lengths, strict=True) for _ in range(count)],
        "raw_row_id": np.arange(first, first + n),
        "raw_det_id": np.concatenate([np.arange(count) for count in lengths]),
        "class_id": np.concatenate(classes),
        "conf": _numbers(np.concatenate(confidence)),
    }
    # Exactly the same float64 inputs and divisions as the row-at-a-time writer.
    coords = [*np.concatenate(xyxy).T, *np.concatenate(xywh).T]
    for name, values in zip(("x1", "y1", "x2", "y2", "xc", "yc", "w", "h"), coords, strict=True):
        data[name] = _numbers(values)
    for name, values, scale in zip(("x1n", "y1n", "x2n", "y2n", "xcn", "ycn", "wn", "hn"), coords, [w, h] * 4, strict=True):
        data[name] = _numbers(values / scale)
    data.update(img_w=w, img_h=h)
    output.write(pl.DataFrame(data).write_csv(include_header=False, line_terminator="\r\n"))
    return n
