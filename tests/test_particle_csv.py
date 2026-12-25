"""Regression tests for particle serialization, including text, float32 and the async writer."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from holod3.config import PipelineConfig
from src.detection.depth_and_slice_fused import AsyncCsvWriter, parse_args


def test_particle_csv_defaults_and_invalid_backend(tmp_path, capsys):
    cfg = PipelineConfig.preset("portable-torch")
    assert cfg.runtime.particle_csv_backend == "pandas"
    assert cfg.with_runtime(particle_csv_backend="polars").runtime.particle_csv_backend == "polars"
    for bad in ("", "native", True, None, []):
        with pytest.raises(ValueError, match="particle_csv_backend"):
            cfg.with_runtime(particle_csv_backend=bad)
    with pytest.raises(SystemExit):
        parse_args([
            "--run-dir", str(tmp_path), "--acquisition-config", "unused.yaml", "--particle-csv-backend", "polars",
        ])
    assert "requires --final-output" in capsys.readouterr().err


def check_bytes(frame: pd.DataFrame, expected: int) -> None:
    pytest.importorskip("polars")
    from src.detection.particle_csv import write_particle_csv

    for header in (True, False):
        output = io.StringIO(newline="")
        assert write_particle_csv(frame, output, header=header) == expected
        assert output.getvalue() == frame.to_csv(header=header, index=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_spelling_across_buffers(dtype):
    numbers = [0.0, -0.0, 1e-4, -1e-5, 1e-40, 12345678.0, 1e19, np.nan, np.inf, -np.inf]
    rng = np.random.default_rng(128)
    x = np.asarray(numbers + rng.uniform(-5000, 5000, 8500).tolist(), dtype=dtype)
    x[4100] = np.nan
    x[8100] = -0.0
    frame = pd.DataFrame({
        "z_um": x, "fallback": x < 0, "hole": np.nan, "index": np.arange(len(x), dtype=np.uint64),
        "row": np.arange(len(x), dtype=np.int32),
    })
    check_bytes(frame, len(x))


def test_particle_strings_and_fallback():
    strings = pd.Series(["0001.png", "frame-µm,1", '"a"', "A\nB", None, ""], dtype="str")
    frame = pd.DataFrame({"column,a": strings, 'file"b': strings.astype(object), "count": [0, 1, 2, 3, 4, 5]})
    check_bytes(frame, len(frame))
    check_bytes(frame[:0], 0)
    check_bytes(frame.assign(test="embedded\rCR"), 0)
    check_bytes(frame.assign(date=pd.Timestamp("2026-06-01")), 0)
    check_bytes(frame.assign(mixed=pd.Series([1, "x", False, None, 0, 0.1], dtype=object)), 0)
    check_bytes(frame.assign(quality=pd.array([1, None, 2, 3, 4, 5], dtype="Int64")), 0)
    check_bytes(frame[["count", "count"]], 0)


def test_multiple_async_writes_include_one_header_and_keep_intermediates(tmp_path: Path):
    pytest.importorskip("polars")
    dest, other = tmp_path / "final.csv", tmp_path / "depth.csv"
    writer = AsyncCsvWriter({"final": dest, "depth": other}, max_queue=1, particle_csv_backend="polars")
    frame = pd.DataFrame({"z": np.arange(7001, dtype=np.float32), "file": "depth-µm,01", "used": True})
    for part in (frame[:0], frame[:5], frame[5:6500], frame[6500:]):
        writer.write({"final": part, "depth": part})
    writer.close()
    expected = frame.to_csv(index=False).encode()
    assert writer.polars_rows == len(frame)
    assert dest.read_bytes() == other.read_bytes() == expected


def test_csv_serialization_failure_reaches_caller(tmp_path: Path, monkeypatch):
    pytest.importorskip("polars")
    from src.detection import particle_csv

    def fail(*args, **kwargs):
        raise OSError("write interrupted")

    monkeypatch.setattr(particle_csv, "write_particle_csv", fail)
    writer = AsyncCsvWriter({"final": tmp_path / "out.csv"}, max_queue=1, particle_csv_backend="polars")
    writer.write({"final": pd.DataFrame({"frame": [0], "row": [1]})})
    with pytest.raises(RuntimeError, match="CSV writer") as err:
        writer.close()
    assert isinstance(err.value.__cause__, OSError)
