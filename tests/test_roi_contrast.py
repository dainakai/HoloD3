"""Check the optimized MinIP measurements against the original NumPy operations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.detection.raw_detections_depth_input import _core_pixels, _roi_percentile, measure_particle


def test_roi_percentiles_preserve_uint8_background_and_float32_peak() -> None:
    rng = np.random.default_rng(127)
    for n in [1, 2, 3, 6, 10, 11, 13, 20, 21, 32, 95, 120, 615, 1639, 4096]:
        gray = rng.integers(0, 256, (3, n), dtype=np.uint8)[:, ::2]
        threshold = _roi_percentile(gray, 90.0)
        assert threshold == float(np.percentile(gray, 90.0))
        dark = np.clip(threshold - gray.astype(np.float32), 0.0, None)
        assert _roi_percentile(dark, 95.0) == float(np.percentile(dark, 95.0))
        np.testing.assert_array_equal(_roi_percentile(dark.ravel()[:1], 95.0), dark[0, 0])


@pytest.mark.parametrize(
    ("x", "y", "radius"),
    [(10, 11, 5), (4.5, 5.5, 2.5), (0, 0, 2), (20.25, 30.2, 8), (-2, 1, 2), (-5, 1, 2), (3, 40, 2), (0, 2, 64)],
)
def test_core_pixels_include_the_same_border_points(x: float, y: float, radius: float) -> None:
    darkness = np.arange(31 * 21, dtype=np.float32).reshape(31, 21)
    yy, xx = np.indices(darkness.shape)
    expected = darkness[np.hypot(xx - x, yy - y) <= radius]
    np.testing.assert_array_equal(_core_pixels(darkness, x, y, radius), expected)


def test_flat_and_circular_particle_measurements() -> None:
    image = np.full((48, 48), 130, dtype=np.uint8)
    bounds = (18.0, 18.0, 30.0, 30.0, 24.0, 24.0)
    result = measure_particle(image, *bounds)
    assert result[:3] == (12, 24, 24)
    assert result[7] == "bbox_fallback_no_contrast"
    yy, xx = np.indices(image.shape)
    image[(xx - 24) ** 2 + (yy - 24) ** 2 <= 36] = 20
    result = measure_particle(image, *bounds)
    assert result[1:3] == (24, 24)
    assert result[7] == "contrast_area_f70_bg90_component"
    assert result[-1] > 0
    assert result[0] == 2 * math.sqrt(result[-1] / math.pi)
