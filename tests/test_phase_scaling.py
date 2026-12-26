from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.acquisition import OpticsConfig
from holod3.detector import DetectionArrays
from holod3.phase_grid import PhaseGrid, reference_grid
from src.detection.depth_runtime import crop_start_tensors
from src.detection.local_focus import local_phase
from src.detection.raw_detect_best import sensor_detections, square_input
from src.diam.rim import append_rim_estimates

BASE = OpticsConfig(0.6328, 10, 1024, 80200, 100, 1024)


def test_reference_planes_and_fractional_last_gap():
    grid = PhaseGrid(BASE)
    assert reference_grid(BASE) and grid.z == grid.xy == 1
    assert grid.planes() == [*range(1, 1024, 16), 1024]
    optics = OpticsConfig(0.532, 6.5, (768, 640), 40300, 60, 512)
    grid = PhaseGrid(optics)
    assert not reference_grid(optics)
    assert grid.z == pytest.approx(0.65**2 * 0.6328 / 0.532)
    assert grid.last % 1 != 0
    planes = np.array(grid.planes())
    assert 0 < planes[-1] - planes[-2] < 16
    slices = grid.acquisition_slices(planes)
    np.testing.assert_allclose(slices[[0, -1]], [1, 512])
    np.testing.assert_allclose((slices - 1) * 60, (planes - 1) * grid.spacing_um)
    assert grid.summary()["depth_span_um"] == 511 * 60
    assert grid.coarse_count == len(planes)


def test_short_scan_and_exact_endpoint():
    grid = PhaseGrid(replace(BASE, pixel_pitch_um=5, slice_count=2))
    assert grid.planes() == [1, 5]
    assert grid.spacing_um == 25
    assert PhaseGrid(replace(BASE, slice_count=17)).planes() == [1, 17]
    with pytest.raises(ValueError, match="at least two"):
        PhaseGrid(replace(BASE, slice_count=1))


def test_cache_check_handles_long_scans_without_building_the_grid():
    PhaseGrid(BASE).check_cache(1536, 659)
    with pytest.raises(ValueError, match="659 MiB"):
        PhaseGrid(BASE).check_cache(1536, 658)
    with pytest.raises(ValueError, match="depth span"):
        PhaseGrid(replace(BASE, slice_count=10**12)).check_cache(1536, 4096)


def test_physical_angular_spectrum_has_no_carrier():
    wavelength, pitch, side = 0.532, 3.45, 17
    f = np.fft.fftfreq(side, d=pitch)
    q = wavelength**2 * (f[None, :] ** 2 + f[:, None] ** 2)
    phase = local_phase(wavelength, pitch, torch.device("cpu"), side=side)
    assert phase[0, 0] == 0
    np.testing.assert_allclose(phase, (1 - np.sqrt(1 - q)) * 2 * np.pi / wavelength, rtol=5e-7)


def test_scaled_rim_clips_only_depth_and_preserves_physical_fallback():
    grid = PhaseGrid(replace(BASE, pixel_pitch_um=5, slice_count=3, reconstruction_start_um=15000))
    rows = pd.DataFrame(
        {
            "z_um": [100, 195, 5, 90],
            "final_diameter_um": [31, 32, 33, 34],
            "diameter_fallback_to_contrast_area": [0, 0, 0, 1],
        }
    )
    shifts = np.array([[80, 2, 1], [80, 2, 1], [-80, -2, 1], [80, 2, 1]])
    append_rim_estimates(rows, shifts, 15000, grid=grid)
    np.testing.assert_allclose(rows.rim_z_um, [120, 200, 0, 90])
    np.testing.assert_allclose(rows.rim_depth_um, [15120, 15200, 15000, 15090])
    np.testing.assert_allclose(rows.rim_diameter_um, [32, 33, 32, 34])
    assert rows.rim_applied.tolist() == [True, True, True, False]


@pytest.mark.parametrize(("h", "w"), [(12, 8), (7, 12)])
def test_sensor_padding_detection_and_valid_crop(h, w):
    pixels = np.arange(h * w, dtype=np.uint8).reshape(h, w)
    padded = square_input(pixels)
    assert padded.shape == (12, 12)
    np.testing.assert_array_equal(padded[:h, :w], pixels)
    boxes = np.array([[w - 1, h - 1, 4, 4], [w, h - 1, 4, 4], [w - 1, h, 4, 4]])
    result = sensor_detections(DetectionArrays(boxes, boxes, np.ones(3), np.arange(3)), h, w)
    assert result.classes.tolist() == [0]
    rows = pd.DataFrame({"seg_xc": [w], "seg_yc": [h]})
    x, y, valid = crop_start_tensors(rows, 4, (h, w), torch.device("cpu"))
    assert valid.sum() == 4
    assert x.max() == w - 1 and y.max() == h - 1
