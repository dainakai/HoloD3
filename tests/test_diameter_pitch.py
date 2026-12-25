from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.detection.depth_and_slice_fused import add_hybrid_columns
from src.diam.inference import convert_diameter_pitch, training_pitch_um
from src.diam.model import AreaDiameterNet


@pytest.mark.parametrize("pitch,expected", [(5, 50), (10, 100), (15, 150)])
def test_diameter_and_uncertainty_share_the_acquisition_scale(pitch, expected):
    d = np.array([100], dtype=np.float32)
    result = (d, d / 10, np.log(d), d / 1000)
    scale = pitch / training_pitch_um(torch.nn.Identity(), {})
    converted = convert_diameter_pitch(result, scale)
    if pitch == 10:
        assert converted is result
    pred, sigma, mu_log, sigma_log = converted
    assert pred.item() == expected
    assert sigma.item() == expected / 10
    assert np.exp(mu_log).item() == pytest.approx(expected)
    assert sigma_log is result[3]


def test_custom_and_fixed_grid_checkpoints():
    norm = {"training_pixel_pitch_um": 7.5}
    assert training_pitch_um(torch.nn.Identity(), norm) == 7.5
    assert training_pitch_um(AreaDiameterNet(), norm) == 10
    for pitch in (0, -10, np.nan, np.inf):
        with pytest.raises(ValueError, match="training_pixel_pitch_um"):
            training_pitch_um(torch.nn.Identity(), {"training_pixel_pitch_um": pitch})


@pytest.mark.parametrize("pitch,raw,expected,fallback", [(5, 180, 275, 1), (15, 80, 120, 0)])
def test_safety_rule_compares_physical_lengths_once(pitch, raw, expected, fallback):
    d = np.array([raw], dtype=np.float32)
    pred, *_ = convert_diameter_pitch((d, d / 10, np.log(d), d / 1000), pitch / 10)
    rows = pd.DataFrame(dict(
        w=300 / pitch, h=300 / pitch, diameter_um=275., slice_diam_pred_um=pred, seg_xc=5, seg_yc=6, slice=2,
    ))
    result, count = add_hybrid_columns(
        rows, ratio_threshold=0.35, min_bbox_side_um=250., pixel_pitch_um=pitch,
        reconstruction_start_um=1000., slice_spacing_um=10.,
    )
    assert count == fallback
    assert result.final_diameter_um.item() == expected
