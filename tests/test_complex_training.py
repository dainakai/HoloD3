from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.train_complex_depth import spatial_loss, transform


def test_complex_target_identity_and_distractor() -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.prepare_complex_profiles import geometry_targets

    labels = pd.DataFrame(
        dict(
            particle_id=[4, 3, 5],
            x_px=[32.5, 35.5, 102],
            y_px=[34.5, 30.5, 100],
            z_um=[100, 3900, 8400],
            diameter_um=[85, 43, 50],
        )
    )
    coarse = np.array([[0, 3600, 8400]], dtype=np.float32)
    actual = geometry_targets(np.array([[0, 0]]), coarse, np.array(["4"]), labels)
    np.testing.assert_array_equal(actual, [[[1, 3, 85], [4, -1, 43], [0, 0, 0]]])
    with pytest.raises(ValueError, match="Missing particle"):
        geometry_targets(np.array([[0, 0]]), coarse, np.array(["9"]), labels)


def test_complex_peak_endpoints_and_ties() -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.prepare_complex_profiles import select_peaks

    levels = torch.tensor([0, 16, 32, 48, 64, 65])
    logits = torch.zeros(2, len(levels), 2)
    logits[0, -1, 0] = 3
    torch.testing.assert_close(select_peaks(logits, levels), torch.tensor([[5, 0, 2], [0, 2, 4]]))
    with pytest.raises(ValueError, match="three separated"):
        select_peaks(logits[:, :4], levels[:4])
    logits[0, 2, 1] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        select_peaks(logits, levels)


@pytest.mark.parametrize("step", range(8))
def test_complex_augmentation_moves_mask_and_measurements_together(step: int) -> None:
    x = torch.zeros(1, 3, 2, 64, 64)
    x[:, :, :, 28, 34] = 1
    features = torch.ones(1, 3, 14)
    centres = torch.tensor([[2.5 / 4, -3.5 / 4, 2.5, -3.5]])
    shape = torch.tensor([2.5, -3.5, 90.0]).repeat(1, 3, 1)
    y, variables, offsets, geometry = transform(x, features, centres, shape, step)
    expected = y[0, 0, 0].nonzero()[0].flip(0) - 31.5
    torch.testing.assert_close(offsets[0, :2] * 4, expected)
    torch.testing.assert_close(offsets[0, 2:], expected)
    torch.testing.assert_close(geometry[0, :, :2], expected.expand(3, 2))
    torch.testing.assert_close(geometry[:, :, 2], shape[:, :, 2])
    assert variables[0, 0, 2] == (-1 if (step // 2) % 2 else 1)
    assert features[0, 0, 2] == 1


def test_complex_loss_without_correct_candidates_has_finite_gradients() -> None:
    pred = torch.zeros(6, 4, requires_grad=True)
    masks = torch.zeros(6, 16, 16, requires_grad=True)
    centres = torch.zeros(6, 2, requires_grad=True)
    loss = spatial_loss(
        (pred, masks, centres), torch.zeros(2, 3, 3), torch.full((2, 3), 5000.0), torch.tensor([120.0, 300.0])
    )
    loss.backward()
    assert all(torch.isfinite(x.grad).all() for x in (pred, masks, centres))
    assert (pred.grad[:, 2] > 0).all()
    assert pred.grad[:, [0, 1, 3]].count_nonzero() == 0
