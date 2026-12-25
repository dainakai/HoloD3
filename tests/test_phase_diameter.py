"""Phase inputs, focal-plane reuse and restricted diameter checkpoint compatibility."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.depth.complex import SpatialRefiner, encode_wave
from src.depth.radial import RadialRanker
from src.detection.complex_focus import ComplexFocus
from src.detection.local_focus import HALO, LocalFocus, patch_intensity
from src.diam.inference import optimize_slice_model_backend, phase_mask_moments, predict_diameter_batch
from src.diam.model import (
    PHASE_AREA_FORMAT,
    AreaDiameterNet,
    PhaseAreaDiameterNet,
    load_model,
    save_model_checkpoint,
)


@pytest.mark.parametrize("n", [0, 3, 513])
@torch.inference_mode()
def test_refocus_preserves_intensity_and_encodes_the_same_field(n):
    torch.manual_seed(193)
    setup = SimpleNamespace(
        image_size=80, padding_side=256, slice_spacing_um=100, slice_transfer=torch.ones(1),
    )
    local = LocalFocus(setup, 0.6328, 10, 9, retain_fields=False)
    focus = ComplexFocus(RadialRanker(width=8), local, [1, 13, 25], SpatialRefiner(), margin=2.5)
    x = torch.arange(n) % 81 - 32
    local.begin_frame(x, x.flip(0))
    local.best_field = torch.randn(n, 96, 96, dtype=torch.complex64)
    focus.offset = torch.linspace(-2.25, 2.25, n)
    coarse = torch.arange(n) % 3 * 12 + 1
    z, original = focus.refocus(coarse)
    z2, crops = focus.refocus(coarse, include_phase=True)
    assert crops.shape == (n, 3, 64, 64)
    torch.testing.assert_close(z, z2, atol=0, rtol=0)
    torch.testing.assert_close(original, crops[:, 0], atol=0, rtol=0)
    if n == 0:
        return
    assert z.min() >= 1 and z.max() <= 25
    for i in range(0, n, 512):
        part = slice(i, i + 512)
        freq = torch.fft.fft2(local.best_field[part])
        delta = (z[part] - coarse[part])[:, None, None]
        field = torch.fft.ifft2(freq * torch.exp(1j * delta * local.phase))
        valid = local.valid[part]
        intensity = patch_intensity(field, valid)
        encoded = encode_wave(field[:, HALO:-HALO, HALO:-HALO], valid)
        torch.testing.assert_close(intensity, crops[part, 0], atol=0, rtol=0)
        torch.testing.assert_close((encoded.float() - 128) / 120, crops[part, 1:], atol=0, rtol=0)
    assert crops[:, 2].min() < 0 < crops[:, 2].max()


@torch.inference_mode()
def test_phase_checkpoint_channel_order_and_unsigned_intensity_only(tmp_path):
    torch.manual_seed(46)
    model = PhaseAreaDiameterNet().eval()
    norm = {"log_diam_mean": math.log(model.reference_um), "log_diam_std": 1.0}
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, model, {}, 1, {}, norm, 1.3)
    loaded, restored, factor, meta = load_model(path, torch.device("cpu"))
    assert meta["checkpoint_format"] == PHASE_AREA_FORMAT and isinstance(loaded, PhaseAreaDiameterNet)
    assert factor == 1.3 and restored == norm
    crops = torch.rand(4, 3, 64, 64) * 2 - 1
    x = crops.clone()
    x[:, 0] = x[:, 0].clamp(0, 1).mul(255).round().div(255)
    net_input = model._inputs(x)
    torch.testing.assert_close(net_input[:, 0], (x[:, 0] - 0.3) * 8)
    torch.testing.assert_close(net_input[:, 1], model.radius[0, 0].expand(4, -1, -1))
    torch.testing.assert_close(net_input[:, 2], (x[:, 1] - 0.5) * 8)
    torch.testing.assert_close(net_input[:, 3], x[:, 2] * 8)
    expected, scale, _ = model.measurement(x)
    prediction, sigma, log_d, log_sigma = predict_diameter_batch(loaded, crops, norm, factor)
    output = np.full((4, 3), np.nan, dtype=np.float32)
    measured = predict_diameter_batch(loaded, crops, norm, factor, phase_moments=output)
    for reference, actual in zip((prediction, sigma, log_d, log_sigma), measured, strict=True):
        np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(output, phase_mask_moments(loaded.measurement(x)[2]).numpy())
    with pytest.raises(ValueError, match="Phase moments"):
        predict_diameter_batch(loaded, crops, norm, factor, phase_moments=output[:2])
    with pytest.raises(ValueError, match="Phase moments"):
        predict_diameter_batch(AreaDiameterNet(), crops[:, 0], norm, factor, phase_moments=output)
    np.testing.assert_allclose(prediction, expected.numpy(), rtol=1e-6)
    np.testing.assert_allclose(sigma, scale.numpy() * factor, rtol=1e-6)
    np.testing.assert_allclose(np.log(prediction), log_d, rtol=1e-6)
    np.testing.assert_allclose(sigma / prediction, log_sigma, rtol=1e-6)
    with pytest.raises(ValueError, match="imaginary"):
        loaded(crops[:, :1])
    with pytest.raises(ValueError, match="three floating"):
        predict_diameter_batch(loaded, crops[:, 0], norm, factor)
    with pytest.raises(ValueError, match="three floating"):
        predict_diameter_batch(loaded, crops.byte(), norm, factor)
    with pytest.raises(ValueError, match="four-view"):
        predict_diameter_batch(loaded, crops, norm, factor, calibration=object())
    with pytest.raises(ValueError, match="Torch"):
        optimize_slice_model_backend(loaded, backend="tensorrt", device=torch.device("cpu"), batch_size=4, crop_size=64)


def test_mask_centres_have_pixel_units_and_unambiguous_axis_order():
    logits = torch.full((5, 16, 16), -1000.0)
    logits[0, 0, 2] = 1000
    logits[1, 3, 15] = 1000
    logits[2, 6, 2:4] = 1000
    logits[3] = 0
    reference = [[9.5, 1.5, 0], [61.5, 13.5, 0], [11.5, 25.5, 0], [31.5, 31.5, 0.5], [31.5, 31.5, 1]]
    torch.testing.assert_close(phase_mask_moments(logits), torch.tensor(reference))
    assert phase_mask_moments(logits[:0]).shape == (0, 3)
    with pytest.raises(ValueError, match="16 x 16"):
        phase_mask_moments(logits[0])


@torch.inference_mode()
def test_zero_phase_weights_recover_intensity_head():
    torch.manual_seed(70)
    base = AreaDiameterNet().eval()
    model = PhaseAreaDiameterNet().eval()
    state = base.state_dict()
    state["stem.0.0.weight"] = torch.nn.functional.pad(state["stem.0.0.weight"], (0, 0, 0, 0, 0, 2))
    model.load_state_dict(state, strict=True)
    x = torch.randn(3, 3, 64, 64)
    torch.testing.assert_close(model(x), base(x[:, :1]), rtol=1e-5, atol=1e-6)
