"""Contracts for the optional residual correction after peak selection."""

from types import SimpleNamespace

import pytest
import torch

from holod3.artifacts import sha256_file
from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from src.depth.axial import (
    MAX_SHIFT_UM,
    AxialRefiner,
    axial_features,
    load_axial_checkpoint,
    save_axial_checkpoint,
    wave_derivatives,
)
from src.depth.complex import SpatialRefiner
from src.depth.radial import RadialRanker
from src.detection.complex_focus import ComplexFocus
from src.detection.depth_and_slice_fused import parse_args
from src.detection.local_focus import LocalFocus


def test_features_and_derivative_sign():
    features = axial_features(*[torch.tensor([x]) for x in (12.5, 9, 5.0, 11.0, 140.0)])
    torch.testing.assert_close(features, torch.tensor([[3.5 / 8, -0.5, 1.0, 0.0]]))
    x = torch.ones(1, 3, 64, 64)
    assert not wave_derivatives(x).any()
    x[:, 2, 3, 4] = 3
    result = wave_derivatives(x)
    torch.testing.assert_close(result[0, :, 3, 4], torch.tensor([0.0, 0.0, -8.0, -8.0]))
    torch.testing.assert_close(result[0, :, 3, 5], torch.tensor([0.0, 0.0, 2.0, 2.0]))


@torch.inference_mode()
def test_axial_model_uses_signed_field_and_quantized_intensity():
    torch.manual_seed(391)
    net = AxialRefiner().eval()
    crops = torch.randn(3, 3, 64, 64)
    info = torch.randn(3, 4)
    assert not net.predict(crops, info).any()
    assert net.predict(crops[:0], info[:0]).shape == (0,)
    with pytest.raises(ValueError, match="four features"):
        net.predict(crops, info[:1])
    net.head[-1].weight.normal_()
    x = crops.clone()
    x[:, 0] = (x[:, 0].clamp(0, 1) * 255).round() / 255
    pred = net.predict(crops, info)
    torch.testing.assert_close(pred, net(x, info)[0], atol=0, rtol=0)
    assert 0 < pred.abs().max() <= MAX_SHIFT_UM
    info[0, 0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        net.predict(crops, info)


@torch.inference_mode()
def test_shift_from_clipped_position_reuses_original_field():
    setup = SimpleNamespace(image_size=80, padding_side=256, slice_spacing_um=100, slice_transfer=torch.ones(1))
    local = LocalFocus(setup, 0.6328, 10, 9, retain_fields=False)
    focus = ComplexFocus(RadialRanker(width=8), local, [1, 17, 33], SpatialRefiner(), margin=2.5)
    coarse = torch.tensor([1, 17, 33, 33])
    local.begin_frame(coarse, coarse)
    local.best_field = torch.randn(4, 96, 96, dtype=torch.complex64)
    focus.offset = torch.tensor([-3.0, 1.0, 1.0, -0.5])
    before, _ = focus.refocus(coarse, include_phase=True)
    shift = torch.tensor([1.0, -1.0, -1.5, 2.0])
    z, actual = focus.refocus(coarse, include_phase=True, shift_slices=shift)
    torch.testing.assert_close(z, torch.tensor([2.0, 17.0, 31.5, 33.0]))
    torch.testing.assert_close(focus.refocus(coarse)[0], before)
    focus.offset = z - coarse
    torch.testing.assert_close(focus.refocus(coarse, include_phase=True)[1], actual, rtol=0, atol=0)
    with pytest.raises(ValueError, match="one axial shift"):
        focus.refocus(coarse, shift_slices=shift[:1])


def test_axial_checkpoint_binding_and_invalid_tensors(tmp_path):
    path, parent = tmp_path / "axial.pt", tmp_path / "depth.pt"
    parent.write_bytes(b"parent")
    net = AxialRefiner()
    settings = dict(slice_step=16, max_candidates=13)
    save_axial_checkpoint(path, net, depth_sha256=sha256_file(parent), **settings)
    device = torch.device("cpu")
    loaded = load_axial_checkpoint(path, device, depth_path=parent, **settings)
    assert not loaded.training
    torch.testing.assert_close(net.state_dict(), loaded.state_dict(), rtol=0, atol=0)
    for change in [dict(slice_step=12), dict(max_candidates=3)]:
        with pytest.raises(ValueError, match="differs from training"):
            load_axial_checkpoint(path, device, depth_path=parent, **(settings | change))
    parent.write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent depth"):
        load_axial_checkpoint(path, device, depth_path=parent, **settings)
    net.radius[0, 0, 0, 0] = torch.nan
    save_axial_checkpoint(path, net, depth_sha256=sha256_file(parent), **settings)
    with pytest.raises(ValueError, match="Non-finite"):
        load_axial_checkpoint(path, device, depth_path=parent, **settings)


def test_config_and_command_require_matching_mode_and_file(tmp_path):
    cfg = PipelineConfig.preset("radial-area").to_dict()
    assert cfg["reconstruction"]["axial_correction"] is None
    for wrong in [False, " ", 1]:
        cfg["reconstruction"]["axial_correction"] = wrong
        with pytest.raises(ValueError, match="path or null"):
            PipelineConfig.from_mapping(cfg)
    path = tmp_path / "axial.pt"
    cfg["reconstruction"]["axial_correction"] = str(path)
    with pytest.raises(ValueError, match="complex depth"):
        PipelineConfig.from_mapping(cfg)
    cfg["reconstruction"].update(depth_scorer="complex", diameter_calibration="calibration.json")
    with pytest.raises(ValueError, match="four-view"):
        PipelineConfig.from_mapping(cfg)
    cfg["reconstruction"]["diameter_calibration"] = None
    cfg["runtime"].update(device="cpu", yolo_device="cpu")
    cfg["models"].update(yolo=__file__, depth_primary=__file__, diameter=__file__)
    pipeline = HoloD3Pipeline(PipelineConfig.from_mapping(cfg))
    args = dict(acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing axial"):
        pipeline.build_command(**args)
    path.touch()
    cmd = pipeline.build_command(**args)
    assert cmd[cmd.index("--axial-correction") + 1] == str(path)
    parsed = parse_args(["--acquisition-config", "demo.yaml", "--run-dir", "test", "--axial-correction", str(path)])
    assert parsed.axial_correction == path
