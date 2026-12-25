"""Numerical and checkpoint contracts for the two-stage complex depth scorer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from holod3.checkpoints import load_state_checkpoint
from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from src.depth.complex import SpatialRefiner, encode_wave, load_complex_checkpoint, save_complex_checkpoint
from src.depth.radial import RadialRanker, radial_conditions, save_radial_checkpoint
from src.detection.complex_focus import EXCLUSION, ComplexFocus, centre_offsets, peak_capacity
from src.detection.local_focus import LocalFocus, patch_intensity


def _inputs(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        dict(
            diameter_um=116.0,
            diameter_method="contrast",
            conf=0.9,
            w=16.0,
            h=17.0,
            xc=32.25,
            yc=30.0,
            seg_xc=32.25,
            seg_yc=31.5,
        ),
        index=range(n),
    )


def _local(block: int, device: torch.device) -> LocalFocus:
    setup = SimpleNamespace(
        image_size=80,
        padding_side=104,
        slice_spacing_um=100.0,
        slice_transfer=torch.ones(1, device=device),
    )
    return LocalFocus(setup, 0.6328, 10, block + 1)


def test_encoding_carrier_and_measurements() -> None:
    torch.manual_seed(26)
    field = torch.rand(3, 64, 64, dtype=torch.complex64)
    valid = torch.rand(3, 64, 64) > 0.1
    valid[1].zero_()
    encoded = encode_wave(field, valid)
    assert encoded.dtype == torch.uint8 and torch.all(encoded[1] == 128)
    rotated = encode_wave(field * (0.6 + 0.8j), valid)
    torch.testing.assert_close(encoded, rotated, atol=1, rtol=0)
    rows = _inputs(1)
    offsets = centre_offsets(rows)
    np.testing.assert_allclose(offsets, [[0.1875, -0.375, 0.75, 0]])
    rows["truth_z_um"] = 4000
    rows["x_px"] = 9999
    np.testing.assert_array_equal(centre_offsets(rows), offsets)
    rows.loc[0, "xc"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        centre_offsets(rows)


def test_complex_model_binding_and_config(tmp_path: Path) -> None:
    parent, path = tmp_path / "rank.pt", tmp_path / "combined.pt"
    save_radial_checkpoint(parent, RadialRanker(width=16), 12)
    network = SpatialRefiner(scan=True)
    with pytest.raises(ValueError, match="SHA-256"):
        save_complex_checkpoint(path, parent, network, expected_radial_sha256="wrong", margin=2.5)
    save_complex_checkpoint(path, parent, network, expected_radial_sha256=sha256_file(parent), margin=2.5)
    opts = dict(slice_step=12, pixel_pitch_um=10.0, slice_spacing_um=100.0, wavelength_um=0.6328)
    device = torch.device("cpu")
    rank, second, info = load_complex_checkpoint(path, device, **opts)
    assert not rank.training and not second.training and second.scan
    assert info["radial_source_sha256"] == sha256_file(parent) and info["margin"] == 2.5
    for key, tensor in second.state_dict().items():
        torch.testing.assert_close(network.state_dict()[key], tensor, atol=0, rtol=0)
    for change in ({"slice_step": 8}, {"pixel_pitch_um": 12.0}, {"slice_spacing_um": 120.0}, {"wavelength_um": 0.4}):
        with pytest.raises(ValueError):
            load_complex_checkpoint(path, device, **(opts | change))
    cfg = PipelineConfig.preset("radial-area").to_dict()
    cfg["reconstruction"].update(depth_scorer="complex", slice_step=12)
    cfg["models"].update(yolo=str(parent), depth_primary=str(path), diameter=str(parent))
    cfg["runtime"].update(device="cpu", yolo_device="cpu", inline_stages=True, fused_radial_reductions=True)
    pipeline = HoloD3Pipeline(PipelineConfig.from_mapping(cfg))
    cmd = pipeline.build_command(
        acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path
    )
    assert cmd[cmd.index("--depth-scorer") + 1] == "complex"
    assert "--fused-radial-reductions" not in cmd and "--inline-stages" in cmd
    cfg["fallbacks"]["depth_router"] = True
    with pytest.raises(ValueError, match="router"):
        PipelineConfig.from_mapping(cfg)
    state = load_state_checkpoint(path, map_location=device)
    for bad_key, value in (("margin", float("nan")), ("scan", 1)):
        torch.save(state | {bad_key: value}, path)
        with pytest.raises(ValueError):
            load_complex_checkpoint(path, device, **opts)
    state["radial"]["state_dict"]["shift"][0] += 0.1
    torch.save(state, path)
    with pytest.raises(ValueError, match="Mismatched"):
        load_complex_checkpoint(path, device, **opts)


def _check_selection(device, block, step, n, kernels=None, ties=False):
    torch.manual_seed(36)
    levels = [*range(1, 126, step), 126]
    model = RadialRanker(width=16).to(device).eval()
    if ties:
        for parameter in model.parameters():
            parameter.zero_()
    local = _local(block, device)
    scorer = ComplexFocus(model, local, levels, SpatialRefiner().to(device).eval(), margin=2.5)
    scorer.kernels = kernels
    inputs = _inputs(n)
    x = torch.randint(-30, 40, (n,), dtype=torch.int32, device=device)
    y = torch.randint(-30, 40, (n,), dtype=torch.int32, device=device)
    scorer.begin_frame(x, y, inputs)
    desc = torch.randn(len(levels), n, 64, device=device)
    fields = torch.rand(len(levels), 104, 104, device=device, dtype=torch.complex64)
    scratch = torch.empty((block, n, 64), device=device)
    for first in range(0, len(levels), block):
        count = min(block, len(levels) - first)
        local.fields[1 : count + 1].copy_(fields[first : first + count])
        scratch[:count].copy_(desc[first : first + count])
        scorer.score_profiles(scratch[:count])
        scratch.fill_(torch.nan)
    table, scores = scorer.candidates()
    ref = model(desc.transpose(0, 1), torch.as_tensor(radial_conditions(inputs), device=device))
    masked = ref[..., 0].clone()
    planes = torch.tensor(levels, device=device)
    for rank in range(3):
        values, idx = masked.max(1)
        col = table[:, rank]
        stored = scorer.slots[local.rows, col]
        assert torch.equal(scorer.ids[local.rows, col], idx)
        torch.testing.assert_close(scores[:, rank], values, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(scorer.sizes[local.rows, col], ref[local.rows, idx, 1], atol=2e-5, rtol=2e-5)
        cropped = fields[idx[:, None, None], local.yy, local.xx]
        torch.testing.assert_close(scorer.patches[local.rows, stored], cropped, atol=0, rtol=0)
        masked.masked_fill_((planes[None] - planes[idx, None]).abs() <= EXCLUSION, -torch.inf)


@pytest.mark.parametrize(("block", "step", "n"), [(1, 12, 1), (2, 8, 3), (8, 16, 11), (5, 20, 2), (3, 4, 4)])
@torch.inference_mode()
def test_streaming_matches_full_sweep(block: int, step: int, n: int) -> None:
    _check_selection(torch.device("cpu"), block, step, n, ties=step == 8)


@pytest.mark.parametrize("scan", [False, True])
@torch.inference_mode()
def test_few_planes_margin_bounds_and_incomplete_input(scan: bool) -> None:
    local = _local(3, torch.device("cpu"))
    model = RadialRanker(width=16).eval()
    correction = SpatialRefiner(scan=scan).eval()
    for net in (model, correction):
        for p in net.parameters():
            p.zero_()
    correction.head[-1].bias[1] = 100
    origin = torch.zeros(1, dtype=torch.int32)
    for levels, margin, evaluated in (
        ([12], 2.5, 1),
        ([12, 28, 29], 2.5, 2),
        ([12, 32, 52], 0, 1),
        ([12, 32, 52], 2.5, 3),
    ):
        scorer = ComplexFocus(model, local, levels, correction, margin)
        scorer.begin_frame(origin, origin, _inputs(1))
        with pytest.raises(RuntimeError, match="Missing"):
            scorer.finish()
        for i in range(len(levels)):
            local.fields[i + 1].fill_(0.5 + 0.1j)
        scorer.score_profiles(torch.ones(len(levels), 1, 64))
        coarse, _ = scorer.finish()
        assert coarse.item() == levels[0] and scorer.evaluated == evaluated and scorer.picked.item() == 0
        refined, crops = scorer.refocus(coarse)
        assert refined.item() == min(levels[-1], levels[0] + 16)
        torch.testing.assert_close(crops, torch.full_like(crops, 0.26), atol=2e-6, rtol=1e-5)


@torch.inference_mode()
def test_reranking_uses_the_selected_field_and_retains_roi_order() -> None:
    class SelectByBrightness(torch.nn.Module):
        scan = False

        def forward(self, values, variables, centres, sharpness):
            score = values[:, 0].float().mean((1, 2))
            return torch.stack((score, score * 0, score * 0, score * 0), dim=1)

    local = _local(3, torch.device("cpu"))
    model = RadialRanker(width=16).eval()
    for p in model.parameters():
        p.zero_()
    scorer = ComplexFocus(model, local, [5, 26, 47], SelectByBrightness(), 2.5)
    origin = torch.zeros(2, dtype=torch.int32)
    scorer.begin_frame(origin, origin, _inputs(2))
    for i, value in enumerate([0.3, 0.5, 0.4]):
        local.fields[i + 1].fill_(value)
    scorer.score_profiles(torch.zeros(3, 2, 64))
    scorer.scores[1, 0] = 5
    coarse, score = scorer.finish()
    assert coarse.tolist() == [26, 5] and score.tolist() == [0, 5]
    assert scorer.picked.tolist() == [1, 0] and scorer.evaluated == 4
    _, images = scorer.refocus(coarse)
    torch.testing.assert_close(images[:, 0, 0], torch.tensor([0.25, 0.09]))
    torch.testing.assert_close(images, patch_intensity(local.best_field, local.valid))


@torch.inference_mode()
def test_invalid_scores_and_empty_frame() -> None:
    with pytest.raises(ValueError, match="increasing"):
        peak_capacity([1, 1])
    local = _local(1, torch.device("cpu"))
    model = RadialRanker(width=16)
    model.head[-1].bias.fill_(torch.nan)
    scorer = ComplexFocus(model, local, [5], SpatialRefiner(), 2.5)
    local.fields.zero_()
    for n in (0, 1):
        x = torch.zeros(n, dtype=torch.int32)
        scorer.begin_frame(x, x, _inputs(n))
        scorer.score_profiles(torch.zeros(1, n, 64))
        if n:
            with pytest.raises(ValueError, match="finite"):
                scorer.finish()
        else:
            coarse, _ = scorer.finish()
            assert scorer.refocus(coarse)[1].shape == (0, 64, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_cuda_storage_on_another_stream() -> None:
    from src.common.cuda_radial import CudaRadialReductions

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    kernels = CudaRadialReductions(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for step in (8, 12, 16, 20, 24):
            for block, n in ((1, 1), (2, 13), (8, 32)):
                _check_selection(device, block, step, n, kernels, ties=block == 2)
    stream.synchronize()
