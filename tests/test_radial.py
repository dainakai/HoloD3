from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from holod3.reconstruction import PropagationSetup
from src.depth.radial import (
    RadialProfiles,
    RadialRanker,
    load_radial_checkpoint,
    radial_conditions,
    save_radial_checkpoint,
)
from src.detection.local_focus import SIDE, LocalFocus
from src.detection.radial_focus import RadialFocus


def sample_rows(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        dict(
            diameter_um=140.0,
            diameter_method="fallback",
            w=14.0,
            h=14.0,
            xc=31.5,
            yc=31.5,
            seg_xc=31.5,
            seg_yc=31.5,
            conf=0.75,
        ),
        index=range(n),
    )


def make_local(block: int) -> LocalFocus:
    setup = PropagationSetup(
        image_size=SIDE,
        padding_side=SIDE,
        slice_count=22,
        slice_spacing_um=100.0,
        reconstruction_start_um=80200.0,
        phase_forward=None,
        phase_inverse=None,
        initial_transfer=torch.ones(1),
        slice_transfer=torch.ones(1),
        distortion_coefficients=None,
    )
    return LocalFocus(setup, 0.6328, 10.0, block + 1)


def test_radial_profiles_measure_annuli_and_ignore_rotation() -> None:
    profiles = RadialProfiles(torch.device("cpu"))
    axis = torch.arange(64) - 31.5
    r = torch.sqrt(axis[:, None] ** 2 + axis[None, :] ** 2)
    ring = ((r >= 4) & (r < 6)).float()
    expected = torch.zeros(16)
    expected[2] = 1
    torch.testing.assert_close(profiles.extract(ring)[0, :16], expected)
    image = torch.rand(4, 64, 64, generator=torch.Generator().manual_seed(98))
    profile = profiles.extract(image)
    for view in (image.rot90(1, (1, 2)), image.flip(2)):
        torch.testing.assert_close(profiles.extract(view), profile, atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="64 x 64"):
        profiles.extract(torch.zeros(4, 32, 32))


def test_conditions_ignore_depth_and_label_columns() -> None:
    rows = sample_rows(1)
    result = radial_conditions(rows)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[0, 0, 0, 0.5, 1, 0, 14 / 32, 14 / 32]])
    rows["truth_z_um"] = 12345
    rows["final_diameter_um"] = 500
    np.testing.assert_array_equal(result, radial_conditions(rows))
    with pytest.raises(ValueError, match="Missing radial depth inputs"):
        radial_conditions(rows.drop(columns=["conf"]))
    rows["seg_yc"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        radial_conditions(rows)


@pytest.mark.parametrize("context", [False, True])
@pytest.mark.parametrize("block", [1, 2, 3, 8])
@torch.inference_mode()
def test_stream_matches_all_planes_and_winning_patches(block: int, context: bool) -> None:
    local = make_local(block)
    n = 4
    rows = sample_rows(n)
    origins = torch.tensor([16, 15, 16, 32])
    torch.manual_seed(29)
    model = RadialRanker(width=24, context=context).eval()
    for planes in (1, 2, 5, 9, 16, 17):
        slices = list(range(1, 8 * planes, 8))
        if planes > 1:
            slices[-1] -= 3
        stream = RadialFocus(model, local, slices)
        stream.begin_frame(origins, origins, rows)
        crops = torch.rand(planes, n, 64, 64)
        profiles = stream.profiles.extract(crops).view(planes, n, 64).transpose(0, 1)
        scores = model(profiles, torch.from_numpy(radial_conditions(rows)))[:, :, 0]
        expected, indices = scores.max(dim=1)
        for start in range(0, planes, block):
            batch = crops[start : start + block]
            for j in range(len(batch)):
                local.fields[j + 1].fill_(start + j + 1j)
            stream.score_block(batch)
        result, values = stream.finish()
        torch.testing.assert_close(result, torch.tensor(slices, dtype=torch.int32)[indices])
        torch.testing.assert_close(values, expected)
        torch.testing.assert_close(local.best_field, (indices + 1j)[:, None, None].expand(n, SIDE, SIDE))
        stream.begin_frame(origins, origins, rows)
        with pytest.raises(RuntimeError, match="Missing coarse"):
            stream.finish()


@torch.inference_mode()
def test_plateau_selects_earliest_plane_and_nan_scores_fail() -> None:
    local = make_local(2)
    model = RadialRanker(width=16, condition=False).eval()
    for p in model.parameters():
        p.zero_()
    stream = RadialFocus(model, local, [3, 11, 12])
    local.fields.zero_()
    for value in (0.0, torch.nan):
        model.head[-1].bias.fill_(value)
        stream.begin_frame(torch.tensor([16]), torch.tensor([16]), pd.DataFrame())
        stream.score_block(torch.zeros(2, 1, 64, 64))
        stream.score_block(torch.zeros(1, 1, 64, 64))
        plane, _ = stream.finish()
        if value == 0:
            assert plane.item() == 3
        else:
            with pytest.raises(ValueError, match="finite"):
                local.refine(plane, 3, 12)


def test_checkpoint_roundtrip_and_sampling_guards(tmp_path: Path) -> None:
    path = tmp_path / "rank.pt"
    device = torch.device("cpu")
    model = RadialRanker(width=32, condition=False).eval()
    save_radial_checkpoint(path, model, 8)
    opts = dict(slice_step=8, pixel_pitch_um=10.0, slice_spacing_um=100.0)
    loaded, info = load_radial_checkpoint(path, device, **opts)
    assert not loaded.training and info["slice_step"] == 8 and info["width"] == 32
    x = torch.rand(3, 7, 64)
    torch.testing.assert_close(model(x, None), loaded(x, None))
    for changes in ({"slice_step": 4}, {"pixel_pitch_um": 9.0}, {"slice_spacing_um": 50.0}):
        with pytest.raises(ValueError, match="(slice_step|requires)"):
            load_radial_checkpoint(path, device, **(opts | changes))
    torch.save({"state_dict": {}}, path)
    with pytest.raises(ValueError, match="radial_depth_v1"):
        load_radial_checkpoint(path, device, **opts)


def test_radial_preset_forwarding_and_backend_guards(tmp_path: Path) -> None:
    config = PipelineConfig.preset("radial-area")
    config.validate()
    assert PipelineConfig.preset("production").reconstruction.depth_scorer == "focus"
    assert config.reconstruction.local_refinement and not config.fallbacks.depth_router
    assert config.runtime.depth_model_backend == config.runtime.diameter_model_backend == "torch"
    assert PipelineConfig.from_mapping(config.to_dict()) == config
    weights = tmp_path / "custom"
    weights.touch()
    configured = config.with_models(yolo=str(weights), depth_primary=str(weights), diameter=str(weights))
    command = HoloD3Pipeline(configured).build_command(
        acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path / "run"
    )
    assert command[command.index("--depth-scorer") + 1] == "radial"
    assert command[command.index("--depth-slice-step") + 1] == "8"
    assert {"--local-refinement", "--no-depth-router", "--no-depth-cuda-graphs"}.issubset(command)
    assert "--no-detector-cudnn-benchmark" in command
    assert config.detection.batch_size == 8 and config.detection.image_load_workers == 4
    assert PipelineConfig.preset("refined-area").runtime.detector_cudnn_benchmark
    with_tuning = configured.with_runtime(detector_cudnn_benchmark=True)
    tuned_command = HoloD3Pipeline(with_tuning).build_command(
        acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path / "fast"
    )
    assert "--no-detector-cudnn-benchmark" not in tuned_command
    with pytest.raises(ValueError, match="detector_cudnn_benchmark"):
        configured.with_runtime(detector_cudnn_benchmark=1)
    with pytest.raises(ValueError, match="router"):
        config.with_fallbacks(depth_router=True)
    with pytest.raises(ValueError, match="torch depth backend"):
        config.with_runtime(depth_model_backend="tensorrt")


@pytest.mark.parametrize("block", [1, 2, 8])
@torch.inference_mode()
def test_profile_stream_preserves_boundary_in_reused_single_particle_buffer(block: int) -> None:
    local = make_local(block)
    rows = sample_rows(1)
    torch.manual_seed(818)
    model = RadialRanker(width=24).eval()
    planes = list(range(1, 22, 2))
    stream = RadialFocus(model, local, planes)
    origin = torch.tensor([16])
    stream.begin_frame(origin, origin, rows)
    desc = torch.rand(len(planes), 1, 64)
    buffer = torch.empty((block, 1, 64))
    expected, idx = model(desc.transpose(0, 1), torch.from_numpy(radial_conditions(rows)))[:, :, 0].max(1)
    for start in range(0, len(planes), block):
        batch = desc[start : start + block]
        buffer[: len(batch)].copy_(batch)
        for j in range(len(batch)):
            local.fields[j + 1].fill_(start + j + 1j)
        stream.score_profiles(buffer[: len(batch)])
        buffer.fill_(torch.nan)
    choice, value = stream.finish()
    torch.testing.assert_close(value, expected)
    assert choice.item() == planes[idx.item()]
    assert torch.all(local.best_field == idx.item() + 1j)
    with pytest.raises(ValueError, match="profiles"):
        stream.score_profiles(torch.zeros(1, 1, 32))
