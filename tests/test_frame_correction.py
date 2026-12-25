"""Frame-local correction does not alter the original optical measurements or match assignments."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from src.detection.depth_and_slice_fused import parse_args
from src.detection.frame_correction import FEATURES, FORMAT, OUTPUTS, FrameCorrection, FrameNet, features


def sample() -> pd.DataFrame:
    return pd.DataFrame(dict(
        frame=[8, 11, 8, 11], file=["a", "b", "a", "b"], xc=82.2, yc=101.4, seg_xc=82.0, seg_yc=101.0,
        img_w=1024, img_h=1024, phase_x_px=82.1, phase_y_px=101.7, phase_mask_softness=0.1, diameter_um=96.0,
        slice_diam_pred_um=[98., 100., 102., 104.], slice_diam_sigma_um=1.23, w=12., h=10., conf=0.7,
        z_um=[0., 102300., 2950., 3150.], coarse_slice=[1, 1024, 33, 33], axial_correction_um=20.,
        depth_candidate_rank=2, rank_before_comparison=1, depth_quality_score=0.53, focus_comparison_margin=1.2,
        bbox_avg_side_um=110., diameter_method="area", diameter_fallback_to_contrast_area=[0, 1, 0, 0],
        model_score=3., coarse_score=2., final_diameter_um=[98., 96., 102., 104.],
    ), index=[80, 99, 15, 22])


def example(tmp_path: Path):
    pair = tmp_path / "pair.json"
    pair.write_text("parent")
    depth = FrameNet().state_dict()
    diameter = FrameNet().state_dict()
    depth["out.4.bias"][:] = torch.tensor([1.0, -1.0])
    diameter["out.4.bias"][:] = torch.tensor([-1.0, 0.5])
    raw = dict(
        format=FORMAT, columns=list(FEATURES), comparison_sha256=sha256_file(pair), depth=depth, diameter=diameter,
    )
    ck = tmp_path / "frame.pt"
    torch.save(raw, ck)
    return ck, pair, raw


def test_bounded_separate_outputs_and_unchanged_fallback(tmp_path):
    ck, pair, _ = example(tmp_path)
    frame = FrameCorrection(ck, pair)
    original = sample()
    rows = original.copy()
    frame.append(rows, 80200)
    pd.testing.assert_frame_equal(original, rows[original.columns], check_exact=True)
    np.testing.assert_allclose(rows.frame_z_um, np.minimum(102300, original.z_um + 120 * np.tanh(1)))
    np.testing.assert_array_equal(rows.frame_depth_um, rows.frame_z_um + 80200)
    np.testing.assert_allclose(rows.frame_diameter_um, original.final_diameter_um + np.array([1, 0, 1, 1]) * 3 * np.tanh(.5))
    assert rows.loc[99, "frame_diameter_um"] == 96
    with pytest.raises(ValueError, match="already present"):
        frame.append(rows, 80200)
    empty = pd.DataFrame()
    frame.append(empty, 80200)
    assert list(empty) == list(OUTPUTS) and empty.empty


def test_context_respects_frame_boundaries_and_padding(tmp_path):
    ck, pair, raw = example(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(916)
        for key in ("depth", "diameter"):
            raw[key]["out.4.weight"].normal_()
    torch.save(raw, ck)
    model = FrameCorrection(ck, pair)
    rows = sample()
    alone = rows.loc[rows.frame == 8].copy()
    rows.loc[rows.frame == 11, "phase_x_px"] = 900
    model.append(rows, 80200)
    model.append(alone, 80200)
    np.testing.assert_allclose(rows.loc[alone.index, list(OUTPUTS)], alone[list(OUTPUTS)], atol=1e-4, rtol=0)
    values = torch.from_numpy(features(alone))[None]
    padded = torch.cat((values, torch.full_like(values, 400)), 1)
    a = model.depth(values, torch.ones((1, 2), dtype=torch.bool))
    b = model.depth(padded, torch.tensor([[True, True, False, False]]))
    torch.testing.assert_close(a, b[:, :2], rtol=0, atol=1e-4)


def test_frame_checkpoint_and_measurement_guards(tmp_path):
    ck, pair, raw = example(tmp_path)
    model = FrameCorrection(ck, pair)
    for key, value in [("comparison_sha256", "0" * 64), ("columns", list(reversed(FEATURES))), ("format", None)]:
        torch.save(raw | {key: value}, ck)
        with pytest.raises(ValueError):
            FrameCorrection(ck, pair)
    for key, value in [("sigma", 0.), ("cap", 90.), ("mu", float("nan"))]:
        state = dict(raw["depth"])
        state[key] = torch.full_like(state[key], value)
        torch.save(raw | {"depth": state}, ck)
        with pytest.raises(ValueError, match="frame correction"):
            FrameCorrection(ck, pair)
    for key, value in [("phase_x_px", np.nan), ("file", "b"), ("depth_candidate_rank", 0)]:
        data = sample()
        data.loc[80, key] = value
        with pytest.raises(ValueError):
            model.append(data, 80200)


def test_frame_config_command_and_partial_input_guards(tmp_path):
    cfg = PipelineConfig.preset("radial-area").to_dict()
    r = cfg["reconstruction"]
    assert r["frame_correction"] is None
    r.update(depth_scorer="complex", slice_step=16, complex_max_candidates=13, axial_correction=__file__)
    cfg["runtime"].update(complex_field_cache_mib=1024, device="cpu", yolo_device="cpu")
    cfg["models"].update(yolo=__file__, depth_primary=__file__, diameter=__file__)
    r.update(frame_correction=" ")
    with pytest.raises(ValueError, match="path or null"):
        PipelineConfig.from_mapping(cfg)
    path = tmp_path / "frame.pt"
    r.update(frame_correction=str(path))
    for change in (dict(phase_centroids=True), dict(phase_centroids=False, focus_comparison=__file__),
                   dict(phase_centroids=True, slice_start=2), dict(slice_start=1, slice_end=512)):
        r.update(change)
        with pytest.raises(ValueError, match="Frame correction"):
            PipelineConfig.from_mapping(cfg)
    r.update(slice_end=0)
    pipeline = HoloD3Pipeline(PipelineConfig.from_mapping(cfg))
    kw = dict(acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing frame correction"):
        pipeline.build_command(**kw)
    path.touch()
    command = pipeline.build_command(**kw)
    assert command[command.index("--frame-correction") + 1] == str(path)
    args = ["--acquisition-config", "demo.yaml", "--run-dir", "run", "--frame-correction", str(path)]
    with pytest.raises(SystemExit):
        parse_args(args)
    args.extend(["--final-output", "out.csv"])
    assert parse_args(args).frame_correction == path
    for opt in ("--row-limit", "--slices"):
        with pytest.raises(SystemExit):
            parse_args([*args, opt, "20"])
