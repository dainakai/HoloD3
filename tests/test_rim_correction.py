"""The measured rim reuses the existing crop and preserves all original estimates."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from src.detection.depth_and_slice_fused import parse_args
from src.diam.inference import predict_diameter_batch
from src.diam.model import PhaseAreaDiameterNet
from src.diam.rim import (
    ENSEMBLE_FORMAT,
    FEATURES,
    FORMAT,
    OUTPUTS,
    RimCorrection,
    RimEnsemble,
    RimNet,
    RimSampler,
    append_rim_estimates,
)

CPU = torch.device("cpu")


def checkpoint(root):
    pair = root / "pair.json"
    pair.write_text("upstream")
    path = root / "model.pt"
    state = RimNet().state_dict()
    state["net.6.bias"][:] = torch.tensor([1., -0.5])
    obj = dict(format=FORMAT, columns=list(FEATURES), comparison_sha256=sha256_file(pair), depth=state, diameter=state)
    torch.save(obj, path)
    return path, pair, obj


def test_centred_measurement_and_symmetry():
    sampler = RimSampler(CPU)
    generator = torch.Generator().manual_seed(1299)
    images = torch.rand(5, 3, 64, 64, generator=generator)
    images[:, 2] = -0.25
    mask = torch.rand(5, 16, 16, generator=generator) * 4
    mask[4] = -100
    mask[4, 0, 0] = 100
    d = torch.tensor([100., 140., 5., 220., 64.])
    sigma = torch.tensor([6., 6.01, 1., 2., 1.])
    features, used = sampler(images, d, sigma, mask)
    assert len(FEATURES) == len(set(FEATURES)) == 128
    assert features.shape == (5, 128) and torch.isfinite(features).all()
    assert used.tolist() == [True, False, False, True, False]
    torch.testing.assert_close(features[:, FEATURES.index("mean_imag_0")], torch.full_like(d, -0.25))
    torch.testing.assert_close(features[:, FEATURES.index("std_imag_-3.5")], torch.zeros_like(d))
    for op in (lambda a: a.flip(-1), lambda a: a.transpose(-1, -2)):
        transformed, use = sampler(op(images), d, sigma, op(mask))
        torch.testing.assert_close(features, transformed, atol=3e-4, rtol=1e-5)
        assert torch.equal(use, used)
    with pytest.raises(ValueError, match="aligned"):
        sampler(images, d, sigma, mask[:-1])


def test_final_rows_honor_eligibility_fallback_and_depth_boundaries():
    rows = pd.DataFrame(dict(
        z_um=[0., 102300., 500., 500.], final_diameter_um=101.,
        diameter_fallback_to_contrast_area=[0, 0, 0, 1], frame_z_um=31., frame_diameter_um=50.,
    ), index=[47, 20, 9, 81])
    original = rows.copy()
    delta = np.array([[-19., 2.5, 1], [22., -1.25, 1], [70., 2., 0], [80., 1., 1]], dtype=np.float32)
    append_rim_estimates(rows, delta, 80200.)
    pd.testing.assert_frame_equal(original, rows[original.columns], check_exact=True)
    np.testing.assert_array_equal(rows.rim_applied, [True, True, False, False])
    np.testing.assert_array_equal(rows.rim_z_um, rows.z_um)
    np.testing.assert_array_equal(rows.rim_depth_um, rows.z_um + 80200.)
    np.testing.assert_array_equal(rows.rim_diameter_um, [103.5, 99.75, 101., 101.])
    with pytest.raises(ValueError, match="already present"):
        append_rim_estimates(rows, delta, 80200.)
    for column, bad in [(0, np.nan), (0, 100.01), (1, -2.51), (2, 2)]:
        values = delta.copy()
        values[1, column] = bad
        with pytest.raises(ValueError, match="measurements"):
            append_rim_estimates(original.copy(), values, 80200.)
    empty = original.iloc[:0].copy()
    append_rim_estimates(empty, delta[:0], 80200.)
    assert tuple(empty.columns[-4:]) == OUTPUTS


def test_rim_checkpoint_and_separate_targets(tmp_path):
    path, pair, obj = checkpoint(tmp_path)
    net = RimCorrection(path, pair, CPU)
    assert net.depth is net.diameter
    state = {**obj["diameter"], "net.6.bias": torch.tensor([-0.7, 0.2])}
    torch.save(obj | {"diameter": state}, path)
    net = RimCorrection(path, pair, CPU)
    assert net.depth is not net.diameter
    out = net.predict(torch.zeros(3, 3, 64, 64), torch.full((3,), 100.), torch.ones(3), torch.zeros(3, 16, 16))
    np.testing.assert_allclose(out[:, 0], 100 * np.tanh(1.0), atol=1e-5)
    np.testing.assert_allclose(out[:, 1], 2.5 * np.tanh(0.2), atol=1e-5)
    np.testing.assert_array_equal(out[:, 2], 1.)
    for k, v in [("format", "old"), ("columns", []), ("comparison_sha256", "b" * 64), ("diameter", {})]:
        torch.save(obj | {k: v}, path)
        with pytest.raises(ValueError):
            RimCorrection(path, pair, CPU)
    for name, bad in [("sd", 0.), ("limits", 50.), ("mu", np.nan)]:
        corrupted = state | {name: torch.full_like(state[name], bad)}
        torch.save(obj | {"depth": corrupted}, path)
        with pytest.raises(ValueError, match="rim correction"):
            RimCorrection(path, pair, CPU)


@pytest.mark.parametrize("centres", [False, True])
def test_single_phase_pass_preserves_diameter_and_moments(tmp_path, monkeypatch, centres):
    path, pair, _ = checkpoint(tmp_path)
    rim = RimCorrection(path, pair, CPU)
    crops = torch.rand(3, 3, 64, 64)
    model = PhaseAreaDiameterNet().eval()
    norm = {"log_diam_mean": math.log(160.), "log_diam_std": 1.}
    old = np.empty((len(crops), 3), dtype=np.float32) if centres else None
    new = np.empty_like(old) if centres else None
    baseline = predict_diameter_batch(model, crops, norm, 1.25, phase_moments=old)
    original = model.measurement
    calls = []

    def observe(x):
        calls.append(x)
        return original(x)

    monkeypatch.setattr(model, "measurement", observe)
    output = np.full((len(crops), 3), np.nan, dtype=np.float32)
    values = predict_diameter_batch(model, crops, norm, 1.25, phase_moments=new, rim_model=rim, rim_output=output)
    assert len(calls) == 1 and np.isfinite(output).all()
    for x, y in zip(baseline, values, strict=True):
        np.testing.assert_array_equal(x, y)
    if centres:
        np.testing.assert_array_equal(new, old)
    for opts in (dict(rim_model=rim), dict(rim_output=output), dict(rim_model=rim, rim_output=output[:, :2])):
        with pytest.raises(ValueError, match="Rim correction"):
            predict_diameter_batch(model, crops, norm, 1.25, **opts)


def test_optional_rim_command_and_parent_guards(tmp_path):
    data = PipelineConfig.preset("radial-area").to_dict()
    r = data["reconstruction"]
    assert r["rim_correction"] is None
    r.update(depth_scorer="complex", slice_step=16, complex_max_candidates=13, axial_correction=__file__)
    data["runtime"].update(complex_field_cache_mib=1024, device="cpu", yolo_device="cpu")
    data["models"].update(yolo=__file__, depth_primary=__file__, diameter=__file__)
    r.update(rim_correction=True)
    with pytest.raises(ValueError, match="path or null"):
        PipelineConfig.from_mapping(data)
    path = tmp_path / "rim.pt"
    r.update(rim_correction=str(path))
    for change in ({}, dict(focus_comparison=__file__, slice_start=2), dict(slice_start=1, slice_end=512)):
        r.update(change)
        with pytest.raises(ValueError, match="Rim correction"):
            PipelineConfig.from_mapping(data)
    r.update(slice_end=0)
    cfg = PipelineConfig.from_mapping(data)
    with pytest.raises(ValueError, match="Rim correction"):
        cfg.with_runtime(diameter_model_backend="tensorrt")
    pipeline = HoloD3Pipeline(cfg)
    kw = dict(acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing rim correction"):
        pipeline.build_command(**kw)
    path.touch()
    cmd = pipeline.build_command(**kw)
    assert cmd[cmd.index("--rim-correction") + 1] == str(path)
    assert "--frame-correction" not in cmd and "--phase-centroids" not in cmd
    args = ["--acquisition-config", "demo.yaml", "--run-dir", "run", "--rim-correction", str(path)]
    with pytest.raises(SystemExit):
        parse_args(args)
    args.extend(["--final-output", "out.csv"])
    assert parse_args(args).rim_correction == path
    with pytest.raises(SystemExit):
        parse_args([*args, "--slices", "20"])


def test_two_rim_networks_share_one_measurement_and_average_bounded_outputs(tmp_path, monkeypatch):
    path, pair, obj = checkpoint(tmp_path)
    first = obj["depth"]
    second = {**first, "net.6.bias": torch.tensor([-0.1, 0.6])}
    payload = dict(
        format=ENSEMBLE_FORMAT, comparison_sha256=sha256_file(pair), columns=list(FEATURES), members=[first, second],
    )
    torch.save(payload, path)
    before = torch.random.get_rng_state()
    model = RimCorrection(path, pair, CPU)
    assert torch.equal(before, torch.random.get_rng_state())
    assert isinstance(model.depth, RimEnsemble) and model.depth is model.diameter
    seen = []
    measure = model.sampler

    def sample(*args):
        seen.append(measure(*args))
        return seen[-1]

    monkeypatch.setattr(model, "sampler", sample)
    out = model.predict(torch.zeros(3, 3, 64, 64), torch.full((3,), 100.), torch.tensor([1., 6., 7.]), torch.zeros(3, 16, 16))
    assert len(seen) == 1
    expected = (first["net.6.bias"].tanh() + second["net.6.bias"].tanh()) * first["limits"] * 0.5
    np.testing.assert_allclose(out[:, :2], expected.expand(3, 2).numpy(), rtol=1e-6)
    np.testing.assert_array_equal(out[:, 2], [1, 1, 0])
    for bad in [[], [first], [first, second, first], [first, {}], [first, second | {"sd": first["sd"] * 2}]]:
        torch.save(payload | {"members": bad}, path)
        with pytest.raises(ValueError, match="rim correction|normalization"):
            RimCorrection(path, pair, CPU)
    for fields in [{"comparison_sha256": "a" * 64}, {"columns": []}, {"depth": first}]:
        torch.save(payload | fields, path)
        with pytest.raises(ValueError):
            RimCorrection(path, pair, CPU)


def test_cosine_rim_keeps_mask_and_separates_all_six_radial_curves(tmp_path):
    from src.diam.rim import DCT_FORMAT, RIM_START, RimCosineEnsemble, cosine_basis

    path, pair, obj = checkpoint(tmp_path)
    a = obj["depth"]
    b = {**a, "net.6.bias": torch.tensor([-0.4, 0.8])}
    payload = dict(
        format=DCT_FORMAT, comparison_sha256=sha256_file(pair), columns=list(FEATURES),
        members=[a, a], cosine_members=[b, b],
    )
    torch.save(payload, path)
    model = RimCorrection(path, pair, CPU)
    assert isinstance(model.depth, RimCosineEnsemble) and model.depth is model.diameter
    x = torch.arange(3 * len(FEATURES), dtype=torch.float32).reshape(3, -1) / 119
    y = model.depth.transform(x)
    assert RIM_START == 26 and y.shape == x.shape
    torch.testing.assert_close(y[:, :26], x[:, :26], atol=0, rtol=0)
    basis = torch.from_numpy(cosine_basis())
    torch.testing.assert_close(basis.T @ basis, torch.eye(17), atol=3e-7, rtol=1e-6)
    for i in range(6):
        sl = slice(26 + 17 * i, 43 + 17 * i)
        torch.testing.assert_close(y[:, sl] @ basis.T, x[:, sl], atol=2e-6, rtol=1e-6)
    constant = model.depth.transform(torch.ones_like(x))[:, 26:].reshape(3, 6, 17)
    torch.testing.assert_close(constant[:, :, 0], torch.full((3, 6), math.sqrt(17)))
    torch.testing.assert_close(constant[:, :, 1:], torch.zeros(3, 6, 16), atol=5e-7, rtol=0)
    expected = (a["net.6.bias"].tanh() + b["net.6.bias"].tanh()) * a["limits"] * 0.5
    torch.testing.assert_close(model.depth(x), expected.expand(3, 2))

    shifted = {**a, "mu": a["mu"] + 1}
    for wrong in [
        {"members": [a]}, {"cosine_members": [b]}, {"cosine_members": [shifted, shifted]},
        {"cosine_members": [a, {}]}, {"format": ENSEMBLE_FORMAT}, {"diameter": a},
    ]:
        torch.save(payload | wrong, path)
        with pytest.raises(ValueError):
            RimCorrection(path, pair, CPU)


def test_angular_coefficients_preserve_quarter_turns_and_grid_sign():
    sampler = RimSampler(CPU, shape=True)
    angle = torch.arange(64) * (2 * torch.pi / 64)
    wave = (angle.sin() * 3 + angle.cos() * 4 + (2 * angle).sin() * 2 - (4 * angle).cos() * 5).expand(4, 3, 17, 64)
    for rays in [wave, wave.roll(16, -1), wave.flip(-1).roll(1, -1)]:
        c = sampler.angular_curves(rays, rays.mean(3))
        assert c.shape == (4, 9, 17)
        for curve, value in zip(c.chunk(3, dim=1), (5., 2., -5.), strict=True):
            torch.testing.assert_close(curve, torch.full_like(curve, value), atol=3e-6, rtol=1e-6)
    rotated = wave.roll(8, -1)
    torch.testing.assert_close(sampler.angular_curves(rotated, rotated.mean(3))[:, 6:], torch.full((4, 3, 17), 5.))
    with pytest.raises(ValueError, match="enabled"):
        RimSampler(CPU).angular_curves(wave, wave.mean(3))


def test_shape_ensemble_samples_once_and_checks_columns(tmp_path, monkeypatch):
    from src.diam.rim import SHAPE_FEATURES, SHAPE_FORMAT, RimShapeEnsemble

    path, pair, obj = checkpoint(tmp_path)
    original = obj["depth"]
    shape = RimNet(shape=True).state_dict()
    shape["net.6.bias"] = torch.tensor([-0.15, 0.72])
    data = dict(
        format=SHAPE_FORMAT, columns=list(SHAPE_FEATURES), comparison_sha256=sha256_file(pair),
        members=[original, original], shape_members=[shape, shape],
    )
    torch.save(data, path)
    model = RimCorrection(path, pair, CPU)
    assert model.depth is model.diameter and isinstance(model.depth, RimShapeEnsemble)
    assert len(SHAPE_FEATURES) == len(set(SHAPE_FEATURES)) == 281 and SHAPE_FEATURES[:128] == FEATURES
    inputs = (torch.randn(5, 3, 64, 64), torch.full((5,), 80.), torch.tensor([1., 6., 7., 5., 2.]), torch.zeros(5, 16, 16))
    old, eligible = RimSampler(CPU)(*inputs)
    values, new_eligible = model.sampler(*inputs)
    torch.testing.assert_close(old, values[:, :128], atol=0, rtol=0)
    torch.testing.assert_close(eligible, new_eligible)
    transformed = model.depth.transform(values)
    torch.testing.assert_close(values[:, :26], transformed[:, :26], atol=0, rtol=0)
    recovered = transformed[:, 26:].reshape(-1, 15, 17) @ model.depth.basis.T
    torch.testing.assert_close(recovered.flatten(1), values[:, 26:], atol=2e-6, rtol=1e-6)
    calls = []
    sample = model.sampler

    def observed(*args):
        calls.append(1)
        return sample(*args)

    monkeypatch.setattr(model, "sampler", observed)
    out = model.predict(*inputs)
    assert calls == [1]
    expected = (original["net.6.bias"].tanh() + shape["net.6.bias"].tanh()) * original["limits"] * 0.5
    np.testing.assert_allclose(out[:, :2], expected.expand(5, 2).numpy(), rtol=1.e-6)
    np.testing.assert_array_equal(out[:, 2], eligible.numpy())
    modified = shape | {"mu": shape["mu"] + 1}
    for bad in [
        {"shape_members": [original, original]}, {"shape_members": [modified, modified]},
        {"columns": list(FEATURES)}, {"columns": list(reversed(SHAPE_FEATURES))}, {"cosine_members": []},
        {"comparison_sha256": "0" * 64}, {"shape_members": []},
    ]:
        torch.save(data | bad, path)
        with pytest.raises(ValueError):
            RimCorrection(path, pair, CPU)
