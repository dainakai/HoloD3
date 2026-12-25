"""Reconstruct every requested depth once and leave the default projection unchanged."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from holod3.acquisition import AcquisitionConfig
from holod3.minip_coset import HALF_BAND, coset_capacity, coset_coefficients, coset_plan
from holod3.minip_interpolation import (
    RING,
    TAPS,
    buffer_capacity,
    check_sampling,
    interpolation_weights,
    projection_steps,
)
from holod3.reconstruction import (
    WavefrontCache,
    build_propagation_setup,
    minimum_intensity_projection,
    prepare_minip_images,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def acquisition(tmp_path):
    for i, folder in enumerate(("primary", "secondary")):
        directory = tmp_path / folder
        directory.mkdir(exist_ok=True)
        for frame in (0, 1):
            a = np.random.default_rng(42 + i * 2 + frame).integers(80, 150, size=(24, 24), dtype=np.uint8)
            assert cv2.imwrite(str(directory / f"{frame}.png"), a)
    return AcquisitionConfig.from_mapping(
        {
            "schema_version": 1, "name": "tiny-pair", "description": "MinIP fixture",
            "mode": "dual_phase_retrieval",
            "frames": {"primary_holograms": "primary", "secondary_holograms": "secondary"},
            "optics": {
                "wavelength_um": 0.6328, "pixel_pitch_um": 10., "image_size_px": 24,
                "reconstruction_start_um": 80200., "slice_spacing_um": 100.,
                "slice_count": 261, "phase_retrieval_distance_um": 33050.,
            },
            "reconstruction": {"phase_retrieval_iterations": 2, "fft_padding_side": 32, "minip_slice_step": 2},
        },
        source_path=tmp_path / "acquisition.yaml",
    )


@pytest.mark.parametrize("capacity", [64, 128, 256])
@pytest.mark.parametrize("count", [1, 2, 61, 62, 63, 64, 65, 127, 128, 129, 130, 191, 192, 193, 255, 256, 257, 511, 512, 513, 2049])
def test_all_windows_use_available_anchors_once(count, capacity):
    positions = []
    ring = [None] * capacity
    plane = 0
    schedule = projection_steps(count, capacity)
    assert [s.advance for s in schedule] == [s.advance for s in projection_steps(count)]
    for slot, advance, start, windows in schedule:
        assert 0 <= plane < count
        assert advance in (1, 2) if plane < count - 1 else advance == 0
        positions.append(plane)
        if slot >= 0:
            assert 0 <= slot < capacity
            ring[slot] = plane
        for window in range(start, start + windows):
            samples = [ring[(window + j) % capacity] for j in range(TAPS)]
            assert samples == list(range(2 * window, 2 * (window + TAPS), 2))
            positions.append(2 * window + TAPS - 1)
        plane += advance
    assert sorted(positions) == list(range(count))
    assert len(schedule) == count - max(0, (count + 1) // 2 - TAPS + 1)
    if count == 512:
        assert len(schedule) == 287
        assert sum(s.windows > 0 for s in schedule) == {64: 7, 128: 3, 256: 1}[capacity]


def test_interpolation_capacity_obeys_budget_and_available_memory():
    mib = 1024**2
    assert buffer_capacity(512, 1024, 0, 4096 * mib) == 64
    assert buffer_capacity(512, 1024, 1023, 4096 * mib) == 64
    assert buffer_capacity(512, 1024, 1024, 4096 * mib) == 128
    assert buffer_capacity(512, 1024, 2048, 2048 * mib) == 256
    assert buffer_capacity(512, 1024, 2048, 2048 * mib - 1) == 128
    assert buffer_capacity(512, 1024, 2048, 1024 * mib - 1) == 64
    assert buffer_capacity(1024, 1024, 4096, 4096 * mib) == 256
    assert buffer_capacity(131, 1024, 2048, 4096 * mib) == 64
    assert buffer_capacity(255, 1024, 2048, 4096 * mib) == 128
    assert buffer_capacity(512, 512, 512, 4096 * mib) == 256
    with pytest.raises(ValueError, match="budget"):
        buffer_capacity(512, 1024, 511, 4096 * mib)
    with pytest.raises(ValueError, match="memory"):
        buffer_capacity(512, 1024, 2048, 512 * mib - 1)
    with pytest.raises(ValueError, match="capacity"):
        projection_steps(512, TAPS - 1)


def test_coefficients_recover_plane_waves_across_full_band(tmp_path):
    cfg = acquisition(tmp_path)
    setup = build_propagation_setup(cfg, torch.device("cpu"))
    step = setup.slice_transfer**2
    h = interpolation_weights(step)
    phase = np.angle(step.numpy().astype("complex128")).ravel()
    y = h @ np.exp(1j * np.outer(np.arange(1 - TAPS, TAPS, 2), phase))
    np.testing.assert_allclose(y, 1, rtol=0, atol=2e-7)
    step[3, 4] = -step[0, 0]
    with pytest.raises(ValueError, match="outside"):
        interpolation_weights(step)
    with pytest.raises(ValueError, match="bandwidth"):
        interpolation_weights(torch.ones_like(step))
    with pytest.raises(ValueError, match="amplitude"):
        interpolation_weights(torch.zeros_like(step))


def test_nonuniform_windows_cover_all_depths_with_bounded_error():
    plan = coset_plan()
    assert len(plan.steps) == 231
    assert [s.slot for s in plan.steps] == list(range(231))
    advances = [s.advance for s in plan.steps]
    assert set(advances[:-1]) == {1, 2, 3} and advances[-1] == 0
    anchors = np.cumsum([0] + advances[:-1])
    assert anchors[-1] == 511 and not any(s.windows for s in plan.steps[:-1])
    assert len(plan.ptr) == 231 - 56 + 2
    assert plan.ptr[0] == 0 and plan.ptr[-1] == len(plan.rows) == plan.steps[-1].windows == 281
    assert plan.weights.size * 8 + (len(plan.ptr) + len(plan.rows)) * 4 <= 64000
    missing = np.setdiff1d(np.arange(512), anchors)
    for start, (lo, hi) in enumerate(zip(plan.ptr[:-1], plan.ptr[1:], strict=True)):
        assert lo <= hi
        for j in range(lo, hi):
            offsets = plan.offsets[plan.rows[j]]
            np.testing.assert_array_equal(offsets + missing[j], anchors[start:start + 56])
            assert offsets[0] < 0 < offsets[-1]
    radius = int(abs(plan.offsets).max())
    phase = np.linspace(0, HALF_BAND, 4097)
    table = np.exp(1j * np.outer(np.arange(-radius, radius + 1), phase))
    for offsets, coeff in zip(plan.offsets, plan.weights, strict=True):
        response = np.einsum("i,ij->j", coeff, table[offsets + radius])
        assert np.abs(response - 1).max() < 1e-7 and abs(coeff).sum() < 3.5


def full_grid(tmp_path):
    cfg = acquisition(tmp_path)
    return replace(
        cfg, optics=replace(cfg.optics, image_size_px=1024, slice_count=1024),
        reconstruction=replace(cfg.reconstruction, fft_padding_side=1536),
    )


def single_gabor(cfg):
    return replace(
        cfg, mode="single_gabor", frames=replace(cfg.frames, secondary_holograms=None),
        optics=replace(cfg.optics, phase_retrieval_distance_um=None),
        reconstruction=replace(cfg.reconstruction, phase_retrieval_iterations=0),
    )


def test_nonuniform_guards_and_carrier(tmp_path):
    cfg = full_grid(tmp_path)
    required = 1848 * 1024**2
    assert coset_capacity(cfg, 1848, required) == 231
    for budget in (0, 1847, True):
        with pytest.raises(ValueError, match="budget"):
            coset_capacity(cfg, budget, required)
    with pytest.raises(ValueError, match="memory"):
        coset_capacity(cfg, 2048, required - 1)
    for other in (
        replace(cfg, optics=replace(cfg.optics, slice_count=1023)),
        replace(cfg, optics=replace(cfg.optics, image_size_px=1000)),
        replace(cfg, reconstruction=replace(cfg.reconstruction, fft_padding_side=1024)),
    ):
        with pytest.raises(ValueError, match="56-tap"):
            coset_capacity(other, 2048, required)
    step = torch.exp(1j * torch.tensor([[1.6, 1.7], [2.1, 3.59]]))
    plan = coset_plan()
    weights = coset_coefficients(step)
    assert weights.shape == plan.offsets.shape and weights.dtype == np.complex64
    for phase in np.angle(step.numpy().astype("complex128")).flat:
        response = (weights * np.exp(1j * plan.offsets * phase)).sum(axis=1)
        np.testing.assert_allclose(response, 1, rtol=0, atol=3e-7)
    step[1, 1] = torch.exp(torch.tensor(3.597j))
    with pytest.raises(ValueError, match="bandwidth"):
        coset_coefficients(step)


@needs_gpu
@pytest.mark.parametrize("gabor", [False, True])
@torch.inference_mode()
def test_cuda_nonuniform_schedule_matches_direct_on_supported_grid(tmp_path, gabor):
    from src.common.cuda_minip_interpolation import CudaMinIPInterpolator
    from src.common.cuda_minip_kernels import CudaMinIPUpdater

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    if torch.cuda.mem_get_info(device)[0] < 3 * 1024**3:
        pytest.skip("Requires 1848 MiB of workspace plus FFT scratch space")
    cfg = full_grid(tmp_path)
    if gabor:
        cfg = single_gabor(cfg)
    setup = build_propagation_setup(cfg, device)
    wave = torch.randn((1024, 1024), generator=torch.Generator().manual_seed(991), dtype=torch.complex64).to(device)
    if gabor:
        wave = wave.abs().to(torch.complex64)
    updater = CudaMinIPUpdater.build(device.index)
    engine = CudaMinIPInterpolator(cfg, setup, wave, updater, budget_mib=2048, taps=56)
    assert engine.buffer_bytes == 1848 * 1024**2 and len(engine.steps) == 231
    expected = minimum_intensity_projection(wave, setup, slice_step=2, backend="cuda", fuse_normalization=True)
    actual = engine.project(wave)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert torch.equal(engine.project(wave), actual)


def test_sampling_guard(tmp_path):
    config = acquisition(tmp_path)
    assert check_sampling(config) == 131
    assert check_sampling(single_gabor(config)) == 131
    for change in [
        dict(mode="single_gabor"),
        dict(optics=replace(config.optics, wavelength_um=0.62)),
        dict(optics=replace(config.optics, pixel_pitch_um=12)),
        dict(optics=replace(config.optics, slice_spacing_um=200)),
        dict(optics=replace(config.optics, slice_count=124)),
        dict(reconstruction=replace(config.reconstruction, minip_slice_step=1)),
        dict(reconstruction=replace(config.reconstruction, fft_padding_side=33)),
    ]:
        with pytest.raises(ValueError):
            check_sampling(replace(config, **change))


def test_cpu_fallback_and_precomputed_bypass(tmp_path, monkeypatch):
    config = acquisition(tmp_path)
    frames = config.frame_records()
    default = prepare_minip_images(config, frames, tmp_path / "direct", device="cpu")
    assert default["interpolation_requested"] is False and default["projection_method"] == "direct"
    assert default["interpolation_buffer_fields"] == 0
    with pytest.raises(ValueError, match="non-negative integer"):
        prepare_minip_images(config, frames, tmp_path / "bad", minip_interpolation_mib=True)
    with pytest.warns(RuntimeWarning, match="requires CUDA") as warnings:
        summary = prepare_minip_images(config, frames, tmp_path / "fallback", device="cpu", interpolate_minip=True)
    assert len(warnings) == 1
    assert summary["projection_method"] == "direct" and summary["interpolation_fallback"]
    assert summary["inverse_ffts_per_frame"] == 131 and summary["interpolated_planes_per_frame"] == 0
    assert summary["interpolation_buffer_bytes"] == 0
    for rec in frames:
        name = rec.stem + ".png"
        assert (tmp_path / "direct" / name).read_bytes() == (tmp_path / "fallback" / name).read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Supplied MinIP must bypass interpolation")

    monkeypatch.setattr("holod3.reconstruction._build_minip_interpolator", forbidden)
    supplied = replace(config, frames=replace(config.frames, minip="primary"))
    record = prepare_minip_images(
        supplied, supplied.frame_records(), tmp_path / "provided", device="cpu",
        interpolate_minip=True, minip_interpolation_mib=2048, minip_interpolation_taps=56,
    )
    assert record["projection_method"] == "provided" and record["interpolation_fallback"] is None
    assert record["interpolation_buffer_fields"] == 0
    assert record["reconstructed_frames"] == record["inverse_ffts_per_frame"] == 0
    with pytest.raises(ValueError, match="boolean"):
        prepare_minip_images(config, frames, tmp_path / "invalid", device="cpu", interpolate_minip="false")


@needs_gpu
@torch.inference_mode()
def test_cuda_interpolation_matches_direct_with_clipping_and_multiple_windows(tmp_path):
    from src.common.cuda_minip_interpolation import CudaMinIPInterpolator
    from src.common.cuda_minip_kernels import CudaMinIPUpdater

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    config = acquisition(tmp_path)
    config = replace(config, optics=replace(config.optics, slice_count=1024, image_size_px=23))
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        setup = build_propagation_setup(config, device)
        wave = torch.randn(23, 23, generator=torch.Generator().manual_seed(319), dtype=torch.complex64).to(device)
        updater = CudaMinIPUpdater.build(device.index)
        engine = CudaMinIPInterpolator(config, setup, wave, updater)
        assert len(engine.steps) == 287
        for field in (wave, wave * 0, wave * 0.2j, torch.ones_like(wave) * 3, wave):
            target = minimum_intensity_projection(field, setup, slice_step=2, backend="cuda", fuse_normalization=True)
            actual = engine.project(field)
            torch.testing.assert_close(actual, target, rtol=2e-5, atol=2e-6)
            assert (actual >= 0).all() and (actual <= 1).all()
        with pytest.raises(ValueError, match="wavefront"):
            engine.project(wave[:10])
        with pytest.raises(ValueError, match="memory"):
            CudaMinIPInterpolator(config, setup, wave, updater, reserve_bytes=2**60)


@needs_gpu
@torch.inference_mode()
def test_cuda_multiple_capacities_share_coefficients_and_preserve_bits(tmp_path, monkeypatch):
    from src.common.cuda_minip_interpolation import CudaMinIPInterpolator
    from src.common.cuda_minip_kernels import CudaMinIPUpdater

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    cfg = acquisition(tmp_path)
    cfg = replace(cfg, optics=replace(cfg.optics, slice_count=2051))
    setup = build_propagation_setup(cfg, device)
    updater = CudaMinIPUpdater.build(device.index)
    wave = torch.randn((24, 24), generator=torch.Generator().manual_seed(44), dtype=torch.complex64).to(device)
    engines = [
        CudaMinIPInterpolator(cfg, setup, wave, updater, budget_mib=budget) for budget in (0, 1, 2)
    ]
    assert [e.capacity for e in engines] == [64, 128, 256]
    for e in engines:
        assert e.buffer_bytes == e.capacity * wave.nbytes
    for field in (wave, wave * 0.25j):
        expected = engines[0].project(field)
        for e in reversed(engines[1:]):
            assert torch.equal(e.project(field).view(torch.int32), expected.view(torch.int32))

    free = 10 * setup.initial_transfer.nbytes + 256 * wave.nbytes
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free, free))
    constrained = CudaMinIPInterpolator(cfg, setup, wave, updater, reserve_bytes=wave.nbytes, budget_mib=2)
    assert constrained.capacity == 128


@needs_gpu
@torch.inference_mode()
def test_cuda_output_counts_cache_and_optical_fallback(tmp_path):
    config = acquisition(tmp_path)
    frames = config.frame_records()
    cache = WavefrontCache(config, 1)
    summary = prepare_minip_images(
        config, frames, tmp_path / "output", device="cuda:0", io_workers=2, interpolate_minip=True, wavefront_cache=cache,
    )
    assert summary["projection_method"] == "interpolated_32" and summary["interpolation_fallback"] is None
    assert summary["inverse_ffts_per_frame"] == 96 and summary["interpolated_planes_per_frame"] == 35
    assert summary["reconstructed_frames"] == 2 and summary["interpolation_buffer_bytes"] == RING * 24 * 24 * 8
    assert summary["interpolation_buffer_fields"] == RING
    assert len(cache.consume(config, torch.device("cuda:0"))) == 2
    other = replace(config, reconstruction=replace(config.reconstruction, minip_slice_step=3))
    with pytest.warns(RuntimeWarning, match="requires step 2"):
        result = prepare_minip_images(other, frames[:1], tmp_path / "other", device="cuda:0", interpolate_minip=True)
    assert result["projection_method"] == "direct" and result["inverse_ffts_per_frame"] == 87
    with pytest.warns(RuntimeWarning, match="56-tap"):
        result = prepare_minip_images(
            config, frames, tmp_path / "unsupported", device="cuda:0",
            interpolate_minip=True, minip_interpolation_taps=56, minip_interpolation_mib=2048,
        )
    assert result["projection_method"] == "direct" and result["inverse_ffts_per_frame"] == 131



@pytest.mark.parametrize("taps", [32, 56])
def test_complete_history_is_loaded_once_when_reducing_stored_fields(taps):
    capacity = 256 if taps == 32 else 231
    steps = projection_steps(512, capacity) if taps == 32 else coset_plan().steps
    stored = []
    loaded = []
    for step in steps:
        if step.slot >= 0:
            stored.append(step.slot)
        if step.windows:
            assert step.first_window == 0
            windows = step.windows if taps == 32 else len(coset_plan().ptr) - 1
            loaded.extend(stored[:windows + taps - 1])
    assert stored == loaded == list(range(capacity))
    assert len(steps) + sum(step.windows for step in steps) == 512
    if taps == 32:
        assert steps[-2].windows == 225 and steps[-1].slot < 0
    else:
        assert steps[-1].windows == 281


@needs_gpu
@torch.inference_mode()
@pytest.mark.parametrize("taps", [32, 56])
def test_complete_history_minimum_matches_immediate_reduction_bitwise(tmp_path, taps):
    from copy import copy

    from src.common.cuda_minip_interpolation import CudaMinIPInterpolator, _kernels
    from src.common.cuda_minip_kernels import CudaMinIPUpdater

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    if taps == 56 and torch.cuda.mem_get_info(device)[0] < 3 * 1024**3:
        pytest.skip("Requires 1848 MiB of workspace plus FFT scratch space")
    cfg = full_grid(tmp_path) if taps == 56 else acquisition(tmp_path)
    if taps == 32:
        cfg = replace(cfg, optics=replace(cfg.optics, slice_count=1024))
    setup = build_propagation_setup(cfg, device)
    size = cfg.optics.image_size_px
    wave = torch.randn((size, size), generator=torch.Generator().manual_seed(216), dtype=torch.complex64).to(device)
    source_stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        torch.cuda.current_stream(device).wait_stream(source_stream)
        updater = CudaMinIPUpdater.build(device.index)
        trial = CudaMinIPInterpolator(cfg, setup, wave, updater, budget_mib=2048, taps=taps)
        reference = copy(trial)
        step = setup.slice_transfer**2
        weights = interpolation_weights(step) if taps == 32 else coset_coefficients(step).ravel()
        reference.module, reference.record, reference.interpolate = _kernels(
            device.index, tuple(weights.tolist()), trial.capacity, defer_power=False,
        )
        assert trial.capacity == (256 if taps == 32 else 231)
        assert trial.module != reference.module
        for image in (wave, wave * 0j, wave * 0.125j):
            expected = reference.project(image)
            trial.data.fill_(complex(float("nan"), 0))
            actual = trial.project(image)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
