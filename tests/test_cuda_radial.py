"""Check the GPU reductions independently of the trained ranker and the detector."""

from __future__ import annotations

import pytest
import torch

from holod3.reconstruction import PropagationSetup
from src.depth.radial import RadialProfiles
from src.detection.local_focus import LocalFocus

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def kernels():
    from src.common.cuda_radial import CudaRadialReductions

    return CudaRadialReductions(torch.device("cuda", torch.cuda.device_count() - 1))


@torch.inference_mode()
@pytest.mark.parametrize("side,size", [(128, 128), (160, 93), (48, 17)])
def test_fused_profiles_include_mean_padding_clipping_and_empty_rois(kernels, side: int, size: int) -> None:
    from src.common.cuda_roi_kernels import CudaRoiAbs2Cropper

    device = kernels.device
    offset = (side - size) // 2
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        x = torch.tensor([-64, -63, -33, 0, 4, 19, size - 64, size - 1, size], dtype=torch.int32, device=device)
        y = torch.tensor([0, -63, 0, -12, 2, 12, size - 64, size - 1, size], dtype=torch.int32, device=device)
        field = torch.randn(side, side, generator=torch.Generator().manual_seed(229), dtype=torch.complex64).to(device)
        crops = torch.empty(len(x), 64, 64, device=device)
        actual = torch.empty(len(x), 64, device=device)
        cropper = CudaRoiAbs2Cropper.build(device)
        cropper.crop_abs2_meanpad(field, x, y, crops, size, offset)
        kernels.profiles(field, x, y, size, offset, actual)
        # The nearly constant border crops lose precision in E[x²] - E[x]².
        expected = RadialProfiles(torch.device("cpu")).extract(crops.cpu())
        for index, (a, b) in enumerate(zip(actual.cpu().chunk(4, 1), expected.chunk(4, 1), strict=True)):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1.5e-3 if index == 1 else 4e-6)
        assert actual[-1].count_nonzero().item() == 0
        kernels.profiles(field, x[:0], y[:0], size, offset, actual[:0])


@torch.inference_mode()
def test_fused_local_sharpness_respects_masks_stream_and_endpoints(kernels) -> None:
    device = kernels.device
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        transfer = torch.ones(1, device=device, dtype=torch.complex64)
        setup = PropagationSetup(128, 160, 45, 10.0, 100.0, None, None, transfer, transfer, None)
        local = LocalFocus(setup, 0.6328, 10.0, 1)
        coords = torch.tensor([-64, -17, 0, 7, 30, 71, 114, 125], device=device)
        local.begin_frame(coords, coords)
        local.best_radius = torch.arange(2, 18, 2, dtype=torch.float32, device=device)
        local.raw_score.zero_()
        g = torch.Generator(device=device).manual_seed(952)
        local.best_field.normal_(generator=g)
        waves = torch.randn(8, 17, 96, 96, generator=g, device=device, dtype=torch.complex64)
        scores = local.gradient_scores(waves, local.valid, local.best_radius)
        actual = kernels.sharpness(waves, local.valid, local.best_radius)
        torch.testing.assert_close(actual, scores, rtol=1e-5, atol=1e-6)
        assert torch.all(actual[0] == 0)
        z = torch.tensor([1, 45, 17, 29, 44, 18, 2, 3], device=device)
        expected, _ = local.refine(z, 1, 45)
        result, _ = local.refine(z, 1, 45, reduction=kernels.sharpness)
        assert result.min() >= 1 and result.max() <= 45
        torch.testing.assert_close(result, expected, rtol=0, atol=2e-4)


def test_fused_reductions_reject_invalid_buffers_before_launch(kernels) -> None:
    device = kernels.device
    field = torch.ones(96, 96, device=device, dtype=torch.complex64)
    x = torch.zeros(2, device=device, dtype=torch.int32)
    out = torch.zeros(2, 64, device=device)
    with pytest.raises(ValueError, match="device"):
        kernels.profiles(field, x.cpu(), x, 64, 16, out)
    with pytest.raises(ValueError, match="contiguous"):
        kernels.profiles(field.T, x, x, 64, 16, out)
    with pytest.raises(ValueError, match="outside"):
        kernels.profiles(field, x, x, 64, 40, out)
    with pytest.raises(ValueError, match="int32"):
        kernels.profiles(field, x.long(), x.long(), 64, 16, out)
    with pytest.raises(ValueError, match="output"):
        kernels.profiles(field, x, x, 64, 16, out[:1])
    with pytest.raises(ValueError, match="mask"):
        kernels.sharpness(field[None, None], x, out[0, :1])


@pytest.mark.parametrize("head", ["spatial", "axial", "phase"])
@torch.inference_mode()
def test_cnn_inputs_match_torch_bits_and_layout_at_corners_and_on_a_side_stream(kernels, head: str) -> None:
    from src.depth.axial import AxialRefiner
    from src.depth.complex import SpatialRefiner
    from src.diam.model import PhaseAreaDiameterNet

    device = kernels.device
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        models = {"spatial": SpatialRefiner, "axial": AxialRefiner, "phase": PhaseAreaDiameterNet}
        model = models[head]().eval().to(device, memory_format=torch.channels_last)
        weights = set(model.state_dict())
        captured = []
        handle = model.stem.register_forward_pre_hook(lambda _, args: captured.append(args[0].clone()))
        generator = torch.Generator(device=device).manual_seed(5301)
        before = kernels.input_rows[head]
        try:
            for n in (1, 7, 32):
                if head == "spatial":
                    x = torch.randint(256, (n, 2, 64, 64), generator=generator, device=device, dtype=torch.uint8)
                    x[0, 0] = torch.arange(4096, device=device).byte().reshape(64, 64)
                    x[0, 1] = 255 - x[0, 0]
                    args = (torch.zeros(n, 14, device=device), torch.zeros(n, 4, device=device))
                else:
                    x = torch.randn(n, 3, 64, 64, generator=generator, device=device)
                    x[0, :, 0, :4] = torch.tensor([0.0, -0.0, 1e-42, -1e-42], device=device)
                    x[0, :, -1, -4:] = torch.tensor([-0.0, 0.0, -1e-42, 1e-42], device=device)
                    args = (torch.zeros(n, 4, device=device),) if head == "axial" else ()
                if n == 7:
                    x = x.transpose(-1, -2)
                model.input_kernels = None
                model(x, *args)
                model.input_kernels = kernels
                model(x, *args)
                expected, actual = captured
                assert actual.stride() == expected.stride()
                assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
                captured.clear()
        finally:
            handle.remove()
        assert set(model.state_dict()) == weights
        assert kernels.input_rows[head] == before + 40


def test_cnn_input_validation_and_empty_batch(kernels) -> None:
    x = torch.zeros(1, 3, 64, 64, device=kernels.device)
    r = torch.ones(1, 1, 64, 64, device=kernels.device)
    with pytest.raises(ValueError, match="inference mode"):
        kernels.cnn_inputs("axial", x, r)
    with torch.inference_mode():
        assert kernels.cnn_inputs("axial", x[:0], r).shape == (0, 8, 64, 64)
        with pytest.raises(ValueError, match="head"):
            kernels.cnn_inputs("bad", x, r)
        for invalid in (x.half(), x[:, :2], x[:, :, :63], x.expand(65536, -1, -1, -1)):
            with pytest.raises(ValueError, match="format"):
                kernels.cnn_inputs("axial", invalid, r)
        with pytest.raises(ValueError, match="radius"):
            kernels.cnn_inputs("axial", x, r.double())
        with pytest.raises(ValueError, match="device"):
            kernels.cnn_inputs("phase", x, r.cpu())


@torch.inference_mode()
def test_aligned_wave_bins_and_refocus_match_torch_on_a_side_stream(kernels) -> None:
    from src.depth.complex import encode_wave
    from src.detection.complex_focus import refocused_patch

    device = kernels.device
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        gen = torch.Generator(device=device).manual_seed(1133)
        full = torch.randn(19, 96, 96, dtype=torch.complex64, generator=gen, device=device)
        patch = full[:, 16:-16, 16:-16]
        valid = torch.ones_like(patch.real, memory_format=torch.contiguous_format, dtype=torch.bool)
        valid[1] = False
        valid[2, :, :15] = False
        valid[3, -13:, :] = False
        patch[4] = 0.
        patch[5] = 1e-10 + 1e-10j
        patch[6] = 1e-41 + 0j
        patch[7] = 0.125
        patch[7, :32].real.copy_((torch.arange(2048, device=device).reshape(32, 64) % 256 - 127.5) / 120)
        intensity = torch.rand(valid.shape, device=device, generator=gen)
        before = kernels.wave_rows.copy()
        for x in (patch, patch.contiguous(), patch.transpose(1, 2)):
            a = encode_wave(x, valid)
            assert torch.equal(a, kernels.align_wave(x, valid))
            b = torch.cat((intensity[:, None], (a.float() - 128) / 120), dim=1)
            actual = kernels.align_wave(x, valid, intensity)
            assert torch.equal(b.view(torch.int32), actual.view(torch.int32))
        spectrum = torch.fft.fft2(full)
        delta = torch.linspace(-14, 15, len(valid), device=device)
        phase = torch.randn(96, 96, generator=gen, device=device)
        for use_phase in (False, True):
            args = (spectrum, valid, delta, phase, use_phase)
            expected = refocused_patch(*args)
            result = refocused_patch(*args, kernels=kernels)
            assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
        assert kernels.wave_rows["encoded"] == before["encoded"] + 3 * len(valid)
        assert kernels.wave_rows["phase"] == before["phase"] + 4 * len(valid)
        count = valid.sum((1, 2), dtype=torch.int32).clamp_min(1)
        shared = refocused_patch(spectrum, valid, delta, phase, True, kernels=kernels, count=count)
        assert torch.equal(shared.view(torch.int32), refocused_patch(spectrum, valid, delta, phase, True).view(torch.int32))
        patch[0, 0, 0] = complex(float("nan"), 1.)
        patch[1, 0, 1] = complex(0., float("inf"))
        assert torch.equal(kernels.align_wave(patch, valid), encode_wave(patch, valid))


def test_aligned_wave_validation_and_empty_outputs(kernels) -> None:
    patch = torch.zeros((2, 64, 64), dtype=torch.complex64, device=kernels.device)
    valid = torch.ones_like(patch, dtype=torch.bool)
    intensity = torch.zeros_like(valid, dtype=torch.float32)
    with pytest.raises(ValueError, match="inference mode"):
        kernels.align_wave(patch, valid)
    with torch.inference_mode():
        assert kernels.align_wave(patch[:0], valid[:0]).shape == (0, 2, 64, 64)
        assert kernels.align_wave(patch[:0], valid[:0], intensity[:0]).shape == (0, 3, 64, 64)
        for x in (patch.real, patch[:, :, :-1], patch[:1].expand(65536, -1, -1)):
            with pytest.raises(ValueError, match="complex64"):
                kernels.align_wave(x, valid)
        with pytest.raises(ValueError, match="validity"):
            kernels.align_wave(patch, valid.byte())
        with pytest.raises(ValueError, match="intensity"):
            kernels.align_wave(patch, valid, intensity.half())
        with pytest.raises(ValueError, match="device"):
            kernels.align_wave(patch.conj(), valid)
        with pytest.raises(ValueError, match="device"):
            kernels.align_wave(patch, valid.cpu())


@torch.inference_mode()
@pytest.mark.parametrize("n", [1, 37, 384, 512])
def test_fractional_spectrum_product_including_signed_zero(kernels, n: int) -> None:
    from src.detection.local_focus import local_phase

    device = kernels.device
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        gen = torch.Generator(device=device).manual_seed(84922 + n)
        patch = torch.randn(n, 96, 96, dtype=torch.complex64, generator=gen, device=device)
        spectrum = torch.fft.fft2(patch)
        phase = local_phase(0.6328, 10.0, device) * 100
        delta = torch.linspace(-17.25, 16.5, n, device=device)
        delta[0] = -0.0
        if n > 1:
            spectrum[0].zero_()
            spectrum[1, 2, 3] = complex(1e-39, -1e-39)
            delta[1] = 0.0
        count = kernels.shift_rows
        for grid in (phase, -phase):
            expected = spectrum * torch.exp(1j * delta[:, None, None] * grid)
            result = kernels.shift_spectrum(spectrum, delta, grid)
            assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
        assert kernels.shift_rows == count + 2 * n


def test_spectrum_shift_validates_all_inputs(kernels) -> None:
    s = torch.zeros((2, 96, 96), device=kernels.device, dtype=torch.complex64)
    d = torch.ones(2, device=kernels.device)
    p = torch.ones((96, 96), device=kernels.device)
    with pytest.raises(ValueError, match="inference mode"):
        kernels.shift_spectrum(s, d, p)
    with torch.inference_mode():
        assert kernels.shift_spectrum(s[:0], d[:0], p).shape == (0, 96, 96)
        for bad in (s[0], s.real, s[:, 1:], s[:1].expand(65536, -1, -1)):
            with pytest.raises(ValueError, match="complex64"):
                kernels.shift_spectrum(bad, d, p)
        for bad in (d[:1], d.double(), d[:, None]):
            with pytest.raises(ValueError, match="float32 shift"):
                kernels.shift_spectrum(s, bad, p)
        for bad in (p.double(), p[0]):
            with pytest.raises(ValueError, match="phase grid"):
                kernels.shift_spectrum(s, d, bad)
        for args in ((s.conj(), d, p), (s, d.cpu(), p), (s, d, p.T), (s.transpose(1, 2), d, p)):
            with pytest.raises(ValueError, match="contiguous"):
                kernels.shift_spectrum(*args)


@torch.inference_mode()
@pytest.mark.parametrize("n,planes,width", [(0, 8, 3), (1, 1, 2), (7, 8, 96), (35, 10, 97)])
def test_radial_context_matches_network_and_boundary_replication(kernels, n, planes, width):
    from src.depth.radial import RadialRanker

    device = kernels.device
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        h = torch.randn(n, planes, width, device=device)
        if n:
            h[0, :, 0], h[0, 0, -1] = -0.0, 1e-40
        left = torch.cat((h[:, :1], h[:, :-1]), 1)
        right = torch.cat((h[:, 1:], h[:, -1:]), 1)
        expected = torch.cat((h, left + right - 2 * h, (left - right).abs()), -1)
        assert torch.equal(kernels.rank_context(h).view(torch.int32), expected.view(torch.int32))
        model = RadialRanker(width=width).eval().to(device)
        profile = torch.rand(planes, n, 64, device=device).transpose(0, 1)
        condition = torch.randn(n, 8, device=device)
        reference = model(profile, condition)
        rows = kernels.context_rows
        model.input_kernels = kernels
        result = model(profile, condition)
        assert torch.equal(result.view(torch.int32), reference.view(torch.int32))
        assert kernels.context_rows == rows + n * planes
        model.train()
        model(profile, condition)
        assert kernels.context_rows == rows + n * planes


def test_rank_kernels_require_inference_mode_and_valid_buffers(kernels):
    h = torch.rand(2, 3, 4, device=kernels.device)
    scores = h[:, :, 0].contiguous()
    slices = torch.arange(3, dtype=torch.int32, device=kernels.device)
    with pytest.raises(ValueError, match="inference"):
        kernels.rank_context(h)
    with pytest.raises(ValueError, match="inference"):
        kernels.rank_peaks(scores, slices, 3, 16)
    with torch.inference_mode():
        for bad in (h.half(), h[..., 0], h.transpose(1, 2), h.cpu()):
            with pytest.raises(ValueError):
                kernels.rank_context(bad)
        for s, z, k in ((scores, slices.long(), 3), (scores.half(), slices, 3), (scores, slices, 14),
                        (scores, slices[:2], 3), (scores, slices.cpu(), 3), (scores, slices, True)):
            with pytest.raises(ValueError):
                kernels.rank_peaks(s, z, k, 16)


@torch.inference_mode()
@pytest.mark.parametrize("side", [64, 126, 256])
def test_depth_transfer_matches_each_torch_step_on_another_stream(kernels, side):
    device = kernels.device
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        generator = torch.Generator(device=device).manual_seed(812)
        initial = torch.randn(side, side, dtype=torch.complex64, device=device, generator=generator)
        q = torch.randn(side // 2 + 1, side // 2 + 1, device=device, generator=generator)
        ix = torch.arange(side, device=device)
        ix = torch.minimum(ix, side - ix)
        transfer = torch.polar(torch.ones_like(q), q)[ix[:, None], ix]
        steps = {}
        start = kernels.quadrant_steps
        for frame in range(2):
            measured = initial.clone() * (frame + 1)
            reference = measured.clone()
            for gap in [16] * 4 + [15, 3]:
                kernels.propagate(measured, transfer, gap, steps)
                reference.mul_(transfer ** gap)
                assert torch.equal(measured.view(torch.int32), reference.view(torch.int32))
        assert set(steps) == {15, 16}
        assert all(reduced for step, reduced in steps.values())
        assert kernels.quadrant_steps == start + 10
    stream.synchronize()


@torch.inference_mode()
def test_depth_transfer_reverts_to_torch_on_failed_checks(kernels, monkeypatch):
    z = torch.randn((64, 64), device=kernels.device, dtype=torch.complex64)
    t = torch.ones_like(z)
    for freq, transfer in [(z, t.clone()), (z[:63, :63].contiguous(), t[:63, :63].contiguous())]:
        transfer[-1, 2] += 2j
        ref = freq.clone().mul_(transfer ** 2)
        cache = {}
        kernels.propagate(freq, transfer, 2, cache)
        assert not cache[2][1]
        assert torch.equal(freq.view(torch.int32), ref.view(torch.int32))
    with pytest.raises(ValueError, match="separate"):
        kernels._advance(z, z.flatten()[:33 * 33].view(33, 33))
    with pytest.raises(ValueError, match="separate"):
        kernels._advance(z, t)
    monkeypatch.setattr(kernels, "_advance", lambda trial, quadrant: trial.zero_())
    reference = z.clone().mul_(t ** 16)
    steps = {}
    kernels.propagate(z, t, 16, steps)
    assert not steps[16][1]
    assert torch.equal(z.view(torch.int32), reference.view(torch.int32))


@torch.inference_mode()
@pytest.mark.parametrize("side,count", [(97, 0), (101, 1), (170, 35), (256, 512)])
def test_cached_crops_match_indexed_halo_and_aperture(kernels, side, count):
    device = kernels.device
    rng = torch.Generator().manual_seed(365)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        fields = torch.randn(5, side, side, dtype=torch.complex64, generator=rng).to(device)
        special = torch.tensor([0., -0., 1e-41, -1e-41, 1e-10, -1e-10, 1e4, -1e4], device=device)
        fields.view(torch.float32)[..., 40:48] = special
        axis = torch.arange(96, device=device)
        start = torch.tensor([-96, -30, 0, side - 96, side - 65, side - 2, side], device=device)
        x = (start[:, None, None] + axis).clamp(0, side - 1)
        y = (start.flip(0)[:, None, None] + axis[:, None]).clamp(0, side - 1)
        mask = (torch.rand(len(x), 64, 64, generator=rng) > .17).to(device)
        mask[0] = False
        mask[1] = True
        # A strided view can come from a flattened candidate shortlist.
        rows = torch.arange(2 * count, device=device).remainder(len(x))[::2]
        planes = torch.arange(2 * count, device=device).remainder(len(fields))[1::2]
        initial = kernels.cached_rows.copy()
        halo = kernels.cached_crop(fields, x, y, rows, planes)
        expected = fields[planes[:, None, None], y[rows], x[rows]]
        assert torch.equal(halo.view(torch.int32), expected.view(torch.int32))
        area = mask.sum((1, 2), dtype=torch.int32).clamp_min(1)
        encoded = kernels.cached_crop(fields, x, y, rows, planes, valid=mask, count=area)
        reference = kernels.align_wave(expected[:, 16:-16, 16:-16].contiguous(), mask[rows])
        assert encoded.dtype == torch.uint8 and torch.equal(encoded, reference)
        assert kernels.cached_rows == {k: v + count for k, v in initial.items()}


def test_cached_crop_input_guards(kernels):
    device = kernels.device
    field = torch.ones(2, 96, 96, device=device, dtype=torch.complex64)
    x = torch.arange(96, device=device).reshape(1, 1, 96)
    y = x.transpose(1, 2)
    rows = torch.zeros(4, device=device, dtype=torch.long)
    with pytest.raises(ValueError, match="inference"):
        kernels.cached_crop(field, x, y, rows, rows)
    with torch.inference_mode():
        for bad in [field.conj(), field.real, field.to("cpu"), field.transpose(1, 2)]:
            with pytest.raises(ValueError):
                kernels.cached_crop(bad, x, y, rows, rows)
        for bad in [rows.int(), rows[:-1], rows.reshape(2, 2)]:
            with pytest.raises(ValueError):
                kernels.cached_crop(field, x, y, rows, bad)
        with pytest.raises(ValueError, match="mask"):
            kernels.cached_crop(field, x, y, rows, rows, valid=torch.ones(1, 64, 64, device=device))
        with pytest.raises(ValueError, match="coordinates"):
            kernels.cached_crop(field, x, x, rows, rows)
        mask = torch.ones(1, 64, 64, device=device, dtype=torch.bool)
        for count in (None, rows[:1], rows.int(), rows[:1].int().cpu()):
            with pytest.raises(ValueError):
                kernels.cached_crop(field, x, y, rows, rows, valid=mask, count=count)


@torch.inference_mode()
@pytest.mark.parametrize("n", [0, 1, 4, 31, 257, 512])
def test_shared_aperture_matches_independent_intensity_and_carrier(kernels, n):
    from src.detection.local_focus import patch_intensity

    device = kernels.device
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        gen = torch.Generator(device=device).manual_seed(4509 + n)
        field = torch.randn((n, 96, 96), dtype=torch.complex64, generator=gen, device=device)
        valid = torch.rand((n, 64, 64), generator=gen, device=device) > .2
        if n:
            field[0, 16:20, 16:26].real.copy_(torch.tensor(
                [0., -0., 1e-44, -1e-44, 1., -1., 2e15, -2e15, 1.5 / 120., -1.5 / 120.], device=device,
            ))
            valid[0] = True
        if n >= 4:
            valid[1:3] = False
            valid[2, -1, 0] = True
            field[3] = 0
        count = valid.sum((1, 2), dtype=torch.int32).clamp_min(1)
        expected = kernels.align_wave(field[:, 16:-16, 16:-16], valid, patch_intensity(field, valid))
        prior = kernels.aperture_rows
        result = kernels.refocused_channels(field, valid, count)
        assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
        assert result.stride() == expected.stride() and kernels.aperture_rows == prior + n


def test_refocused_channel_input_guards(kernels):
    device = kernels.device
    field = torch.ones(2, 96, 96, device=device, dtype=torch.complex64)
    valid = torch.ones(2, 64, 64, device=device, dtype=torch.bool)
    count = valid.sum((1, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="inference"):
        kernels.refocused_channels(field, valid, count)
    with torch.inference_mode():
        for sample in [field.conj(), field.real.double(), field.cpu(), field.transpose(1, 2), field[:1]]:
            with pytest.raises(ValueError):
                kernels.refocused_channels(sample, valid, count)
        for mask in [valid[:, :16], valid.float(), valid.transpose(1, 2), valid.cpu()]:
            with pytest.raises(ValueError):
                kernels.refocused_channels(field, mask, count)
        for other in [count.cpu(), count[:1], count.long(), count[:, None]]:
            with pytest.raises(ValueError):
                kernels.refocused_channels(field, valid, other)
