"""Compare cached complex predictions with streaming inference, including edge cases and unavailable peaks."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from holod3.config import PipelineConfig
from src.depth.complex import SpatialRefiner
from src.depth.radial import RadialRanker
from src.detection.complex_focus import ComplexFocus
from src.detection.field_cache import ComplexFieldCache
from src.detection.local_focus import LocalFocus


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


def local_at(side=256, block=8, device="cpu", cache=False):
    setup = SimpleNamespace(
        image_size=80, padding_side=side, slice_spacing_um=100.0, slice_transfer=torch.ones(1, device=device)
    )
    return LocalFocus(setup, 0.6328, 10, block + 1, retain_fields=not cache)


@pytest.mark.parametrize("side", [80, 104, 208, 209, 255, 256])
def test_cache_coordinates_and_scaling(side):
    local = local_at(side)
    cache = ComplexFieldCache(local, 2, 2)
    x = torch.tensor([-32, 0, 48], dtype=torch.int32)
    y = x.flip(0)
    local.begin_frame(x, y)
    cache.begin(local)
    fields = torch.randn(2, side, side, dtype=torch.complex64)
    ids = torch.tensor([1, 0, 0])
    with pytest.raises(RuntimeError, match="Missing"):
        cache.gather(local.rows, ids)
    for f in fields:
        compact = cache.store(f)
        expected = f * (1.0 / (side * side))
        start = local.margin
        torch.testing.assert_close(
            compact[cache.margin : cache.margin + 80, cache.margin : cache.margin + 80],
            expected[start : start + 80, start : start + 80],
            atol=0,
            rtol=0,
        )
    torch.testing.assert_close(
        cache.gather(local.rows, ids),
        fields[ids[:, None, None], local.yy, local.xx] * (1.0 / (side * side)),
        atol=0,
        rtol=0,
    )
    with pytest.raises(RuntimeError, match="Too many"):
        cache.store(fields[0])
    cache.begin(local)
    assert cache.written == 0
    with pytest.raises(RuntimeError, match="Missing"):
        cache.gather(local.rows, ids, centre_only=True)
    for f in fields:
        cache.store(f, normalized=True)
    torch.testing.assert_close(
        cache.gather(local.rows, ids), fields[ids[:, None, None], local.yy, local.xx], atol=0, rtol=0,
    )
    torch.testing.assert_close(
        cache.gather(local.rows, ids, centre_only=True),
        cache.gather(local.rows, ids)[:, 16:-16, 16:-16],
        atol=0, rtol=0,
    )
    cache.begin(local)
    with pytest.raises(ValueError, match="complex64"):
        cache.store(fields[0].real)


def test_cache_budget_and_margin():
    local = local_at()
    with pytest.raises(ValueError, match="exceeding"):
        ComplexFieldCache(local, 100, 1)
    with pytest.raises(ValueError, match="Additional"):
        ComplexFocus(RadialRanker(width=8), local, [1, 18, 35], SpatialRefiner(), 1.0, max_candidates=9)
    cache = ComplexFieldCache(local, 1, 2)
    local.begin_frame(torch.tensor([-49]), torch.tensor([4]))
    with pytest.raises(ValueError, match="halo"):
        cache.begin(local)


def simulate(scorer, desc, fields, x, block):
    local = scorer.local
    scorer.begin_frame(x, x.flip(0), _inputs(len(x)))
    for i in range(0, len(desc), block):
        if scorer.cache:
            for f in fields[i : i + block]:
                scorer.cache.store(f)
        else:
            for j, f in enumerate(fields[i : i + block]):
                local.fields[1 + j].copy_(f * (1.0 / f.numel()))
        scorer.score_profiles(desc[i : i + block])
    coarse, score = scorer.finish()
    z, crop = scorer.refocus(coarse)
    return coarse, score, z, crop, scorer.picked, scorer.quality, local.best_field


@pytest.mark.parametrize("block,scan", [(1, False), (8, False), (4, True)])
@torch.inference_mode()
def test_cached_and_streaming_identical(block, scan):
    torch.manual_seed(88)
    local = local_at(block=block)
    model = RadialRanker(width=8).eval()
    refiner = SpatialRefiner(scan=scan).eval()
    levels = [*range(1, 241, 12), 253]
    x = torch.tensor([-32, -5, 12, 48], dtype=torch.int32)
    desc = torch.rand(len(levels), len(x), 64)
    fields = torch.randn(len(levels), 256, 256, dtype=torch.complex64) * 50000
    before = ComplexFocus(model, local, levels, refiner, 2.5)
    original = simulate(before, desc, fields, x, block)
    local = local_at(block=block, cache=True)
    assert local.fields.numel() == 0
    after = ComplexFocus(model, local, levels, refiner, 2.5, cache_mib=12)
    cached = simulate(after, desc, fields, x, block)
    for a, b in zip(original, cached, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert after.evaluated == before.evaluated


@pytest.mark.parametrize("quality,expected,selected", [(2.0, 1, 0), (1.0, 4, 3), (-3.0, 4, 3)])
@torch.inference_mode()
def test_conditional_expansion_and_ties(quality, expected, selected):
    class Refiner:
        scan = False

        def __call__(self, x, t, centres, scan):
            out = torch.ones(len(x), 4)
            out[:, 0] = t[:, 9]
            out[:, 2] = quality
            return out

    local = local_at()
    levels = [1, 17, 18, 35, 52]
    model = RadialRanker(width=8).eval()
    scorer = ComplexFocus(model, local, levels, Refiner(), 0.0, cache_mib=4, max_candidates=13)
    x = torch.tensor([0])
    scorer.begin_frame(x, x, _inputs(1))
    for i in range(len(levels)):
        scorer.cache.store(torch.ones(256, 256, dtype=torch.complex64) * 65536 * (i + 1))
    # Candidate at slice 17 is suppressed even though its size output is maximal.
    scorer._record(torch.tensor([[[5.0, 1.0], [5.0, 90.0], [4.0, 2.0], [3.0, 3.0], [2.0, 4.0]]]), 0, 0)
    scorer.processed = len(levels)
    coarse, _ = scorer.finish()
    assert scorer.evaluated == expected and scorer.picked.item() == selected
    assert coarse.item() == (52 if selected else 1)
    assert local.best_field[0, 0, 0].real.item() == (5 if selected else 1)


@pytest.mark.parametrize(
    "scorer,budget,limit", [
        ("radial", 1, 3), ("complex", -1, 3), ("complex", 1.5, 3), ("complex", True, 3),
        ("complex", 0, 13), ("complex", 1024, 10), ("complex", 1024, 9.0), ("complex", 1, False),
    ],
)
def test_reject_incompatible_cache_settings(scorer, budget, limit):
    data = PipelineConfig.preset("radial-area").to_dict()
    data["runtime"].update(complex_field_cache_mib=budget)
    data["reconstruction"].update(depth_scorer=scorer, complex_max_candidates=limit)
    with pytest.raises(ValueError, match="complex"):
        PipelineConfig.from_mapping(data)


@torch.inference_mode()
def test_bad_scores_and_empty_cache_selection():
    local = local_at(cache=True)
    scorer = ComplexFocus(RadialRanker(width=8), local, [1, 30], SpatialRefiner(), 2.5, cache_mib=1, max_candidates=9)
    x = torch.zeros(1, dtype=torch.int32)
    scorer.begin_frame(x, x, _inputs(1))
    scorer._record(torch.tensor([[[float("nan"), 0.0], [1.0, float("inf")]]]), 0, 0)
    scorer.processed = 2
    with pytest.raises(ValueError, match="finite"):
        scorer.candidates()
    scorer._record(torch.tensor([[[2.0, 0.0]]]), 1, 0)
    indices, scores = scorer.candidates()
    assert indices[0, 0] == 1 and torch.isfinite(scores).sum() == 1
    scorer.begin_frame(x[:0], x[:0], _inputs(0))
    scorer.score_profiles(torch.zeros(2, 0, 64))
    assert len(scorer.finish()[0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_cache_current_stream_matches_full_profiles():
    from src.common.cuda_radial import CudaRadialReductions

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    kernels = CudaRadialReductions(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for side in (104, 255, 256):
            local = local_at(side, device=device, cache=True)
            cache = ComplexFieldCache(local, 2, 2)
            x = torch.tensor([-32, -16, 0, 17, 48], device=device, dtype=torch.int32)
            y = x.flip(0)
            local.begin_frame(x, y)
            cache.begin(local)
            freq = torch.randn(side, side, dtype=torch.complex64, device=device) * side
            full = torch.fft.ifft2(freq)
            compact = cache.store(torch.fft.ifft2(freq, norm="forward"))
            copy = cache.store(full, normalized=True)
            torch.testing.assert_close(compact, copy, rtol=0, atol=0)
            expected = torch.empty((len(x), 64), device=device)
            out = torch.empty_like(expected)
            kernels.profiles(full, x, y, 80, local.margin, expected)
            kernels.profiles(compact, x, y, 80, cache.margin, out)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
    stream.synchronize()


def test_two_axial_passes_share_only_the_current_frame_fft(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.detection import complex_focus as focus

    monkeypatch.setattr(focus, "REFOCUS_BATCH", 3)
    gen = torch.Generator().manual_seed(1873)
    scorer = object.__new__(focus.ComplexFocus)
    scorer.kernels = None
    scorer.first, scorer.last = 1, 1024
    scorer.shared_fft_rows = 0
    scorer.local = SimpleNamespace(phase=torch.rand(96, 96, generator=gen))
    for n in (0, 1, 4, 6, 7):
        scorer.local.best_field = torch.randn(n, 96, 96, generator=gen, dtype=torch.complex64)
        scorer.local.valid = torch.rand(n, 64, 64, generator=gen) > 0.1
        scorer.offset = torch.randn(n, generator=gen)
        coarse = torch.linspace(1, 1024, n)
        spectra = scorer.winning_spectra()
        if n == 0 or n > 6:
            assert spectra is None
            continue
        assert spectra is not None
        before = scorer.shared_fft_rows
        for shift in (None, torch.randn(n, generator=gen)):
            z, image = scorer.refocus(coarse, include_phase=True, shift_slices=shift)
            actual, crops = scorer.refocus(coarse, include_phase=True, shift_slices=shift, spectra=spectra)
            assert torch.equal(z, actual)
            assert torch.equal(image, crops)
        assert scorer.shared_fft_rows == before + n
        with pytest.raises(ValueError, match="one spectrum"):
            scorer.refocus(coarse, spectra=spectra[:-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_cached_peak_selection_preserves_first_maximum_and_unavailable_slots():
    from src.common.cuda_radial import CudaRadialReductions

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        kernels = CudaRadialReductions(device)
        local = local_at(104, device=device, cache=True)
        for planes in (1, 3, 31, 32, 33, 65, 87, 128, 129):
            levels = [1 + i * 16 for i in range(planes)]
            if planes > 1:
                levels[-1] -= 7
            scorer = ComplexFocus(
                RadialRanker(width=8), local, levels, SpatialRefiner(), 2.5, cache_mib=16, max_candidates=13
            )
            for n in (0, 11):
                x = torch.full((n,), 8, dtype=torch.int32, device=device)
                scorer.begin_frame(x, x, _inputs(n))
                logits = torch.randn(n, planes, 2, device=device)
                if n:
                    logits[0, :, 0] = -0.0
                    logits[0, 1::2, 0] = 0.0
                    logits[1, :, 1] = torch.inf
                    logits[1, -1, 1] = 2.0
                    logits[2, :, 0] = 1.0
                    if planes > 32:
                        logits[3, 1, 0] = logits[3, 32, 0] = 20.0
                        logits[4, 0, 0] = torch.nan
                scorer._record(logits, 0, 0)
                scorer.processed = planes
                scorer.kernels = None
                reference = scorer.candidates()
                scorer.kernels = kernels
                before = kernels.peak_rows
                indices, values = scorer.candidates()
                assert torch.equal(indices, reference[0])
                assert torch.equal(values.view(torch.int32), reference[1].view(torch.int32))
                assert kernels.peak_rows == before + (n if planes <= 128 else 0)
                if n:
                    scorer.scores[0] = -torch.inf
                    with pytest.raises(ValueError, match="finite"):
                        scorer.candidates()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_aperture_counts_follow_detections_across_frames():
    from src.common.cuda_radial import CudaRadialReductions

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    local = local_at(104, device=device, cache=True)
    scorer = ComplexFocus(RadialRanker(width=8), local, [1, 17], SpatialRefiner(), 2.5, cache_mib=4)
    scorer.kernels = CudaRadialReductions(device)
    for origins, expected in [([-64, 0, 48], [1, 4096, 1024]), ([48, 8, 0], [1024, 4096, 4096]), ([], [])]:
        x = torch.tensor(origins, dtype=torch.int32, device=device)
        scorer.begin_frame(x, x, _inputs(len(x)))
        assert scorer.aperture_counts.dtype == torch.int32
        assert scorer.aperture_counts.tolist() == expected
    scorer.kernels = None
    x = torch.tensor([0], dtype=torch.int32, device=device)
    scorer.begin_frame(x, x, _inputs(1))
    assert scorer.aperture_counts is None
