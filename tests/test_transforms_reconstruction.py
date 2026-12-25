from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import cv2
import numpy as np
import pytest
import torch
import yaml

import holod3.reconstruction as reconstruction
from holod3.acquisition import AcquisitionConfig, TransformStep
from holod3.reconstruction import (
    WavefrontCache,
    build_propagation_setup,
    gabor_wavefront,
    phase_retrieval_wavefront,
    prepare_minip_images,
    quadratic_distortion_correction,
)
from holod3.transforms import apply_transforms, load_transformed_image, normalize_grayscale


def test_integer_normalization_and_built_in_transform_order(tmp_path: Path) -> None:
    source = np.asarray([[0, 64], [128, 255]], dtype=np.uint8)
    image_path = tmp_path / "image.png"
    assert cv2.imwrite(str(image_path), source)
    value = load_transformed_image(
        image_path,
        [TransformStep("invert"), TransformStep("flip_horizontal")],
        base_dir=tmp_path,
    )
    expected = np.fliplr(1.0 - source.astype(np.float32) / 255.0)
    np.testing.assert_allclose(value, expected, atol=1e-7)
    assert value.dtype == np.float32 and value.flags.c_contiguous


def test_file_transform_receives_kwargs_and_is_relative_to_yaml(tmp_path: Path) -> None:
    module = tmp_path / "instrument.py"
    module.write_text(
        "import numpy as np\n"
        "def shift(image, *, amount):\n"
        "    return np.clip(image + amount, 0.0, 1.0).astype(np.float32)\n",
        encoding="utf-8",
    )
    image = np.full((3, 3), 0.25, dtype=np.float32)
    result = apply_transforms(
        image,
        [TransformStep("instrument.py:shift", {"amount": 0.2})],
        base_dir=tmp_path,
    )
    np.testing.assert_allclose(result, 0.45)


def test_transform_output_contract_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        normalize_grayscale(np.asarray([[np.nan]], dtype=np.float32))


def test_gabor_wavefront_is_zero_phase_square_root_amplitude() -> None:
    intensity = torch.tensor([[0.0, 0.25], [1.0, 0.81]], dtype=torch.float32)
    wavefront = gabor_wavefront(intensity)
    torch.testing.assert_close(wavefront.real, torch.sqrt(intensity))
    torch.testing.assert_close(wavefront.imag, torch.zeros_like(intensity))
    assert wavefront.dtype == torch.complex64


def test_zero_iteration_phase_retrieval_preserves_primary_amplitude() -> None:
    primary = torch.tensor([[0.04, 0.25], [0.64, 1.0]], dtype=torch.float32)
    secondary = torch.full_like(primary, 0.3)
    transfer = torch.ones_like(primary, dtype=torch.complex64)
    wavefront = phase_retrieval_wavefront(primary, secondary, transfer, transfer, iterations=0)
    torch.testing.assert_close(wavefront.real, torch.sqrt(primary))
    torch.testing.assert_close(wavefront.imag, torch.zeros_like(primary))


def test_identity_quadratic_distortion_coefficients() -> None:
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    coefficients = np.zeros(12, dtype=np.float64)
    coefficients[1] = 1.0  # x = one-based column j
    coefficients[8] = 1.0  # y = one-based row i
    np.testing.assert_array_equal(quadratic_distortion_correction(image, coefficients), image)


def _reference_correction(image: np.ndarray, c: np.ndarray) -> np.ndarray:
    result = np.full_like(image, float(image.mean()), dtype=np.float32)
    for i in range(1, len(image) + 1):
        for j in range(1, len(image) + 1):
            x = round(c[0] + c[1] * j + c[2] * i + c[3] * j * j + c[4] * i * j + c[5] * i * i)
            y = round(c[6] + c[7] * j + c[8] * i + c[9] * j * j + c[10] * i * j + c[11] * i * i)
            if 1 <= x <= len(image) and 1 <= y <= len(image):
                result[i - 1, j - 1] = image[y - 1, x - 1]
    return result


@pytest.mark.parametrize("shift", [0.5, -0.5, 1.5, -2.5, 1000.0])
def test_calibration_rounding_borders_and_non_contiguous_fallback(shift):
    a = np.linspace(-0.125, 1, 121, dtype=np.float32).reshape(11, 11)
    coeff = np.array([shift, 1, 0, 0, 0, 0, -shift, 0, 1, 0, 0, 0], dtype=np.float64)
    for image in (a, a.T, a[::-1], a.astype(np.float64), np.arange(a.size, dtype=np.uint16).reshape(a.shape)):
        result = quadratic_distortion_correction(image, coeff)
        assert result.dtype == np.float32 and not np.shares_memory(result, image)
        np.testing.assert_array_equal(result.view(np.uint32), _reference_correction(image, coeff).view(np.uint32))
    with pytest.raises(ValueError, match="square"):
        quadratic_distortion_correction(a[:-1], coeff)


def test_calibration_map_follows_values_and_size(monkeypatch):
    lookup = reconstruction._calibration_map
    lookup.cache_clear()
    coeff = np.array([0, 1, 0, .02, -.015, .013, -.5, .1, .9, .01, .03, -.01], dtype=np.float64)
    original = np.arange(169, dtype=np.float32).reshape(13, 13)
    for size, shift in [(13, 0), (13, 1), (12, 1), (13, 1)]:
        image = original[:size, :size].copy()
        coeff[0] = shift
        result = quadratic_distortion_correction(image, coeff)
        np.testing.assert_array_equal(result, _reference_correction(image, coeff))
        assert lookup.cache_info().currsize == 1
    assert lookup.cache_info().misses == 4
    index, invalid = lookup(13, coeff.tobytes())
    assert not index.flags.writeable and not invalid.flags.writeable
    assert index.nbytes + invalid.nbytes <= original.size * 9
    monkeypatch.setattr(reconstruction, "_CALIBRATION_LIMIT", 12)
    lookup.cache_clear()
    np.testing.assert_array_equal(quadratic_distortion_correction(original, coeff), result)
    assert lookup.cache_info().currsize == 0


def test_calibration_workers_share_geometry_and_fill_with_each_frame_mean():
    lookup = reconstruction._calibration_map
    lookup.cache_clear()
    coeff = np.array([1, 1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0], dtype=np.float64)
    frames = np.random.default_rng(131).random((6, 23, 23), dtype=np.float32)
    initial = frames.copy()
    barrier = Barrier(len(frames))

    def correct(image):
        barrier.wait(timeout=10)
        return quadratic_distortion_correction(image, coeff.copy())

    with ThreadPoolExecutor(max_workers=len(frames)) as pool:
        corrected = list(pool.map(correct, frames))
    assert lookup.cache_info().misses == 1 and lookup.cache_info().hits == len(frames) - 1
    for image, result in zip(frames, corrected, strict=True):
        np.testing.assert_array_equal(result.view(np.uint32), _reference_correction(image, coeff).view(np.uint32))
        assert result[0, 0] == image.mean()
    np.testing.assert_array_equal(initial, frames)
    lookup.cache_clear()


def test_single_gabor_minip_generation_runs_on_cpu(tmp_path: Path) -> None:
    hologram_dir = tmp_path / "holograms"
    hologram_dir.mkdir()
    source = np.linspace(0, 255, 64, dtype=np.uint8).reshape(8, 8)
    assert cv2.imwrite(str(hologram_dir / "frame-a.png"), source)
    mapping = {
        "schema_version": 1,
        "name": "tiny-gabor",
        "description": "CPU reconstruction fixture",
        "mode": "single_gabor",
        "frames": {"primary_holograms": "holograms", "minip": None},
        "optics": {
            "wavelength_um": 0.63,
            "pixel_pitch_um": 10.0,
            "image_size_px": 8,
            "reconstruction_start_um": 100.0,
            "slice_spacing_um": 10.0,
            "slice_count": 3,
            "phase_retrieval_distance_um": None,
        },
        "reconstruction": {
            "phase_retrieval_iterations": 0,
            "fft_padding_side": 12,
            "minip_slice_step": 1,
        },
        "calibration": {"secondary_distortion_coefficients": None},
        "transforms": {"primary": [], "minip": []},
    }
    config_path = tmp_path / "acquisition.yaml"
    config_path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    config = AcquisitionConfig.load(config_path)
    setup = build_propagation_setup(config, torch.device("cpu"))
    assert setup.phase_forward is None and setup.phase_inverse is None
    output = tmp_path / "prepared"
    summary = prepare_minip_images(config, config.frame_records(), output, device="cpu")
    image = cv2.imread(str(output / "frame-a.png"), cv2.IMREAD_GRAYSCALE)
    assert summary["source"] == "reconstructed"
    assert summary["frames"] == 1
    assert image is not None and image.shape == (8, 8)
    with pytest.raises(FileExistsError, match="pass --overwrite"):
        prepare_minip_images(config, config.frame_records(), output, device="cpu")
    replaced = prepare_minip_images(config, config.frame_records(), output, device="cpu", overwrite=True)
    assert replaced["frames"] == 1

    cache = WavefrontCache(config, 1)
    record = config.frame_records()[0]
    result = prepare_minip_images(config, [record], tmp_path / "cached", device="cpu", wavefront_cache=cache)
    assert result["wavefront_cache_bytes"] == 8 * 8 * 8
    assert (tmp_path / "cached/frame-a.png").read_bytes() == (output / "frame-a.png").read_bytes()
    field = cache.consume(AcquisitionConfig.load(config_path), torch.device("cpu"))[record]
    torch.testing.assert_close(field, gabor_wavefront(torch.from_numpy(source.astype(np.float32) / 255)))
    assert cache.used_bytes == 0 and cache.consume(config, torch.device("cpu")) == {}

    # External transforms can change on a second call. Preserve the usual call order.
    (tmp_path / "plugin.py").write_text("def transform(x): return x\n")
    plugin = replace(config, transforms={"primary": (TransformStep("plugin.py:transform"),)})
    result = prepare_minip_images(
        plugin, [record], tmp_path / "plugin", io_workers=2, device="cpu", wavefront_cache=WavefrontCache(plugin, 1)
    )
    assert result["io_workers"] == result["wavefront_cache_bytes"] == 0

    # A supplied projection bypasses the hologram stage entirely.
    with_minip = replace(record, minip=output / "frame-a.png")
    prepare_minip_images(config, [with_minip], tmp_path / "supplied", device="cpu", wavefront_cache=cache)
    assert cache.used_bytes == 0


def test_wavefront_cache_caps_device_storage_and_is_acquisition_specific(tmp_path: Path) -> None:
    from holod3.acquisition import FrameRecord

    acquisition = AcquisitionConfig.load(Path(__file__).parents[1] / "data/demo/experimental/acquisition.yaml")
    cache = WavefrontCache(acquisition, 1)
    records = [FrameRecord(str(i), tmp_path / str(i), None, None) for i in range(3)]
    for i, record in enumerate(records):
        cache.store(record, torch.full((256, 256), i, dtype=torch.complex64))
    assert cache.used_bytes == 1024**2
    cpu = torch.device("cpu")
    result = cache.consume(acquisition, cpu)
    assert list(result) == records[:2] and torch.all(result[records[1]] == 1)
    assert replace(records[0], primary=tmp_path / "other") not in result
    cache.store(records[0], torch.zeros((512, 512), dtype=torch.complex64)[:8, :8])
    assert cache.used_bytes == 0
    cache.store(records[0], result[records[0]])
    assert cache.consume(replace(acquisition, name="other"), cpu) == {}
    cache.store(records[0], result[records[0]])
    assert cache.consume(acquisition, torch.device("cuda:0")) == {}
    with pytest.raises(ValueError, match="non-negative"):
        WavefrontCache(acquisition, -1)
