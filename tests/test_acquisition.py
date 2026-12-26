from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from holod3.acquisition import AcquisitionConfig


def write_image(path: Path, value: int = 127, *, side: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((side, side), value, dtype=np.uint8))


def dual_mapping() -> dict[str, object]:
    return {
        "schema_version": 1,
        "name": "fixture",
        "description": "dual fixture",
        "mode": "dual_phase_retrieval",
        "frames": {
            "primary_holograms": "holograms/primary",
            "secondary_holograms": "holograms/secondary",
            "minip": "minip",
        },
        "optics": {
            "wavelength_um": 0.63,
            "pixel_pitch_um": 10.0,
            "image_size_px": 8,
            "reconstruction_start_um": 1000.0,
            "slice_spacing_um": 25.0,
            "slice_count": 4,
            "phase_retrieval_distance_um": 500.0,
        },
        "reconstruction": {
            "phase_retrieval_iterations": 2,
            "fft_padding_side": 12,
            "minip_slice_step": 1,
        },
        "calibration": {"secondary_distortion_coefficients": None},
        "transforms": {"primary": [], "secondary": [], "minip": []},
    }


def materialize(tmp_path: Path, mapping: dict[str, object], stems: tuple[str, ...] = ("10", "2")) -> Path:
    for stem in stems:
        write_image(tmp_path / "holograms/primary" / f"{stem}.png")
        if mapping["mode"] == "dual_phase_retrieval":
            write_image(tmp_path / "holograms/secondary" / f"{stem}.tif")
        frames = mapping["frames"]
        assert isinstance(frames, dict)
        if frames.get("minip") is not None:
            write_image(tmp_path / "minip" / f"{stem}.jpg")
    config_path = tmp_path / "acquisition.yaml"
    config_path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    return config_path


def test_dual_acquisition_resolves_relative_paths_and_natural_order(tmp_path: Path) -> None:
    config = AcquisitionConfig.load(materialize(tmp_path, dual_mapping()))
    records = config.frame_records()
    assert [record.stem for record in records] == ["2", "10"]
    assert all(record.secondary is not None and record.minip is not None for record in records)
    assert config.primary_dir == (tmp_path / "holograms/primary").resolve()
    assert config.to_dict()["optics"]["slice_spacing_um"] == 25.0


def test_frame_discovery_keeps_full_stems_and_checks_each_call(tmp_path: Path) -> None:
    config = AcquisitionConfig.load(materialize(tmp_path, dual_mapping(), stems=("p.10", "p.2", "p", "p-1")))
    folder = tmp_path / "holograms/primary"
    (folder / "p.2.png").rename(folder / "p.2.PNG")
    (folder / "not-an-image.jpg").mkdir()
    (folder / ".png").touch()
    (folder / "extra.csv").touch()
    records = config.frame_records()
    assert [record.stem for record in records] == ["p", "p-1", "p.2", "p.10"]
    assert records[2].primary.name == "p.2.PNG"
    write_image(folder / "p.10.TIFF")
    with pytest.raises(ValueError, match="duplicate image stem"):
        config.selected_records(limit=1)


def test_frame_discovery_follows_file_links_and_ignores_broken_links(tmp_path: Path) -> None:
    config = AcquisitionConfig.load(materialize(tmp_path, dual_mapping(), stems=("1",)))
    directory = tmp_path / "holograms/primary"
    target = tmp_path / "original.png"
    name = directory / "1.png"
    name.rename(target)
    try:
        name.symlink_to(target)
        (directory / "broken.png").symlink_to(tmp_path / "missing")
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")
    assert config.frame_records()[0].primary == name


def test_equal_natural_keys_use_primary_filename_order(tmp_path: Path) -> None:
    config = AcquisitionConfig.load(materialize(tmp_path, dual_mapping(), stems=("01", "1", "3")))
    primary = tmp_path / "holograms/primary"
    (primary / "1.png").rename(primary / "1.bmp")
    (tmp_path / "minip" / "01.jpg").rename(tmp_path / "minip" / "01.bmp")
    records = config.frame_records()
    assert [r.stem for r in records] == ["1", "01", "3"]
    assert records[0].minip is not None and records[0].minip.name == "1.jpg"


def test_frame_stem_mismatch_is_rejected(tmp_path: Path) -> None:
    path = materialize(tmp_path, dual_mapping(), stems=("1", "2"))
    (tmp_path / "holograms/secondary/2.tif").unlink()
    write_image(tmp_path / "holograms/secondary/3.tif")
    with pytest.raises(ValueError, match="stems do not match"):
        AcquisitionConfig.load(path).frame_records()


def test_selection_limit_zero_means_all_and_end_is_inclusive(tmp_path: Path) -> None:
    config = AcquisitionConfig.load(materialize(tmp_path, dual_mapping(), stems=("1", "2", "3", "4")))
    assert [record.stem for record in config.selected_records(limit=0, start_index=1, end_index=2)] == ["2", "3"]
    assert [record.stem for record in config.selected_records(limit=1)] == ["1"]
    with pytest.raises(ValueError, match="limit"):
        config.selected_records(limit=-1)


def test_single_gabor_requires_only_one_hologram_directory(tmp_path: Path) -> None:
    mapping = dual_mapping()
    mapping["mode"] = "single_gabor"
    frames = mapping["frames"]
    optics = mapping["optics"]
    assert isinstance(frames, dict) and isinstance(optics, dict)
    frames.pop("secondary_holograms")
    frames["minip"] = None
    optics["phase_retrieval_distance_um"] = None
    config = AcquisitionConfig.load(materialize(tmp_path, mapping, stems=("1",)))
    assert config.reconstruction.phase_retrieval_iterations == 2
    assert config.effective_phase_retrieval_iterations == 0
    record = config.frame_records()[0]
    assert record.secondary is None and record.minip is None


def test_single_gabor_rejects_secondary_directory() -> None:
    mapping = dual_mapping()
    mapping["mode"] = "single_gabor"
    optics = mapping["optics"]
    assert isinstance(optics, dict)
    optics["phase_retrieval_distance_um"] = None
    with pytest.raises(ValueError, match="accepts one hologram directory"):
        AcquisitionConfig.from_mapping(mapping)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("wavelength_um", 0, "must be positive"),
        ("wavelength_um", float("nan"), "must be positive"),
        ("reconstruction_start_um", float("inf"), "must be finite"),
        ("slice_count", 0, "must be positive"),
        ("slice_count", 3.5, "must be an integer"),
        ("image_size_px", 9, "fft padding minus image size must be even"),
    ],
)
def test_invalid_optical_values_are_rejected(field: str, value: object, message: str) -> None:
    mapping = dual_mapping()
    optics = mapping["optics"]
    assert isinstance(optics, dict)
    optics[field] = value
    with pytest.raises(ValueError, match=message):
        AcquisitionConfig.from_mapping(mapping)


def test_calibration_and_transformed_image_contracts_are_validated(tmp_path: Path) -> None:
    mapping = dual_mapping()
    calibration = mapping["calibration"]
    assert isinstance(calibration, dict)
    calibration["secondary_distortion_coefficients"] = "calibration/coefficients.txt"
    path = materialize(tmp_path, mapping, stems=("1",))
    coefficients = tmp_path / "calibration/coefficients.txt"
    coefficients.parent.mkdir()
    coefficients.write_text("\n".join(["0"] * 11 + ["nan"]) + "\n", encoding="utf-8")
    config = AcquisitionConfig.load(path)
    with pytest.raises(ValueError, match="NaN or infinite"):
        config.frame_records()

    coefficients.write_text("\n".join(["0"] * 12) + "\n", encoding="utf-8")
    write_image(tmp_path / "minip/1.jpg", side=7)
    with pytest.raises(ValueError, match="expected .* after transforms"):
        config.validate_image_contracts()


def test_reconstruction_iteration_count_must_be_an_integer() -> None:
    mapping = dual_mapping()
    reconstruction = mapping["reconstruction"]
    assert isinstance(reconstruction, dict)
    reconstruction["phase_retrieval_iterations"] = float("nan")
    with pytest.raises(ValueError, match="must be an integer"):
        AcquisitionConfig.from_mapping(mapping)


@pytest.mark.parametrize("size", [None, [8], [0, 2], [6, True], [8, 6.0], [8, 6, 2]])
def test_reject_malformed_sensor_size(size):
    mapping = dual_mapping()
    mapping["optics"]["image_size_px"] = size
    with pytest.raises(ValueError, match="image_size_px"):
        AcquisitionConfig.from_mapping(mapping)


@pytest.mark.parametrize(("size", "expected"), [(511, 767), ([768, 640], 1152), ([1600, 2048], 3072)])
def test_sensor_dependent_fft_padding(size, expected):
    mapping = dual_mapping()
    mapping["optics"]["image_size_px"] = size
    mapping["reconstruction"]["fft_padding_side"] = "auto"
    cfg = AcquisitionConfig.from_mapping(mapping)
    assert cfg.reconstruction.fft_padding_side == expected
    del mapping["reconstruction"]["fft_padding_side"]
    cfg = AcquisitionConfig.from_mapping(mapping)
    assert cfg.reconstruction.fft_padding_side == (1536 if expected == 1152 else expected)


@pytest.mark.parametrize(("width", "height"), [(8, 5), (5, 8)])
def test_rectangle_uses_measured_pixels_for_retrieval_and_projection(tmp_path, width, height):
    import torch

    from holod3.reconstruction import build_propagation_setup, prepare_minip_images, wavefront_from_arrays

    mapping = dual_mapping()
    mapping["optics"]["image_size_px"] = [width, height]
    mapping["frames"]["minip"] = None
    path = materialize(tmp_path, mapping, stems=("1",))
    cfg = AcquisitionConfig.load(path)
    assert cfg.to_dict()["optics"]["image_size_px"] == [width, height]
    assert cfg.optics.image_shape == (height, width)
    with pytest.raises(ValueError, match="after transforms"):
        cfg.validate_image_contracts()
    primary = np.arange(1, width * height + 1, dtype=np.uint8).reshape(height, width)
    secondary = np.full_like(primary, 20)
    rec, = cfg.frame_records()
    assert cv2.imwrite(str(rec.primary), primary)
    assert cv2.imwrite(str(rec.secondary), secondary)
    assert cfg.validate_image_contracts() == [rec]
    device = torch.device("cpu")
    setup = build_propagation_setup(cfg, device)
    assert setup.phase_forward.shape == setup.phase_inverse.shape == (height, width)
    field = wavefront_from_arrays(cfg, primary, secondary, setup, device)
    assert field.shape == (8, 8)
    np.testing.assert_allclose(field[:height, :width].abs().square(), primary, rtol=5e-7)
    prepare_minip_images(cfg, [rec], tmp_path / "projection", device="cpu")
    assert cv2.imread(str(tmp_path / "projection/1.png"), cv2.IMREAD_UNCHANGED).shape == (height, width)
