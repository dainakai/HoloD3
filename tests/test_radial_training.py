from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from scripts.train_radial_depth import load_profiles, ranking_loss, read_manifests, train
from src.depth.radial import load_radial_checkpoint


def example(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    np.savez(
        path,
        planes=np.array([0, 4, 8, 12, 14], dtype=np.int32),
        x=rng.random((2, 5, 64)).astype(np.float16),
        cond=rng.random((2, 8)).astype(np.float32),
        z=np.array([220, 1499], dtype=np.float32),
        d=np.array([40, 140], dtype=np.float32),
    )


def make_manifest(root: Path) -> Path:
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "primary_sha256", "profile", "rows", "profile_sha256"])
        for k, split in enumerate(["train", "valid"]):
            path = root / f"{k}.npz"
            example(path, 10 + k)
            writer.writerow([split, str(k) * 64, path.name, 2, sha256_file(path)])
    return manifest


def test_training_requires_disjoint_frames_and_unchanged_examples(tmp_path: Path) -> None:
    manifest = make_manifest(tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifests([manifest, manifest])
    frame = pd.read_csv(manifest, dtype=str)
    frame.loc[1, "primary_sha256"] = frame.loc[0, "primary_sha256"]
    frame.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifests([manifest])
    frame.loc[1, "split"] = "test"
    frame.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Unexpected split"):
        read_manifests([manifest])
    (tmp_path / "0.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="modified profile"):
        read_manifests([manifest])


def test_training_grid_preserves_endpoint_and_loss_prefers_truth(tmp_path: Path) -> None:
    path = tmp_path / "frame.npz"
    example(path, 8)
    x, _, target, levels = load_profiles([(path, 2)], 8)
    assert x.shape == (2, 3, 64)
    torch.testing.assert_close(levels, torch.tensor([0.0, 800.0, 1400.0]))
    good = torch.zeros(2, 3, 2)
    good[0, 0, 0] = good[1, -1, 0] = 4
    bad = good.flip(1)
    args = (target[:, 0], target[:, 1], levels, 200)
    assert ranking_loss(good, *args) < ranking_loss(bad, *args)


def test_fit_and_export_on_cpu(tmp_path: Path) -> None:
    args = argparse.Namespace(
        manifest=[make_manifest(tmp_path)],
        output=tmp_path / "result",
        steps=4,
        batch=2,
        width=16,
        slice_step=8,
        device="cpu",
        seed=8,
    )
    train(args)
    model, info = load_radial_checkpoint(
        args.output / "best.pt", torch.device("cpu"), slice_step=8, pixel_pitch_um=10, slice_spacing_um=100
    )
    assert model.context and info["width"] == 16
    assert (args.output / "best.json").is_file()
    frames = pd.read_csv(args.output / "best.frames.csv", dtype=str)
    assert frames.primary_sha256.tolist() == ["0" * 64, "1" * 64]
    assert frames.split.tolist() == ["train", "valid"]
    assert (frames.radial_sha256 == sha256_file(args.output / "best.pt")).all()
    with pytest.raises(FileExistsError):
        train(args)


def tiny_acquisition(tmp_path: Path, slices: int = 10) -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    import cv2
    import yaml

    (tmp_path / "images").mkdir()
    (tmp_path / "truth").mkdir()
    data = {
        "schema_version": 1,
        "name": "training-example",
        "description": "Two independent labelled frames",
        "mode": "single_gabor",
        "frames": {"primary_holograms": "images", "minip": None},
        "optics": {
            "wavelength_um": 0.6328,
            "pixel_pitch_um": 10.0,
            "image_size_px": 64,
            "reconstruction_start_um": 200.0,
            "slice_spacing_um": 100.0,
            "slice_count": slices,
            "phase_retrieval_distance_um": None,
        },
        "reconstruction": {"phase_retrieval_iterations": 0, "fft_padding_side": 96, "minip_slice_step": 1},
        "calibration": {"secondary_distortion_coefficients": None},
        "transforms": {"primary": [], "minip": []},
    }
    (tmp_path / "acquisition.yaml").write_text(yaml.safe_dump(data))
    for i in range(2):
        image = np.full((64, 64), 100 + i, dtype=np.uint8)
        image[24:40, 24:40] = 20
        assert cv2.imwrite(str(tmp_path / "images" / f"{i}.png"), image)
    particles = pd.DataFrame(
        dict(frame=[0, 1], particle_id=1, x_px=32.0, y_px=32.0, z_um=[510.0, 995.0], diameter_um=160)
    )
    particles.to_csv(tmp_path / "truth/particles.csv", index=False)
    particles[["frame", "particle_id"]].assign(
        bbox_x0=24, bbox_y0=24, bbox_x1=40, bbox_y1=40, bbox_w=16, bbox_h=16
    ).to_csv(tmp_path / "truth/xy_rois.csv", index=False)
    particles[["frame"]].assign(
        file=["0.png", "1.png"],
        xc=32,
        yc=32,
        seg_xc=32,
        seg_yc=32,
        diameter_um=150,
        diameter_method="area",
        conf=0.5,
        w=16,
        h=16,
    ).to_csv(tmp_path / "roi.csv", index=False)
    splits = tmp_path / "split.csv"
    splits.write_text("frame,split\n0,train\n1,valid\n")


def test_prepare_profiles_tiny_acquisition(tmp_path: Path) -> None:
    tiny_acquisition(tmp_path)
    from scripts.prepare_radial_profiles import extract

    splits = tmp_path / "split.csv"
    output = tmp_path / "profiles"
    extract(tmp_path, tmp_path / "roi.csv", splits, output, torch.device("cpu"))
    profiles = read_manifests([output / "manifest.csv"])
    x, cond, y, levels = load_profiles(profiles["valid"], 8)
    assert x.shape == (1, 3, 64) and cond.shape == (1, 8)
    assert levels.tolist() == [0, 800, 900]
    assert y.tolist() == [[995.0, 160.0]]


def test_prepare_and_train_complex_from_radial_profiles(tmp_path: Path) -> None:
    tiny_acquisition(tmp_path, slices=97)
    from scripts.prepare_complex_profiles import extract as prepare_complex
    from scripts.prepare_radial_profiles import extract
    from scripts.train_complex_depth import train as train_complex
    from scripts.train_complex_depth import verify_sources
    from src.depth.complex import load_complex_checkpoint
    from src.depth.radial import RadialRanker, save_radial_checkpoint

    device = torch.device("cpu")
    profiles, examples = tmp_path / "profiles", tmp_path / "complex"
    # These training particles affect the simulated wavefront but have no
    # separate detection target. Only the original ROI contributes a match.
    truth = tmp_path / "truth/particles.csv"
    hidden = pd.DataFrame(
        dict(frame=0, particle_id=np.arange(10, 19), x_px=32.0, y_px=32.0, diameter_um=40, z_um=np.arange(9) * 1200)
    )
    pd.concat([pd.read_csv(truth), hidden], ignore_index=True).to_csv(truth, index=False)
    extract(tmp_path, tmp_path / "roi.csv", tmp_path / "split.csv", profiles, device)
    radial = tmp_path / "radial.pt"
    save_radial_checkpoint(radial, RadialRanker(width=8), 12)
    digest = sha256_file(radial)
    parent = radial.with_suffix(".frames.csv")
    upstream = pd.DataFrame(dict(radial_sha256=digest, primary_sha256=["e" * 64, "a" * 64], split=["train", "valid"]))
    upstream.to_csv(parent, index=False)
    prepare_complex(tmp_path, profiles / "manifest.csv", radial, examples, device, 12)
    manifest = examples / "manifest.csv"
    with np.load(examples / "000000.npz") as part:
        assert part["geometry"].shape == (1, 3, 3)
        assert (part["geometry"][0, :, 2] == 40).sum() >= 2
        assert part["x"].shape == (1, 3, 2, 64, 64)
        assert part["x"].dtype == np.uint8
        assert np.all(np.diff(np.sort(part["coarse"], axis=1), axis=1) > 1600)
        np.testing.assert_array_equal(part["centres"], [[0.125, 0.125, 0.5, 0.5]])
    with np.load(examples / "000001.npz") as part:
        assert "geometry" not in part
        np.testing.assert_array_equal(part["target"], [[995.0, 160.0]])
    args = argparse.Namespace(
        manifest=[manifest], radial=radial, output=tmp_path / "fit", steps=2, batch=3, device="cpu", seed=9, margin=3.25
    )
    train_complex(args)
    _, refiner, info = load_complex_checkpoint(
        args.output / "best.pt", device, slice_step=12, pixel_pitch_um=10, slice_spacing_um=100, wavelength_um=0.6328
    )
    assert not refiner.scan and info["radial_source_sha256"] == digest and info["margin"] == 3.25
    with pytest.raises(FileExistsError):
        train_complex(args)
    frames = pd.read_csv(manifest, dtype=str)
    for prior, current in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        frame = upstream.copy()
        frame.loc[prior, "primary_sha256"] = frames.loc[current, "primary_sha256"]
        frame.to_csv(parent, index=False)
        if prior == current == 1:
            verify_sources([manifest], parent, digest)
        else:
            with pytest.raises(ValueError, match="reused"):
                verify_sources([manifest], parent, digest)
    upstream.to_csv(parent, index=False)
    with pytest.raises(ValueError, match="checkpoint"):
        verify_sources([manifest], parent, "b" * 64)
    frames.loc[0, "radial_sha256"] = "c" * 64
    frames.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="different radial"):
        verify_sources([manifest], parent, digest)
    (tmp_path / "images/1.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Acquisition or profile changed"):
        prepare_complex(tmp_path, profiles / "manifest.csv", radial, tmp_path / "other", device, 12)
