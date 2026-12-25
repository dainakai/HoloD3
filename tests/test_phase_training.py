"""Training data integrity, signed field encoding and phase diameter checkpoint integration."""

from __future__ import annotations

import math
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from holod3.artifacts import sha256_file
from scripts import train_axial_correction as axial
from scripts.train_phase_diameter import augment, decode, initialize, load_examples, objective, train, verify_sources
from src.depth.axial import load_axial_checkpoint
from src.depth.complex import SpatialRefiner, save_complex_checkpoint
from src.depth.radial import RadialRanker, save_radial_checkpoint
from src.diam.model import AreaDiameterNet, PhaseAreaDiameterNet, load_model, save_model_checkpoint


def test_phase_encoding_and_warm_start(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.prepare_phase_diameter import encode_crops

    torch.manual_seed(4816)
    raw = torch.randint(1, 256, (3, 3, 64, 64), dtype=torch.uint8)
    raw[:, 0, :10] = 0
    images = decode(raw)
    assert images[:, 1:].min() < 0 < images[:, 1:].max()
    torch.testing.assert_close(encode_crops(images), raw, rtol=0, atol=0)
    with pytest.raises(ValueError, match="finite phase"):
        encode_crops(images[:, :1])
    net = AreaDiameterNet().eval()
    path = tmp_path / "area.pt"
    save_model_checkpoint(path, net, {}, 0, {}, {}, 1)
    phase = initialize(path).eval()
    with torch.inference_mode():
        for a, b in zip(net.measurement(images[:, :1]), phase.measurement(images), strict=True):
            torch.testing.assert_close(a, b, atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("step", range(8))
def test_augment_keeps_field_and_occupancy_aligned(step: int) -> None:
    torch.manual_seed(48 + step)
    raw = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    raw[:, 1:] = 128
    raw[:, :, 17, 38] = torch.tensor([255, 248, 8])
    target = torch.tensor([[35.0, 38.0, 17.0, 100.0], [35.0, 38.0, 17.0, -1500.0]])
    images, disk = augment(raw, target, step)
    idx = images[:, 0].flatten(1).argmax(1)
    assert torch.equal(idx, images[:, 1].flatten(1).argmax(1))
    assert torch.equal(idx, images[:, 2].flatten(1).argmin(1))
    assert torch.equal((idx // 256) * 16 + idx % 64 // 4, disk.flatten(1).argmax(1))
    model = PhaseAreaDiameterNet()
    loss = objective(model.measurement(images), target, disk)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_axial_augmentation_conserves_the_target_and_ignores_distant_peaks() -> None:
    raw = torch.full((5, 3, 64, 64), 128, dtype=torch.uint8)
    raw[:, 1] = 188
    info = torch.zeros(5, 4)
    target = torch.zeros(5, 2)
    x, v, y = axial.augment(raw, info, target, 1, axial.phase_kernel(torch.device("cpu")))
    torch.testing.assert_close(x[:, 0], torch.full_like(x[:, 0], 0.25))
    assert not target.any() and not info.any() and 0 < y[:, 0].abs().max() <= 160
    torch.testing.assert_close(v[:, 0] * 800, -y[:, 0])
    target[:, 0] = 801
    assert axial.objective((torch.ones(5), torch.ones(5)), target) == 0
    target[0, 0] = 360
    assert axial.objective((torch.full((5,), 360.0), torch.zeros(5)), target).item() == pytest.approx(0.1)


def test_cpu_preparation_fit_and_split_guards(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.prepare_phase_diameter import extract

    torch.manual_seed(7827)
    rng = np.random.default_rng(914)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for frame in range(2):
            image = rng.integers(5, 180, (80, 80), dtype=np.uint8)
            assert cv2.imwrite(str(tmp_path / name / f"{frame}.png"), image)
    config = dict(
        schema_version=1,
        name="test-phase",
        description="",
        mode="dual_phase_retrieval",
        frames=dict(primary_holograms="a", secondary_holograms="b", minip=None),
        optics=dict(
            wavelength_um=0.6328,
            pixel_pitch_um=10.0,
            image_size_px=80,
            reconstruction_start_um=80200.0,
            slice_spacing_um=100.0,
            slice_count=126,
            phase_retrieval_distance_um=33050.0,
        ),
        reconstruction=dict(phase_retrieval_iterations=1, fft_padding_side=128, minip_slice_step=2),
        calibration=dict(secondary_distortion_coefficients=None),
        transforms=dict(primary=[], secondary=[], minip=[]),
    )
    (tmp_path / "acquisition.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    root = tmp_path / "truth"
    root.mkdir()
    pd.DataFrame(dict(frame=[0, 1], particle_id=1, x_px=9.0, y_px=13.5, diameter_um=80.0, z_um=1000.0)).to_csv(
        root / "particles.csv", index=False
    )
    pd.DataFrame(
        dict(frame=[0, 1], particle_id=1, bbox_x0=5, bbox_y0=9, bbox_x1=13, bbox_y1=17, bbox_w=8, bbox_h=8)
    ).to_csv(root / "xy_rois.csv", index=False)
    rois = tmp_path / "roi.csv"
    pd.DataFrame(
        dict(
            frame=[0, 0, 1, 1],
            file=["0.png", "0.png", "1.png", "1.png"],
            w=8,
            h=8,
            xc=[59, 9, 59, 9],
            yc=13.5,
            seg_xc=[59, 9, 59, 9],
            seg_yc=13.5,
            diameter_um=80.0,
            diameter_method="measured",
            conf=0.8,
        )
    ).to_csv(rois, index=False)
    splits = tmp_path / "splits.csv"
    splits.write_text("frame,split\n0,train\n1,valid\n", encoding="utf-8")
    radial = tmp_path / "rank.pt"
    depth = tmp_path / "complex.pt"
    save_radial_checkpoint(radial, RadialRanker(width=16), 12)
    save_complex_checkpoint(depth, radial, SpatialRefiner(), expected_radial_sha256=sha256_file(radial), margin=2.5)
    output = tmp_path / "phase"
    args = Namespace(
        dataset=tmp_path,
        rois=rois,
        splits=splits,
        output=output,
        depth_checkpoint=depth,
        device="cpu",
        slice_step=12,
        max_candidates=3,
        cache_mib=8,
        fused_radial_reductions=False,
    )
    extract(args)
    manifest = output / "manifest.csv"
    files, digest = verify_sources([manifest], [])
    assert digest == sha256_file(depth)
    x, targets = load_examples(files["train"])
    assert x.shape == (1, 3, 64, 64) and x.dtype == torch.uint8
    torch.testing.assert_close(targets[0, :3], torch.tensor([80.0, 32.0, 31.5]))
    with np.load(files["train"][0][0], allow_pickle=False) as data:
        np.testing.assert_array_equal(data["detection_index"], [1])
    with pytest.raises(ValueError, match="reused"):
        verify_sources([manifest], [manifest])
    fit = tmp_path / "model"
    train(
        Namespace(
            manifests=[manifest],
            exclude_manifests=[],
            initial=None,
            batch=2,
            steps=3,
            eval_every=2,
            seed=901,
            lr=0.0003,
            device="cpu",
            output=fit,
            fp32_steps=1,
        )
    )
    net, norm, factor, info = load_model(fit / "best.pt", torch.device("cpu"))
    assert isinstance(net, PhaseAreaDiameterNet) and info["epoch"] in (0, 2, 3)
    assert math.isfinite(factor) and factor > 0 and norm["log_diam_std"] == 1
    assert len((fit / "curve.jsonl").read_text().splitlines()) == 3
    raw, features, labels, limits = axial.load_axial_examples(files["train"])
    torch.testing.assert_close(raw, x)
    torch.testing.assert_close(labels[:, 0], -targets[:, 3])
    assert torch.isfinite(features).all() and limits[0, 0] <= 0 <= limits[0, 1]
    fit_args = Namespace(
        manifests=[manifest], exclude_manifests=[], output=tmp_path / "axial", batch=2, steps=3, eval_every=2,
        seed=211, lr=0.0014, device="cpu", fp32_steps=1,
    )
    axial.train(fit_args)
    parent = dict(depth_path=depth, slice_step=12, max_candidates=3)
    correction = fit_args.output / "best.pt"
    axial_net = load_axial_checkpoint(correction, torch.device("cpu"), **parent)
    assert len((fit_args.output / "curve.jsonl").read_text().splitlines()) == 3
    shift = axial_net.predict(decode(raw), features).clamp(limits[:, 0], limits[:, 1])
    corrected = tmp_path / "corrected"
    extract(Namespace(**(vars(args) | dict(output=corrected, axial_correction=correction))))
    fit_args.manifests = [corrected / "manifest.csv"]
    parts, _ = verify_sources(fit_args.manifests, [])
    _, adjusted = load_examples(parts["train"])
    torch.testing.assert_close(adjusted[:, 3], targets[:, 3] + shift, atol=0.001, rtol=0)
    with pytest.raises(ValueError, match="uncorrected"):
        axial.train(fit_args)
    with pytest.raises(ValueError, match="fresh phase"):
        axial.load_axial_examples(parts["train"])
    mixed = pd.read_csv(corrected / "manifest.csv")
    mixed.loc[0, "axial_sha256"] = ""
    mixed.to_csv(corrected / "manifest.csv", index=False)
    with pytest.raises(ValueError, match="same depth"):
        verify_sources(fit_args.manifests, [])
    repeated = pd.read_csv(manifest)
    repeated.loc[1, "secondary_sha256"] = repeated.loc[0, "primary_sha256"]
    repeated.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="reused"):
        verify_sources([manifest], [])
    splits.write_text("frame,split\n0,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train or valid"):
        extract(args)
