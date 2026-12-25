from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from holod3.reconstruction import PropagationSetup
from src.detection.depth_and_slice_fused import add_hybrid_columns
from src.detection.local_focus import SIDE, LocalFocus, contrast_filters, peak_offset
from src.diam.calibration import METHOD, DiameterCalibration
from src.diam.inference import predict_diameter_batch


def make_focus() -> LocalFocus:
    setup = PropagationSetup(
        image_size=SIDE,
        padding_side=SIDE,
        slice_count=20,
        slice_spacing_um=100.0,
        reconstruction_start_um=80000,
        phase_forward=None,
        phase_inverse=None,
        initial_transfer=torch.ones(1),
        slice_transfer=torch.ones(1),
        distortion_coefficients=None,
    )
    return LocalFocus(setup, 0.6328, 10.0, 2)


def test_peak_offset_preserves_bounds_flat_regions_and_ties() -> None:
    offsets = torch.arange(-2, 3)
    scores = torch.stack(
        [
            -(offsets - 0.25).square(),
            torch.tensor([-torch.inf, 5.0, 4, 3, 2]),
            torch.ones(5),
            torch.tensor([1.0, 2, 3, 3, 2]),
            offsets.float(),
        ]
    )
    torch.testing.assert_close(peak_offset(scores, offsets), torch.tensor([0.25, -1.0, 0.0, 0.0, 2.0]))


def test_contrast_ignores_background_and_recovers_disk_radius() -> None:
    weights, radii = contrast_filters(torch.device("cpu"))
    axis = torch.arange(64) - 31.5
    disk = (axis[None, :].square() + axis[:, None].square() >= 12**2).float()
    scores = disk.flatten() @ weights
    torch.testing.assert_close(scores, (disk + 0.1).flatten() @ weights, atol=5e-5, rtol=1e-4)
    assert radii[scores.argmax()] == 12


def test_complex_patch_retention_ties_invalid_scores_and_frame_reset() -> None:
    focus = make_focus()
    origins = torch.tensor([16, 0])
    focus.begin_frame(origins, origins)
    focus.fields[0].fill_(1j)
    focus.fields[1].fill_(0.5)
    scores = torch.tensor([[1.0, float("nan")], [1.0, 2.0]])
    best, _ = focus.select(torch.zeros(4, 64, 64), scores, torch.full((2,), -torch.inf))
    focus.fields.fill_(0.25j)
    focus.select(torch.zeros(2, 64, 64), torch.tensor([[1.0, 3.0]]), best)
    assert torch.all(focus.best_field[0] == 1j) and torch.all(focus.best_field[1] == 0.25j)
    focus.begin_frame(origins, origins)
    with pytest.raises(ValueError, match="finite"):
        focus.refine(torch.tensor([2, 2]), 1, 10)


def test_local_refocus_recovers_signed_subplane_distance_and_focused_crop() -> None:
    focus = make_focus()
    focus.begin_frame(torch.tensor([16, 16]), torch.tensor([16, 16]))
    axis = torch.arange(SIDE) - (SIDE - 1) / 2
    disk = (axis[:, None].square() + axis[None, :].square() > 11**2).double() * 0.6
    # Generate two defocused fields independently with the full carrier in double precision.
    frequency = torch.fft.fftfreq(SIDE, d=10.0, dtype=torch.float64)
    direction = torch.sqrt(1 - 0.6328**2 * (frequency[:, None] ** 2 + frequency[None, :] ** 2))
    distance = torch.tensor([2.3, -1.7], dtype=torch.float64)
    phase = 2 * math.pi * 100 / 0.6328 * distance[:, None, None] * direction
    focus.best_field = torch.fft.ifft2(torch.fft.fft2(disk) * torch.exp(1j * phase)).to(torch.complex64)
    focus.raw_score.fill_(1.0)
    focus.best_radius.fill_(11)
    coarse = torch.tensor([10, 10])
    position, crops = focus.refine(coarse, 1, 20)
    torch.testing.assert_close(position, 10 + distance.float(), atol=0.2, rtol=0.0)
    assert (crops - disk[16:-16, 16:-16].square()).abs().mean() < 0.001
    position, _ = focus.refine(coarse, 10, 10)
    assert torch.equal(position, coarse.float())


def test_refinement_mean_pads_logical_image_edges() -> None:
    focus = make_focus()
    focus.begin_frame(torch.tensor([-12]), torch.tensor([0]))
    focus.best_field.real.copy_(torch.linspace(0.1, 0.9, SIDE)[None, None, :])
    focus.raw_score.fill_(1.0)
    _, crop = focus.refine(torch.tensor([1]), 1, 1)
    torch.testing.assert_close(crop[0, :, :12], crop[0, :, 12:].mean().expand(64, 12))


def test_fractional_position_survives_diameter_fallback() -> None:
    frame = pd.DataFrame(
        [dict(slice=4, slice_refined=3.75, seg_xc=2, seg_yc=3, diameter_um=240, w=32, h=31, slice_diam_pred_um=40)]
    )
    result, count = add_hybrid_columns(
        frame,
        ratio_threshold=0.35,
        min_bbox_side_um=250,
        pixel_pitch_um=10,
        reconstruction_start_um=80000,
        slice_spacing_um=100,
    )
    assert count == 1 and result.loc[0, "final_diameter_um"] == 240
    assert result.loc[0, "z_um"] == 275 and result.loc[0, "depth_um"] == 80275


def test_diameter_calibration_validates_checkpoint_and_monotonicity(tmp_path: Path) -> None:
    table = tmp_path / "cal.json"
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"example")
    table.write_text(
        json.dumps(
            dict(
                method=METHOD,
                weights_sha256=hashlib.sha256(b"example").hexdigest(),
                centers_um=[50, 150],
                bias_um=[1, -1],
            )
        )
    )
    calibration = DiameterCalibration.load(table, weights)
    np.testing.assert_allclose(calibration.correct(np.array([25, 100, 300])), [24.5, 100, 302])
    weights.write_bytes(b"other")
    with pytest.raises(ValueError, match="mismatch"):
        DiameterCalibration.load(table, weights)
    with pytest.raises(ValueError, match="increasing"):
        DiameterCalibration(np.array([50, 150]), np.array([0, 140]))


def test_four_view_inference_respects_batch_and_reports_disagreement() -> None:
    class Corner(torch.nn.Module):
        def forward(self, x):
            assert x.shape == (2, 1, 2, 2) and x.is_contiguous()
            return x[:, 0, 0, 0], torch.ones(2) * 0.1

    table = DiameterCalibration(np.array([1, 4]), np.zeros(2))
    crops = torch.tensor([[[0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    pred, sigma, log, spread = predict_diameter_batch(
        Corner(),
        crops,
        {"log_diam_mean": 0.0, "log_diam_std": 1.0},
        1.0,
        table,
    )
    np.testing.assert_allclose(pred, [(1 + math.e) / 2, 1])
    np.testing.assert_allclose(spread, [math.sqrt(0.26), 0.1])
    np.testing.assert_allclose(sigma, pred * spread)
    np.testing.assert_allclose(log, np.log(pred))


@pytest.mark.parametrize("name", ["refined", "refined-torch"])
def test_refined_presets_are_opt_in_and_forwarded(tmp_path: Path, name: str) -> None:
    path = tmp_path / "dummy"
    path.touch()
    config = PipelineConfig.preset(name).with_models(yolo=str(path), depth_primary=str(path), diameter=str(path))
    cmd = HoloD3Pipeline(config).build_command(
        acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path / "run"
    )
    assert "--local-refinement" in cmd and "--no-depth-router" in cmd
    assert cmd[cmd.index("--depth-slice-step") + 1] == "4"
    assert Path(cmd[cmd.index("--diameter-calibration") + 1]).is_file()
    assert not PipelineConfig.preset("production").reconstruction.local_refinement
    mapping = config.to_dict()
    mapping["reconstruction"]["crop_size"] = 32
    with pytest.raises(ValueError, match="64 px"):
        PipelineConfig.from_mapping(mapping)


def test_pipeline_evaluation_compares_relative_physical_depth(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from src.evaluation.evaluate_pipeline import evaluate

    labels = tmp_path / "truth"
    labels.mkdir()
    pd.DataFrame(
        [
            dict(
                frame=0,
                particle_id=1,
                file="one.png",
                x_px=2,
                y_px=3,
                z_um=25.0,
                z_slice=0.25,
                diameter_um=30,
                diameter_px=3,
            )
        ]
    ).to_csv(labels / "particles.csv", index=False)
    pd.DataFrame([dict(frame=0, particle_id=1, bbox_x0=1, bbox_y0=2, bbox_x1=4, bbox_y1=5, bbox_w=3, bbox_h=3)]).to_csv(
        labels / "xy_rois.csv", index=False
    )
    prediction = pd.DataFrame(
        [dict(frame=0, xc=2, yc=3, x1=1, y1=2, x2=4, y2=5, w=3, h=3, slice=1, conf=0.8, depth_um=80025)]
    )
    csv = tmp_path / "particles.csv"
    prediction.to_csv(csv, index=False)
    matched, _ = evaluate(tmp_path, csv, 8, 100)
    assert matched.loc[0, "depth_error_um"] == -25
    prediction["slice_refined"] = 1.25
    prediction.to_csv(csv, index=False)
    matched, summary = evaluate(tmp_path, csv, 8, 100)
    assert matched.loc[0, "depth_error_um"] == 0
    assert summary["predicted_z_source"] == "one_based_slice_refined"
    prediction["slice_refined"] = 1.0
    prediction["z_um"] = 25
    prediction.to_csv(csv, index=False)
    matched, summary = evaluate(tmp_path, csv, 8, 100)
    assert matched.loc[0, "depth_error_um"] == 0
    assert summary["predicted_z_source"] == "z_um"
    with pytest.raises(ValueError, match="frame_z_um"):
        evaluate(tmp_path, csv, 8, 100, frame_corrected=True)
    prediction["frame_z_um"] = 29
    prediction["frame_diameter_um"] = 32
    prediction["final_diameter_um"] = 28
    prediction.to_csv(csv, index=False)
    original, _ = evaluate(tmp_path, csv, 8, 100)
    adjusted, summary = evaluate(tmp_path, csv, 8, 100, frame_corrected=True)
    assert original.loc[0, "depth_error_um"] == 0
    assert original.loc[0, "final_diameter_error_um"] == -2
    assert adjusted.loc[0, "depth_error_um"] == 4
    assert adjusted.loc[0, "final_diameter_error_um"] == 2
    assert summary["predicted_z_source"] == "frame_z_um"
    assert summary["predicted_diameter_source"] == "frame_diameter_um"
    with pytest.raises(ValueError, match="rim_z_um"):
        evaluate(tmp_path, csv, 8, 100, rim_corrected=True)
    with pytest.raises(ValueError, match="one correction"):
        evaluate(tmp_path, csv, 8, 100, rim_corrected=True, frame_corrected=True)
    prediction["rim_z_um"] = 21
    prediction["rim_diameter_um"] = 31
    prediction.to_csv(csv, index=False)
    corrected, summary = evaluate(tmp_path, csv, 8, 100, rim_corrected=True)
    assert corrected.loc[0, "depth_error_um"] == -4
    assert corrected.loc[0, "final_diameter_error_um"] == 1
    assert summary["predicted_z_source"] == "rim_z_um"
    assert summary["predicted_diameter_source"] == "rim_diameter_um"
    prediction["rim_diameter_um"] = 0
    prediction.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="positive"):
        evaluate(tmp_path, csv, 8, 100, rim_corrected=True)


def test_small_bbox_emphasis_is_limited_to_flagged_rows() -> None:
    focus = make_focus()
    origins = torch.tensor([16, 16])
    focus.begin_frame(origins, origins, torch.tensor([True, False]))
    focus.fields.zero_()
    axis = torch.arange(64) - 31.5
    disk = (axis[:, None].square() + axis[None, :].square() >= 4**2).float()
    scores = torch.full((1, 2), 1.5)
    selected, _ = focus.select(disk.expand(2, -1, -1), scores, torch.full((2,), -torch.inf))
    torch.testing.assert_close(selected[0] - 1.5, 2 * (selected[1] - 1.5))
    torch.testing.assert_close(focus.raw_score, scores[0])
    torch.testing.assert_close(focus.best_radius, torch.tensor([4.0, 4.0]))


@pytest.mark.parametrize("name", ["refined-area", "refined-area-torch"])
def test_area_preset_uses_single_pass_and_supports_custom_weights(tmp_path: Path, name: str) -> None:
    config = PipelineConfig.preset(name)
    assert config.reconstruction.local_refinement and config.reconstruction.diameter_calibration is None
    assert config.models.diameter == "models/experimental/diameter-area.pt"
    assert config.runtime.strict_backend == (name == "refined-area")
    override = config.with_models(diameter=str(tmp_path / "custom.pt"))
    assert override.model_paths()["diameter"] == tmp_path / "custom.pt"


def test_area_checkpoint_predicts_equivalent_diameter_and_scale(tmp_path: Path) -> None:
    from src.diam.model import AREA_FORMAT, AreaDiameterNet, load_model, save_model_checkpoint

    weights = tmp_path / "area.pt"
    model = AreaDiameterNet().eval()
    norm = {"log_diam_mean": math.log(model.reference_um), "log_diam_std": 1.0}
    save_model_checkpoint(weights, model, {}, 1, {}, norm, 1.2)
    loaded, restored, scale, ckpt = load_model(weights, torch.device("cpu"))
    assert ckpt["checkpoint_format"] == AREA_FORMAT and isinstance(loaded, AreaDiameterNet)
    x = torch.zeros(2, 64, 64)
    with torch.inference_mode():
        _, raw, logits = model.measurement(x[:, None])
        expected = (logits.sigmoid().sum((1, 2)) / math.pi).sqrt() * 80
    pred, sigma, _, _ = predict_diameter_batch(loaded, x, restored, scale)
    np.testing.assert_allclose(pred, expected.numpy(), rtol=1e-6)
    np.testing.assert_allclose(sigma, raw.numpy() * 1.2, rtol=1e-6)


def _local_inputs(tmp_path: Path, monkeypatch, *, phase: bool, nframes: int = 2):
    import cv2
    import yaml

    from src.detection import depth_and_slice_fused as core
    from src.diam.model import AreaDiameterNet, PhaseAreaDiameterNet

    (tmp_path / "images").mkdir()
    for i in range(nframes):
        image = np.full((64, 64), 128, dtype=np.uint8)
        image[27:37, 27:37] = 10
        assert cv2.imwrite(str(tmp_path / "images" / f"{i}.png"), image)
    config = tmp_path / "acquisition.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "focus",
                "description": "local test images",
                "mode": "single_gabor",
                "frames": {"primary_holograms": "images", "minip": None},
                "optics": {
                    "wavelength_um": 0.6328,
                    "pixel_pitch_um": 10.0,
                    "image_size_px": 64,
                    "reconstruction_start_um": 200.0,
                    "slice_spacing_um": 100.0,
                    "slice_count": 6,
                    "phase_retrieval_distance_um": None,
                },
                "reconstruction": {"phase_retrieval_iterations": 0, "fft_padding_side": 96, "minip_slice_step": 1},
                "calibration": {"secondary_distortion_coefficients": None},
                "transforms": {"primary": [], "minip": []},
            }
        )
    )
    source = tmp_path / "input.csv"
    pd.DataFrame(
        [
            dict(
                frame=i,
                file=f"{i}.png",
                seg_xc=32,
                seg_yc=32,
                diameter_um=50,
                xc=32,
                yc=32,
                conf=0.8,
                diameter_method="fallback",
                x1=30,
                y1=30,
                x2=34,
                y2=34,
                w=4,
                h=4,
            )
            for i in range(2)
        ]
    ).to_csv(source, index=False)

    class Score(torch.nn.Module):
        def forward(self, image, cond):
            return image.mean((1, 2, 3))

    info = {
        "model_backend": "torch",
        "input_mode": "raw_diam_scalar",
        "mask_radius_diam_scale": 2.0,
        "mask_min_radius_px": 1.0,
        "mask_softness_px": 3.0,
    }
    monkeypatch.setattr(core, "load_depth_model", lambda *a: (Score(), info))
    monkeypatch.setattr(core, "optimize_model_backend", lambda model, *a: (model, 0.0))
    area = (PhaseAreaDiameterNet() if phase else AreaDiameterNet()).eval()
    norm = {"log_diam_mean": math.log(area.reference_um), "log_diam_std": 1.0}
    monkeypatch.setattr(core, "load_slice_model", lambda *a: (area, norm, 1.0, {}))
    return config, source


@pytest.mark.parametrize(
    "scorer,phase", [("focus", False), ("radial", False), ("complex", False), ("complex", True), ("radial", True)],
)
def test_local_core_preserves_filtered_rows_and_stream_equivalence(
    tmp_path: Path, monkeypatch, scorer: str, phase: bool,
) -> None:
    import sys

    from src.detection import depth_and_slice_fused as core
    from src.diam.model import PHASE_AREA_FORMAT

    config, source = _local_inputs(tmp_path, monkeypatch, phase=phase)
    extra = []
    if scorer != "focus":
        from src.depth.radial import RadialRanker, save_radial_checkpoint

        checkpoint = tmp_path / "radial.pt"
        save_radial_checkpoint(checkpoint, RadialRanker(width=16), 4)
        if scorer == "complex":
            from holod3.artifacts import sha256_file
            from src.depth.complex import SpatialRefiner, save_complex_checkpoint

            combined = tmp_path / "combined.pt"
            save_complex_checkpoint(
                combined, checkpoint, SpatialRefiner(), expected_radial_sha256=sha256_file(checkpoint), margin=2.5,
            )
            checkpoint = combined
        extra = ["--depth-scorer", scorer, "--depth-checkpoint", str(checkpoint)]
    from importlib.util import find_spec

    outputs = []
    modes = [(True, False, "pandas"), (False, False, "pandas"), (True, True, "pandas"), (False, True, "pandas")]
    if phase and scorer == "complex" and find_spec("polars"):
        modes += [(True, True, "polars"), (False, True, "polars")]
    baseline = None
    for stream, final_only, backend in modes:
        run = tmp_path / f"stream-{stream}-final-only-{final_only}-{backend}"
        final = run / "particles.csv"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(core.__file__),
                "--run-dir",
                str(run),
                "--input",
                str(source),
                "--final-output",
                str(final),
                "--acquisition-config",
                str(config),
                "--only-file",
                "1.png",
                "--device",
                "cpu",
                "--model-backend",
                "torch",
                "--diam-model-backend",
                "torch",
                "--slice-step",
                "4",
                "--slice-block",
                "2",
                "--local-refinement",
                "--no-depth-router",
                "--recenter-on-slice",
                "--no-fuse-ifft-normalization",
                "--no-depth-cuda-graphs",
                *extra,
                *(["--stream-csv-writes", "--stream-write-chunk-frames", "1"] if stream else []),
                *(["--final-only"] if final_only else []),
                *(["--particle-csv-backend", backend] if backend != "pandas" else []),
            ],
        )
        if phase and scorer != "complex":
            with pytest.raises(ValueError, match="requires complex depth"):
                core.main()
            return
        core.main()
        outputs.append(pd.read_csv(final))
        report = json.loads((run / "fused_depth_slice_metrics.json").read_text())
        assert report["small_bbox_contrast_count"] == int(scorer == "focus") and report["depth_crops_scored"] == 3
        assert report["intermediate_csv_written"] is not final_only
        assert report["particle_csv_backend"] == backend
        assert report["particle_csv_polars_rows"] == int(backend == "polars")
        if backend == "pandas" and final_only and stream:
            baseline = final.read_bytes()
        if backend == "polars":
            assert final.read_bytes() == baseline
        for field, name in (("depth_output", "tracks_with_diam_depth.csv"), ("slice_output", "tracks_with_estdepth_slice_diameter.csv")):
            assert (report[field] is None) is final_only
            assert (run / name).exists() is not final_only
        if scorer == "complex":
            if phase:
                assert report["diameter_estimator"] == PHASE_AREA_FORMAT
                assert outputs[-1].slice_diam_estimator.tolist() == [PHASE_AREA_FORMAT]
            assert report["depth_model"]["arch"] == "complex_depth_v1"
            assert report["complex_candidates_scored"] == 1 and report["complex_candidates_switched"] == 0
            assert report["local_planes_per_particle"] == 0
            assert outputs[-1].depth_candidate_rank.tolist() == [1]
            assert outputs[-1].depth_quality_score.between(0, 1).all()
            assert outputs[-1].depth_method.tolist() == ["radial_complex"]
        if scorer == "radial":
            assert report["depth_model"]["arch"] == "radial_depth_v1"
            assert outputs[-1].depth_method.tolist() == ["radial_rank_local_gradient"]
    for frame in outputs[1:]:
        pd.testing.assert_frame_equal(outputs[0], frame, check_exact=True)
    assert outputs[0].frame.tolist() == [1]
    row = outputs[0].iloc[0]
    assert 1 <= row.slice_refined <= 6 and row.slice == round(row.slice_refined)
    assert row.z_um == pytest.approx((row.slice_refined - 1) * 100)
    assert row.depth_um == pytest.approx(200 + row.z_um) and row.final_diameter_um > 0


@pytest.mark.parametrize(
    "frame_batch,final_only,backend",
    [(False, False, "pandas"), (True, True, "pandas"), (True, False, "polars")],
)
def test_streaming_preserves_complete_frames_and_partial_chunks(tmp_path, monkeypatch, frame_batch, final_only, backend):
    from src.detection import depth_and_slice_fused as core

    if backend == "polars":
        pytest.importorskip("polars")
    config, source = _local_inputs(tmp_path, monkeypatch, phase=False, nframes=3)
    rows = pd.read_csv(source).iloc[[0, 1, 0, 1, 0, 1]].reset_index(drop=True)
    rows["row_id"] = np.arange(len(rows))
    rows["frame"] = [2, 0, 1, 0, 1, 0]
    rows["file"] = rows["frame"].astype(str) + ".png"
    rows["seg_xc"] = [32, 29, 33, 31, 34, 30]
    rows["diameter_um"] = [48, 51, 64, 47, 55, 60]
    rows["annotation"] = ["test", "a,b", "line\nbreak", "", 'quote"', "10 μm"]
    rows.to_csv(source, index=False)
    writes = []
    original = core.AsyncCsvWriter.write

    def capture(self, item):
        ids = item["final"]["row_id"].tolist()
        for table in item.values():
            assert table["row_id"].tolist() == ids
            assert table.index.equals(pd.RangeIndex(len(ids)))
        writes.append(ids)
        original(self, item)

    monkeypatch.setattr(core.AsyncCsvWriter, "write", capture)
    expected = None
    for size in (None, 1, 2, 3, 8):
        run = tmp_path / str(size)
        writes.clear()
        core.main([
            "--run-dir", str(run), "--input", str(source), "--final-output", str(run / "particles.csv"),
            "--acquisition-config", str(config), "--device", "cpu", "--model-backend", "torch",
            "--diam-model-backend", "torch", "--no-depth-router", "--no-depth-cuda-graphs",
            "--no-fuse-ifft-normalization", "--no-reuse-depth-crops", "--slice-block", "2",
            "--diam-batch-size", "2", "--recenter-on-slice", "--particle-csv-backend", backend,
            *([] if frame_batch else ["--no-slice-diam-frame-batch"]),
            *(["--final-only"] if final_only else []),
            *(["--stream-csv-writes", "--stream-write-chunk-frames", str(size)] if size else []),
        ])
        files = {p.name: p.read_bytes() for p in run.glob("*.csv")}
        assert len(files) == (1 if final_only else 3)
        order = [[1, 3, 5], [2, 4], [0]]
        if size is None:
            expected = files
            assert not writes
        else:
            assert writes == [sum(order[i : i + size], []) for i in range(0, len(order), size)]
            assert files == expected
        out = pd.read_csv(run / "particles.csv")
        assert out["row_id"].tolist() == [1, 3, 5, 2, 4, 0]
        np.testing.assert_array_equal(out["orig_seg_xc"], rows.loc[out["row_id"], "seg_xc"])
        assert np.isfinite(out["slice_diam_pred_um"]).all()


def test_final_only_requires_output(tmp_path: Path, capsys):
    from src.detection.depth_and_slice_fused import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--run-dir", str(tmp_path), "--acquisition-config", "unused.yaml", "--final-only"])
    assert "--final-only requires --final-output" in capsys.readouterr().err


def test_async_failure_unblocks_full_queue(tmp_path: Path, monkeypatch):
    import queue

    from src.detection.depth_and_slice_fused import AsyncCsvWriter

    writer = AsyncCsvWriter({"final": tmp_path / "result.csv"}, max_queue=1)
    writer.close()
    cause = OSError("no space")
    waits = []

    def failed_put(value, *, timeout):
        waits.append(timeout)
        writer.error = cause
        raise queue.Full

    monkeypatch.setattr(writer.queue, "put", failed_put)
    with pytest.raises(RuntimeError, match="CSV writer") as exc:
        writer.close()
    assert exc.value.__cause__ is cause and len(waits) == 1
    with pytest.raises(RuntimeError, match="CSV writer"):
        writer.write({"final": pd.DataFrame()})
    assert len(waits) == 1
