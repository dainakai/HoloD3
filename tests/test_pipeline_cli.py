from __future__ import annotations

import hashlib
import json
import shlex
import shutil
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from holod3 import __version__
from holod3.acquisition import AcquisitionConfig
from holod3.cli import main
from holod3.config import PipelineConfig
from holod3.pipeline import HoloD3Pipeline
from src.pipeline import run_pipeline_fused
from src.pipeline.run_pipeline_fused import add_checkpoint_provenance, mark_intermediate_metrics


def test_cli_version_matches_package(capsys: object) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"HoloD3 {__version__}"  # type: ignore[attr-defined]


def make_gabor_acquisition(tmp_path: Path) -> Path:
    image_dir = tmp_path / "holograms"
    image_dir.mkdir()
    assert cv2.imwrite(str(image_dir / "frame.png"), np.full((8, 8), 100, dtype=np.uint8))
    mapping = {
        "schema_version": 1,
        "name": "pipeline-fixture",
        "description": "single frame",
        "mode": "single_gabor",
        "frames": {"primary_holograms": "holograms", "minip": None},
        "optics": {
            "wavelength_um": 0.63,
            "pixel_pitch_um": 8.0,
            "image_size_px": 8,
            "reconstruction_start_um": 200.0,
            "slice_spacing_um": 20.0,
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
    path = tmp_path / "acquisition.yaml"
    path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return path


def config_with_tiny_weights(tmp_path: Path) -> PipelineConfig:
    paths: dict[str, str] = {}
    for field in ("yolo", "depth_primary", "depth_fallback", "diameter"):
        path = tmp_path / f"{field}.pt"
        path.write_bytes(field.encode())
        paths[field] = str(path)
    return PipelineConfig.preset("portable-torch").with_models(**paths)


@pytest.fixture
def phase_acquisitions(tmp_path, monkeypatch):
    """Exercise default selection even on a machine with no private checkpoints."""
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "pyproject.toml").touch()
    shutil.copytree(root / "configs/inference", tmp_path / "configs/inference")
    monkeypatch.setenv("HOLOD3_ROOT", str(tmp_path))
    phase = PipelineConfig.preset("phase-overlap-i56")
    recon = phase.reconstruction
    for path in [
        *phase.model_paths().values(), *PipelineConfig.preset().model_paths().values(),
        tmp_path / recon.axial_correction, tmp_path / recon.focus_comparison, tmp_path / recon.rim_correction,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    dual = AcquisitionConfig.load(root / "data/demo/experimental/acquisition.yaml")
    single = AcquisitionConfig.load(root / "data/demo/experimental/acquisition-gabor.yaml")
    return dual, single


def test_phase_overlap_auto_is_per_acquisition_and_respects_explicit_options(phase_acquisitions):
    dual, single = phase_acquisitions
    pipeline = HoloD3Pipeline()
    assert pipeline.config_for(single).preset_name == "production"
    assert pipeline.config_for(dual).preset_name == "phase-overlap-i56"
    assert pipeline.config_for(single).preset_name == "production"
    no_phase = replace(dual, reconstruction=replace(dual.reconstruction, phase_retrieval_iterations=0))
    assert pipeline.config_for(no_phase).preset_name == "production"
    assert HoloD3Pipeline(phase_overlap=True).config_for(single).preset_name == "phase-overlap-i56"
    assert HoloD3Pipeline(phase_overlap=False).config_for(dual).preset_name == "production"
    assert HoloD3Pipeline("portable-torch").config_for(dual).preset_name == "portable-torch"
    with pytest.raises(ValueError, match="preset"):
        HoloD3Pipeline("production", phase_overlap=True)


def test_phase_overlap_auto_fallback_and_explicit_scaling(phase_acquisitions, tmp_path):
    dual, single = phase_acquisitions
    unsupported = replace(dual, optics=replace(dual.optics, wavelength_um=0.532))
    with pytest.warns(RuntimeWarning, match="wavelength"):
        assert PipelineConfig.for_acquisition(unsupported, fallback="portable-torch").preset_name == "portable-torch"
    scaled = PipelineConfig.for_acquisition(unsupported, phase_overlap=True)
    assert scaled.preset_name == "phase-overlap-scaled"
    assert scaled.reconstruction.scale_phase_overlap
    assert not scaled.runtime.interpolate_minip
    assert PipelineConfig.from_mapping(scaled.to_dict()) == scaled
    with pytest.raises(ValueError, match="direct MinIP"):
        scaled.with_runtime(interpolate_minip=True)
    rect = replace(unsupported, optics=replace(unsupported.optics, image_size_px=(768, 640)))
    center_path = tmp_path / scaled.with_detector("center").models.center
    center_path.parent.mkdir(parents=True, exist_ok=True)
    center_path.touch()
    command = HoloD3Pipeline(scaled.with_detector("center")).build_command(acquisition=rect, run_dir=tmp_path / "run")
    assert "--scale-phase-overlap" in command and "--interpolate-minip" not in command
    assert command[command.index("--detector-imgsz") + 1] == "768"
    assert scaled.with_detector("yolo").detection.input_size(773) == 800
    assert scaled.with_detector("rfdetr").detection.input_size(773) == 1024
    (tmp_path / PipelineConfig.preset("phase-overlap").reconstruction.rim_correction).unlink()
    with pytest.warns(RuntimeWarning, match="rim-large"):
        assert PipelineConfig.for_acquisition(dual).preset_name == "production"
    with pytest.raises(FileNotFoundError, match="rim"):
        HoloD3Pipeline(phase_overlap=True).build_command(acquisition=single, run_dir=tmp_path / "run")


def test_phase_reference_checks_detector_and_all_corrections(phase_acquisitions, tmp_path, capsys):
    dual, _ = phase_acquisitions
    manifest_path = Path("models/production/manifest.json")
    manifest = json.loads((Path(__file__).resolve().parents[1] / manifest_path).read_text())
    selected = [manifest["optional_detectors"]["center"], *manifest["phase_overlap"]]
    assert len(selected) == 6
    for item in selected:
        file = tmp_path / item["path"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"ok")
        item.update(bytes=2, sha256=hashlib.sha256(b"ok").hexdigest())
    (tmp_path / manifest_path).write_text(json.dumps(manifest))
    config = PipelineConfig.for_acquisition(dual).with_detector("center")
    pipeline = HoloD3Pipeline(config)
    pipeline.verify_configured_artifacts()
    args = ["verify", "--detector", "center", "--phase-overlap"]
    assert main(args) == 0
    assert {item["id"] for item in json.loads(capsys.readouterr().out)["artifacts"]} == {
        "detector", "depth-primary", "diameter", "axial-correction", "focus-comparison", "rim-correction",
    }
    (tmp_path / config.reconstruction.focus_comparison).write_bytes(b"no")
    assert main(args) == 1
    with pytest.raises(RuntimeError, match="focus-comparison"):
        pipeline.verify_configured_artifacts()


def test_phase_overlap_cli_selects_one_consistent_model_family(phase_acquisitions, tmp_path, capsys):
    dual, single = phase_acquisitions
    assert main(["config", "--acquisition", str(dual.source_path)]) == 0
    assert json.loads(capsys.readouterr().out)["preset_name"] == "phase-overlap-i56"
    for acq, options, enabled in [
        (dual, [], True), (single, [], False),
        (dual, ["--no-phase-overlap"], False), (single, ["--phase-overlap"], True),
        (dual, ["--preset", "portable-torch"], False),
        (dual, ["--depth-primary-weights", PipelineConfig.preset().models.depth_primary], False),
    ]:
        args = ["infer", "--acquisition", str(acq.source_path), "--run-dir", str(tmp_path / "run"),
                "--device", "cpu", "--yolo-device", "cpu", "--dry-run", *options]
        assert main(args) == 0
        command = shlex.split(capsys.readouterr().out)
        assert ("--rim-correction" in command) == enabled
        assert ("--no-depth-router" in command) == enabled
        assert "--fused-radial-reductions" not in command
        if enabled:
            assert command[command.index("--depth-scorer") + 1] == "complex"
            assert command[command.index("--minip-interpolation-taps") + 1] == "56"
            assert "--interpolate-minip" in command


@pytest.mark.parametrize(("backend", "iou"), [("center", "1.0"), ("rfdetr", "0.5")])
def test_detector_selection_preserves_phase_overlap(phase_acquisitions, tmp_path, capsys, backend, iou):
    dual, single = phase_acquisitions
    checkpoint = tmp_path / "particles.pt"
    checkpoint.touch()
    common = ["--detector", backend, "--detector-weights", str(checkpoint)]
    for acquisition, options in [(dual, []), (single, ["--phase-overlap"])]:
        config_args = ["--acquisition", str(acquisition.source_path), *options, *common]
        assert main(["config", *config_args]) == 0
        resolved = json.loads(capsys.readouterr().out)
        assert resolved["preset_name"] == "phase-overlap-i56"
        assert resolved["detection"]["backend"] == backend
        assert resolved["models"][backend] == str(checkpoint)
        assert main(["infer", *config_args, "--dry-run", "--run-dir", str(tmp_path / "out")]) == 0
        command = shlex.split(capsys.readouterr().out)
        assert "--rim-correction" in command and "--no-depth-router" in command
        assert "--yolo-weights" not in command
        assert command[command.index("--detector-weights") + 1] == str(checkpoint)
        assert command[command.index("--iou") + 1] == iou
        assert command[command.index("--contrast-in-max") + 1] == "255"


def test_build_command_wires_acquisition_models_and_fallbacks(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)  # type: ignore[attr-defined]
    acquisition = make_gabor_acquisition(tmp_path)
    config = config_with_tiny_weights(tmp_path).with_fallbacks(
        minip_bbox=False,
        depth_router=False,
        diameter_underprediction=False,
    )
    command = HoloD3Pipeline(config).build_command(
        acquisition=acquisition,
        run_dir=tmp_path / "run",
        limit=0,
    )
    joined = " ".join(command)
    assert f"--acquisition-config {acquisition}" in joined
    assert "--limit 0" in joined
    assert f"--yolo-weights {tmp_path / 'yolo.pt'}" in joined
    assert f"--depth-checkpoint {tmp_path / 'depth_primary.pt'}" in joined
    assert "--device cpu" in joined and "--yolo-device cpu" in joined
    assert "--yolo-imgsz 1024" in joined
    assert "--no-bbox-fallback" in command
    assert "--no-depth-router" in command
    assert "--no-depth-cuda-graphs" in command
    for name in ("reuse-depth-crops", "depth-input-reuse", "fuse-ifft-normalization"):
        assert f"--no-{name}" in command
    assert "--no-diameter-underprediction-fallback" in command


def test_pipeline_result_contract_with_mocked_core(tmp_path: Path, monkeypatch: object) -> None:
    acquisition = make_gabor_acquisition(tmp_path)
    run_dir = tmp_path / "run"

    def fake_run(command: list[str], **_: object) -> SimpleNamespace:
        run_dir.mkdir(parents=True)
        pd.DataFrame([{"frame": 0, "x_um": 1, "y_um": 2, "depth_um": 3, "final_diameter_um": 4}]).to_csv(
            run_dir / "particles_3d.csv", index=False
        )
        pd.DataFrame([{"frame": 0, "confidence": 0.9}]).to_csv(run_dir / "raw_detections.csv", index=False)
        (run_dir / "pipeline_summary.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        (run_dir / "fused_depth_slice_metrics.json").write_text("{}", encoding="utf-8")
        (run_dir / "hybrid_diameter_metrics.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("holod3.pipeline.subprocess.run", fake_run)  # type: ignore[attr-defined]
    result = HoloD3Pipeline(config_with_tiny_weights(tmp_path)).run(
        acquisition=acquisition,
        run_dir=run_dir,
        limit=1,
        check_artifacts=False,
        create_visualization=False,
    )
    assert result.particles_csv == run_dir / "particles_3d.csv"
    assert len(result.particles()) == 1
    assert result.summary() == {"ok": True}
    assert result.visualization_html is None


def test_custom_models_do_not_require_unselected_packaged_artifacts(
    tmp_path: Path, monkeypatch: object
) -> None:
    config = config_with_tiny_weights(tmp_path)

    def unexpected_verify(**_: object) -> list[object]:
        raise AssertionError("custom checkpoints must not trigger production-manifest verification")

    monkeypatch.setattr("holod3.pipeline.verify_production_artifacts", unexpected_verify)  # type: ignore[attr-defined]
    HoloD3Pipeline(config).verify_configured_artifacts()


def test_cli_validate_acquisition_reports_mode_and_warning(tmp_path: Path, capsys: object) -> None:
    acquisition = make_gabor_acquisition(tmp_path)
    assert main(["validate-acquisition", str(acquisition)]) == 0
    payload = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert payload["ok"] and payload["mode"] == "single_gabor" and payload["frames"] == 1
    assert "model_domain_warning" in payload


def test_cli_infer_dry_run_accepts_direct_weight_overrides(tmp_path: Path, capsys: object) -> None:
    acquisition = make_gabor_acquisition(tmp_path)
    weights = config_with_tiny_weights(tmp_path).models
    code = main(
        [
            "infer",
            "--acquisition",
            str(acquisition),
            "--run-dir",
            str(tmp_path / "run"),
            "--preset",
            "portable-torch",
            "--yolo-weights",
            weights.yolo,
            "--depth-primary-weights",
            weights.depth_primary,
            "--depth-fallback-weights",
            weights.depth_fallback,
            "--diameter-weights",
            weights.diameter,
            "--dry-run",
            "--depth-cuda-graphs",
            "--reuse-depth-crops",
            "--depth-input-reuse",
            "--fuse-ifft-normalization",
        ]
    )
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert code == 0
    assert "run_pipeline_fused.py" in output
    assert "--acquisition-config" in output
    assert str(tmp_path / "yolo.pt") in output
    assert "--depth-cuda-graphs" in output
    for name in ("reuse-depth-crops", "depth-input-reuse", "fuse-ifft-normalization"):
        assert f"--{name}" in output
        assert f"--no-{name}" not in output


def test_infer_validates_once_and_runs_the_dry_run_command(tmp_path: Path, monkeypatch, capsys) -> None:
    path = make_gabor_acquisition(tmp_path)
    weights = config_with_tiny_weights(tmp_path).models
    argv = [
        "infer", "--acquisition", str(path), "--run-dir", str(tmp_path / "run"),
        "--preset", "portable-torch", "--device", "cpu", "--yolo-device", "cpu",
        "--yolo-weights", weights.yolo, "--depth-primary-weights", weights.depth_primary,
        "--depth-fallback-weights", weights.depth_fallback, "--diameter-weights", weights.diameter,
        "--start-index", "0", "--end-index", "0", "--limit", "0", "--overwrite", "--stop-after-preprocessing",
    ]
    calls = []
    launch = []
    resolve = AcquisitionConfig.frame_records

    def frames(self, **kwargs):
        calls.append(self.source_path)
        return resolve(self, **kwargs)

    def run(command, **kwargs):
        launch.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(AcquisitionConfig, "frame_records", frames)
    monkeypatch.setattr("holod3.pipeline.subprocess.run", run)
    assert main([*argv, "--dry-run"]) == 0
    expected = shlex.split(capsys.readouterr().out)
    assert calls == [path] and not launch
    assert main(argv) == 0
    assert calls == [path, path] and launch == [expected]
    # The next call must see new invalid frames even when the first frame is unchanged.
    (tmp_path / "holograms" / "frame.BMP").touch()
    assert main(argv) == 2
    assert "duplicate image stem" in capsys.readouterr().err
    assert calls == [path] * 3 and launch == [expected]


def test_shareable_provenance_hashes_models_and_clears_deleted_intermediate_paths(tmp_path: Path) -> None:
    csv_path = tmp_path / "particles_3d.csv"
    pd.DataFrame([{"frame": 0, "x_um": 1.0}]).to_csv(csv_path, index=False)
    add_checkpoint_provenance(
        csv_path,
        {"detector": {"id": "external:detector.pt", "bytes": 7, "sha256": "a" * 64}},
    )
    output = pd.read_csv(csv_path)
    assert output.loc[0, "detector_checkpoint_id"] == "external:detector.pt"
    assert output.loc[0, "detector_checkpoint_sha256"] == "a" * 64

    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"input": "/private/run/input.csv", "depth_output": "/private/run/depth.csv"}),
        encoding="utf-8",
    )
    mark_intermediate_metrics(metrics, retained=False)
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["input"] is None and payload["input_name"] == "input.csv"
    assert payload["depth_output"] is None and not payload["intermediate_csv_retained"]


@pytest.mark.parametrize("backend,reuse", [("yolo", False), ("yolo", True), ("rfdetr", False), ("center", True)])
def test_pipeline_passes_corrected_acquisition_to_depth_stage(
    tmp_path: Path, monkeypatch: object, backend: str, reuse: bool
) -> None:
    acquisition_path = make_gabor_acquisition(tmp_path)
    assert cv2.imwrite(str(tmp_path / "holograms/second.png"), np.full((8, 8), 120, dtype=np.uint8))
    mapping = yaml.safe_load(acquisition_path.read_text(encoding="utf-8"))
    mapping["background_removal"] = {"enabled": True, "save_workers": 0}
    acquisition_path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    original_yaml = acquisition_path.read_bytes()
    run_dir = tmp_path / "run"
    calls = []

    def fake_step(name: str, command: list[str], steps: list[dict[str, object]]) -> None:
        calls.append(name)
        steps.append({"step": name})

        def path_arg(flag: str) -> Path:
            return Path(command[command.index(flag) + 1])

        if name == f"{backend}_raw_minip_detection":
            assert sorted(path.name for path in path_arg("--image-dir").glob("*.png")) == ["second.png"]
            pd.DataFrame([{"file": "second.png"}]).to_csv(path_arg("--out-csv"), index=False)
            pd.DataFrame([{"frame": 0}]).to_csv(path_arg("--frame-stats-csv"), index=False)
            path_arg("--summary-json").write_text("{}", encoding="utf-8")
        elif name == "measure_detection_roi_for_depth_input":
            if backend == "center":
                assert command[command.index("--roi-center") + 1] == "detector"
            else:
                assert "--roi-center" not in command
            pd.DataFrame([{"file": "second.png"}]).to_csv(path_arg("--out-csv"), index=False)
            path_arg("--summary-json").write_text("{}", encoding="utf-8")
        elif name == "estimate_depth_and_slice_diameter_fused":
            assert "--no-depth-cuda-graphs" in command
            assert ("--final-only" in command) is not reuse
            assert ("--slice-output" in command) is reuse
            assert ("--depth-output" in command) is reuse
            for name in ("reuse-depth-crops", "depth-input-reuse", "fuse-ifft-normalization"):
                assert f"--{'' if reuse else 'no-'}{name}" in command
            prepared = AcquisitionConfig.load(path_arg("--acquisition-config"))
            assert prepared.source_path == run_dir / "_inputs/background/acquisition.yaml"
            assert not prepared.background_removal.enabled
            records = prepared.frame_records()
            assert len(records) == 1 and records[0].stem == "second"
            np.testing.assert_array_equal(cv2.imread(str(records[0].primary), cv2.IMREAD_GRAYSCALE), 100)
            pd.DataFrame([{"frame": 0, "file": "second.png", "x_um": 1.0}]).to_csv(
                path_arg("--final-output"), index=False,
            )
            for flag in ("--metrics-output", "--hybrid-metrics-output"):
                path_arg(flag).write_text("{}", encoding="utf-8")
        else:
            raise AssertionError(f"Unexpected pipeline step {name}")

    config = config_with_tiny_weights(tmp_path).with_runtime(
        reuse_depth_crops=reuse, depth_input_reuse=reuse, fuse_ifft_normalization=reuse, keep_intermediate_csv=reuse,
    )
    config = config.with_detector(backend, weights=config.models.yolo)
    command = HoloD3Pipeline(config).build_command(
        acquisition=acquisition_path, run_dir=run_dir, limit=1, start_index=1,
    )
    monkeypatch.setattr("sys.argv", command[1:])  # type: ignore[attr-defined]
    monkeypatch.setattr(run_pipeline_fused, "run_step", fake_step)  # type: ignore[attr-defined]
    run_pipeline_fused.main()
    summary = json.loads((run_dir / "pipeline_summary.json").read_text())
    assert summary["minip_roi_center"] == ("detector" if backend == "center" else "contrast")
    assert summary["background_removal"]["source_frames"] == 2
    assert summary["performance_options"]["depth_cuda_graphs"] is False
    for name in ("reuse_depth_crops", "depth_input_reuse", "fuse_ifft_normalization"):
        assert summary["performance_options"][name] is reuse
    assert summary["background_removal"]["selected_frames"] == 1
    assert summary["steps"][0]["step"] == "remove_hologram_background"
    assert summary["background_removal"]["prepared_acquisition_config"] == "run:_inputs/background/acquisition.yaml"
    assert acquisition_path.read_bytes() == original_yaml
    assert calls[-1] == "estimate_depth_and_slice_diameter_fused"


@pytest.mark.parametrize(
    ("device", "detector", "requested", "expected"),
    [("cpu", "cpu", False, False), ("cpu", "cpu", True, True), ("cuda:1", "1", True, True), ("cuda:1", "0", True, False)],
)
@pytest.mark.parametrize("source", ["gabor", "raw_pair", "provided"])
def test_optional_inline_stages_and_cuda_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str, detector: str, requested: bool, expected: bool,
    source: str,
) -> None:
    acquisition = make_gabor_acquisition(tmp_path)
    if source != "gabor":
        data = yaml.safe_load(acquisition.read_text())
        data["mode"] = "dual_phase_retrieval"
        data["optics"]["phase_retrieval_distance_um"] = 100.0
        data["frames"]["secondary_holograms"] = "holograms"
        if source == "provided":
            data["frames"]["minip"] = "holograms"
        acquisition.write_text(yaml.safe_dump(data))
    imports = []

    def record_import(enabled: bool):
        imports.append(enabled)
        return nullcontext()

    monkeypatch.setattr(run_pipeline_fused, "preload_detector_dependency", record_import)
    cached = expected and source != "provided"
    run = tmp_path / "output"
    config = PipelineConfig.preset("radial-area").with_models(**config_with_tiny_weights(tmp_path).to_dict()["models"])
    config = config.with_runtime(
        device=device, yolo_device=detector, inline_stages=requested, fused_radial_reductions=True, minip_io_workers=3,
        fuse_minip_normalization=requested, wavefront_cache_mib=1, overlap_detection_roi=requested,
        particle_csv_backend="polars" if requested else "pandas",
    )
    if requested:
        data = config.to_dict()
        data["reconstruction"].update(depth_scorer="complex", complex_max_candidates=13, phase_centroids=True)
        data["runtime"].update(complex_field_cache_mib=1024)
        config = PipelineConfig.from_mapping(data)
    command = HoloD3Pipeline(config).build_command(acquisition=acquisition, run_dir=run, limit=1)
    assert ("--inline-stages" in command) is requested
    assert ("--overlap-detection-roi" in command) is requested
    assert ("--phase-centroids" in command) is requested
    assert command[command.index("--minip-io-workers") + 1] == "3"
    assert command[command.index("--wavefront-cache-mib") + 1] == "1"
    assert ("--fuse-minip-normalization" in command) is requested
    assert ("--fused-radial-reductions" in command) is device.startswith("cuda:")
    calls = []

    def fake_step(
        name: str, args: list[str], steps: list[dict[str, object]], *, inline: bool = False, wavefront_cache=None
    ) -> None:
        assert inline is expected
        assert ("--phase-centroids" in args) == (requested and name == "estimate_depth_and_slice_diameter_fused")
        assert ("--particle-csv-backend" in args) == (requested and name == "estimate_depth_and_slice_diameter_fused")
        assert ("--polars-csv" in args) == (
            requested and expected and device.startswith("cuda:") and name == "yolo_raw_minip_detection"
        )
        if "--particle-csv-backend" in args:
            assert args[args.index("--particle-csv-backend") + 1] == "polars"
        if cached and name == "estimate_depth_and_slice_diameter_fused":
            assert wavefront_cache is not None and wavefront_cache.used_bytes == 8 * 8 * 8
        else:
            assert wavefront_cache is None
        for option, value in (("--complex-field-cache-mib", "1024"), ("--complex-max-candidates", "13")):
            if requested and name == "estimate_depth_and_slice_diameter_fused":
                assert args[args.index(option) + 1] == value
            else:
                assert option not in args
        calls.append(name)
        steps.append({"step": name, "inline": inline})
        assert ("--fused-radial-reductions" in args) == (
            device.startswith("cuda:") and name == "estimate_depth_and_slice_diameter_fused"
        )
        for flag in ("--out-csv", "--frame-stats-csv", "--final-output"):
            if flag in args:
                Path(args[args.index(flag) + 1]).write_text("frame,file\n0,frame.png\n", encoding="utf-8")
        for flag in ("--summary-json", "--metrics-output", "--hybrid-metrics-output"):
            if flag in args:
                Path(args[args.index(flag) + 1]).write_text("{}", encoding="utf-8")

    def fake_overlap(detector_cmd, roi_cmd, steps, *, backend):
        assert backend == "yolo"
        assert expected and requested and device.startswith("cuda:")
        fake_step("yolo_raw_minip_detection", detector_cmd, steps, inline=True)
        fake_step("measure_detection_roi_for_depth_input", roi_cmd, steps, inline=True)

    monkeypatch.setattr(run_pipeline_fused, "run_overlapped_detection", fake_overlap)
    # Exercise the actual cache handoff on a tiny CPU reconstruction.
    from holod3.reconstruction import prepare_minip_images

    def prepare(*args, **kwargs):
        kwargs["device"] = "cpu"
        return prepare_minip_images(*args, **kwargs)

    monkeypatch.setattr(run_pipeline_fused, "run_step", fake_step)
    monkeypatch.setattr("sys.argv", command[1:])
    monkeypatch.setattr(run_pipeline_fused, "prepare_minip_images", prepare)
    run_pipeline_fused.main()
    assert len(calls) == 3
    options = json.loads((run / "pipeline_summary.json").read_text())["performance_options"]
    assert options["inline_stages"] is expected
    assert options["overlap_detection_roi"] is (expected and device.startswith("cuda:"))
    preload = expected and device.startswith("cuda:") and source == "raw_pair"
    assert imports == [preload]
    assert options["preload_torchvision"] is preload
    assert options["minip_io_workers"] == 3
    assert options["fuse_minip_normalization"] is requested
    assert options["wavefront_cache_mib"] == 1
    summary = json.loads((run / "pipeline_summary.json").read_text())["steps"][0]["summary"]
    assert summary["io_workers"] == 1
    assert summary["wavefront_cache_bytes"] == (8 * 8 * 8 if cached else 0)
    assert options["fused_radial_reductions"] is device.startswith("cuda:")
    assert options["complex_field_cache_mib"] == (1024 if requested else 0)
    assert options["complex_max_candidates"] == (13 if requested else 3)
    assert options["phase_centroids"] is requested
    assert options["particle_csv_backend"] == ("polars" if requested else "pandas")


def test_inline_dispatch_passes_only_stage_arguments_and_preserves_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from src.pipeline import runtime

    seen = []
    original = sys.argv.copy()

    def fake_import(name: str) -> SimpleNamespace:
        assert name == "src.detection.raw_detect_best"
        return SimpleNamespace(main=lambda argv: seen.append(argv))

    monkeypatch.setattr(runtime, "import_module", fake_import)
    command = [sys.executable, str(runtime.DETECTION_DIR / "raw_detect_best.py"), "--batch-size", "4"]
    steps: list[dict[str, object]] = []
    runtime.run_step("yolo_raw_minip_detection", command, steps, inline=True)
    assert seen == [["--batch-size", "4"]]
    assert sys.argv == original and steps[0]["inline"] is True
    with pytest.raises(ValueError, match="Unexpected inline stage"):
        runtime.run_step("measure_detection_roi_for_depth_input", command, steps, inline=True)
    with pytest.raises(ValueError, match="Unexpected inline stage"):
        runtime.run_step("arbitrary_module", command, steps, inline=True)
    with pytest.raises(ValueError, match="Only the inline depth"):
        runtime.run_step("yolo_raw_minip_detection", command, steps, inline=True, wavefront_cache=object())
    with pytest.raises(ValueError, match="Only the inline depth"):
        runtime.run_step("estimate_depth_and_slice_diameter_fused", command, steps, wavefront_cache=object())


def test_optional_runtime_optimizations_validate_configuration() -> None:
    original = PipelineConfig.preset("production")
    assert not original.runtime.inline_stages and not original.runtime.fused_radial_reductions
    assert not original.runtime.overlap_detection_roi
    assert original.runtime.minip_io_workers == 0
    assert original.runtime.wavefront_cache_mib == 0
    with pytest.raises(ValueError, match="Phase centroids"):
        PipelineConfig.from_mapping(original.to_dict() | {"reconstruction": {"phase_centroids": True}})
    with pytest.raises(ValueError, match="phase_centroids must be a boolean"):
        PipelineConfig.from_mapping(original.to_dict() | {"reconstruction": {"phase_centroids": 1}})
    for workers in (-1, True, 1.5):
        with pytest.raises(ValueError, match="minip_io_workers"):
            original.with_runtime(minip_io_workers=workers)
        with pytest.raises(ValueError, match="wavefront_cache_mib"):
            original.with_runtime(wavefront_cache_mib=workers)
    with pytest.raises(ValueError, match="requires radial"):
        original.with_runtime(fused_radial_reductions=True)
    for name in ("overlap_detection_roi", "inline_stages", "fused_radial_reductions", "fuse_minip_normalization"):
        with pytest.raises(ValueError, match="boolean"):
            original.with_runtime(**{name: "false"})


def test_provenance_preserves_serialized_numbers_and_quoted_records(tmp_path: Path) -> None:
    import csv

    path = tmp_path / "particles.csv"
    rows = [
        ["file", "z_um", "value"],
        ["000012", "80547.168731689453125", "NA"],
        ['one,"two"\nthree', "-0.00000000102", ""],
        ["4", "1e-09", "0012"],
        ["a\rb", "0", "0"],
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    model_id = 'external:unit,"A"\npart\rfile.pt'
    record = dict(id=model_id, sha256="a" * 64, bytes=100)
    add_checkpoint_provenance(path, {"detector": record})
    with path.open(encoding="utf-8", newline="") as fh:
        output = list(csv.reader(fh, strict=True))
    assert [row[:3] for row in output] == rows
    assert output[0][3:] == ["detector_checkpoint_id", "detector_checkpoint_sha256", "detector_checkpoint_bytes"]
    assert all(row[3:] == [model_id, "a" * 64, "100"] for row in output[1:])
    # Replacing an existing record and adding a second role must leave the original fields untouched.
    add_checkpoint_provenance(path, {"detector": dict(record, bytes=101), "diameter": record})
    with path.open(encoding="utf-8", newline="") as fh:
        repeated = list(csv.reader(fh, strict=True))
    assert [row[:3] for row in repeated] == rows
    assert len(repeated[0]) == 9
    assert all(row[5] == "101" and row[8] == "100" for row in repeated[1:])


def test_provenance_header_only_and_failed_rewrite(tmp_path: Path) -> None:
    import csv

    path = tmp_path / "particles.csv"
    record = dict(detector=dict(id="unit.pt", sha256="a" * 64, bytes=100))
    path.write_bytes(b"frame,z_um")
    add_checkpoint_provenance(path, record)
    assert path.read_text().splitlines() == [
        "frame,z_um,detector_checkpoint_id,detector_checkpoint_sha256,detector_checkpoint_bytes"
    ]
    for raw in (b"", b"frame,frame\n", b"frame,z_um\n1,2\n3\n", b'frame,z_um\n1,"broken'):
        path.write_bytes(raw)
        with pytest.raises((ValueError, csv.Error)):
            add_checkpoint_provenance(path, record)
        assert path.read_bytes() == raw
        assert not list(tmp_path.glob("*.tmp"))
    busy = path.with_name(f".{path.name}.provenance.tmp")
    busy.write_text("other writer")
    with pytest.raises(FileExistsError):
        add_checkpoint_provenance(path, record)
    assert busy.read_text() == "other writer"


def test_opt_in_minip_interpolation_is_forwarded(tmp_path, monkeypatch):
    acquisition = make_gabor_acquisition(tmp_path)
    kwargs = dict(acquisition=acquisition, run_dir=tmp_path / "out", limit=1)
    base = config_with_tiny_weights(tmp_path)
    assert not base.runtime.interpolate_minip
    assert "--interpolate-minip" not in HoloD3Pipeline(base).build_command(**kwargs)
    assert "--minip-interpolation-mib" not in HoloD3Pipeline(base).build_command(**kwargs)
    for invalid in (-1, 0.5, True):
        with pytest.raises(ValueError, match="minip_interpolation_mib"):
            base.with_runtime(minip_interpolation_mib=invalid)
    with pytest.raises(ValueError, match="must be a boolean"):
        base.with_runtime(interpolate_minip=1)
    cfg = base.with_runtime(interpolate_minip=True, minip_interpolation_mib=2048)
    command = HoloD3Pipeline(cfg).build_command(**kwargs)
    assert "--interpolate-minip" in command
    monkeypatch.setattr("sys.argv", command[1:])
    assert run_pipeline_fused.parse_args().interpolate_minip is True
    assert run_pipeline_fused.parse_args().minip_interpolation_mib == 2048
    assert "--minip-interpolation-taps" not in command
    assert run_pipeline_fused.parse_args().minip_interpolation_taps == 32
    for invalid in (True, 56.0, 55, "56"):
        with pytest.raises(ValueError, match="minip_interpolation_taps"):
            cfg.with_runtime(minip_interpolation_taps=invalid)
    with pytest.raises(ValueError, match="requires interpolate_minip"):
        base.with_runtime(minip_interpolation_taps=56)
    command = HoloD3Pipeline(cfg.with_runtime(minip_interpolation_taps=56)).build_command(**kwargs)
    monkeypatch.setattr("sys.argv", command[1:])
    assert run_pipeline_fused.parse_args().minip_interpolation_taps == 56


def test_preload_only_imports_detector_dependency_and_joins_worker(monkeypatch):
    from threading import Event, current_thread, main_thread

    from src.pipeline import runtime

    started, release, finished = Event(), Event(), Event()

    def load(name):
        assert name == "torchvision"
        assert current_thread() is not main_thread()
        started.set()
        assert release.wait(timeout=5)
        finished.set()

    monkeypatch.setattr(runtime, "import_module", load)
    with runtime.preload_detector_dependency(False):
        pass
    assert not started.is_set()
    with runtime.preload_detector_dependency(True):
        assert started.wait(timeout=5)
        assert not finished.is_set()
        release.set()
    assert finished.is_set()


def test_detector_preload_propagates_import_failure_or_first_stage_error(monkeypatch):
    from src.pipeline import runtime

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(runtime, "import_module", missing)
    with pytest.raises(ImportError, match="torchvision"), runtime.preload_detector_dependency(True):
        pass
    with pytest.raises(RuntimeError, match="projection"), runtime.preload_detector_dependency(True):
        raise RuntimeError("projection failed")
