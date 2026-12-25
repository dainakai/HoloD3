from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline

ROOT = repository_root()
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU integration test requires CUDA")


@pytest.mark.integration
@pytest.mark.slow
@requires_cuda
def test_included_experimental_frame_runs_end_to_end(tmp_path: Path) -> None:
    result = HoloD3Pipeline("portable-torch").run(
        acquisition=ROOT / "data/demo/experimental/acquisition.yaml",
        run_dir=tmp_path / "dual-run",
        limit=1,
        create_visualization=True,
    )
    particles = result.particles()
    summary = result.summary()
    assert len(particles) == 380
    assert {"x_um", "y_um", "z_um", "depth_um", "final_diameter_um"}.issubset(particles.columns)
    assert {
        "detector_checkpoint_sha256",
        "depth_primary_checkpoint_sha256",
        "depth_fallback_checkpoint_sha256",
        "diameter_checkpoint_sha256",
    }.issubset(particles.columns)
    assert summary["holography_mode"] == "dual_phase_retrieval"
    assert len(summary["model_artifacts"]["detector"]["sha256"]) == 64
    assert str(ROOT) not in json.dumps(summary)
    fused_metrics = json.loads(result.fused_metrics_json.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert not fused_metrics["intermediate_csv_retained"]
    assert fused_metrics["depth_output"] is None and fused_metrics["slice_output"] is None
    assert result.visualization_html is not None and result.visualization_html.is_file()


@pytest.mark.integration
@pytest.mark.slow
@requires_cuda
def test_true_single_gabor_path_reconstructs_minip_without_secondary_image(tmp_path: Path) -> None:
    mapping = {
        "schema_version": 1,
        "name": "single-gabor-integration",
        "description": "One real hologram through the single-image branch.",
        "mode": "single_gabor",
        "frames": {
            "primary_holograms": str((ROOT / "data/demo/experimental/holograms/primary").resolve()),
            "minip": None,
        },
        "optics": {
            "wavelength_um": 0.6328,
            "pixel_pitch_um": 10.0,
            "image_size_px": 1024,
            "reconstruction_start_um": 80200.0,
            "slice_spacing_um": 100.0,
            "slice_count": 8,
            "phase_retrieval_distance_um": None,
        },
        "reconstruction": {
            "phase_retrieval_iterations": 0,
            "fft_padding_side": 1536,
            "minip_slice_step": 2,
        },
        "calibration": {"secondary_distortion_coefficients": None},
        "transforms": {"primary": [], "minip": []},
    }
    acquisition = tmp_path / "gabor-acquisition.yaml"
    acquisition.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    result = HoloD3Pipeline("portable-torch").run(
        acquisition=acquisition,
        run_dir=tmp_path / "gabor-run",
        limit=1,
        stop_after_preprocessing=True,
    )
    summary = json.loads(result.summary_json.read_text(encoding="utf-8"))
    detections = pd.read_csv(result.raw_detections_csv)
    assert summary["acquisition"] == "single-gabor-integration"
    assert result.fused_metrics_json is None and result.hybrid_metrics_json is None
    assert (result.run_dir / "_inputs/minip/005302.png").is_file()
    assert not detections.empty


@pytest.mark.integration
@pytest.mark.slow
@requires_cuda
def test_single_gabor_opt_in_runs_corrected_depth_and_diameter(tmp_path: Path) -> None:
    config = PipelineConfig.preset("phase-overlap-i56")
    recon = config.reconstruction
    weights = (config.models.depth_primary, config.models.diameter, recon.axial_correction,
               recon.focus_comparison, recon.rim_correction)
    if any(not (ROOT / path).is_file() for path in weights):
        pytest.skip("Requires the phase-overlap model bundle")
    acquisition = ROOT / "data/demo/experimental/acquisition-gabor.yaml"
    result = HoloD3Pipeline(phase_overlap=True).run(
        acquisition=acquisition, run_dir=tmp_path / "single", limit=1, create_visualization=False,
    )
    summary = result.summary()
    assert summary["holography_mode"] == "single_gabor"
    assert summary["phase_retrieval_iterations"] == 0
    assert "zero initial phase" in summary["model_domain_warning"]
    assert summary["depth_scorer"] == "complex"
    metrics = json.loads(result.fused_metrics_json.read_text())
    assert metrics["phase_retrieval_iterations"] == 0
    assert (result.run_dir / "_inputs/minip/005302.png").is_file()
    particles = result.particles()
    assert len(particles) and np.isfinite(particles[["rim_z_um", "rim_depth_um", "rim_diameter_um"]]).all().all()


@pytest.mark.integration
@pytest.mark.slow
@requires_cuda
def test_raw_sequence_background_removal_runs_through_depth_and_diameter(tmp_path: Path) -> None:
    from holod3.acquisition import AcquisitionConfig

    original = AcquisitionConfig.load(ROOT / "data/demo/experimental/acquisition.yaml")
    mapping = original.to_dict()
    mapping["frames"] = {
        "primary_holograms": str(original.primary_dir),
        "secondary_holograms": str(original.secondary_dir),
        "minip": None,
    }
    mapping["calibration"]["secondary_distortion_coefficients"] = str(original.distortion_coefficients_path)
    mapping["background_removal"] = {"enabled": True}
    mapping["optics"]["slice_count"] = 8
    acquisition = tmp_path / "raw-acquisition.yaml"
    acquisition.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    preset = PipelineConfig.preset("portable-torch").to_dict()
    preset["detection"]["max_detections"] = 20
    result = HoloD3Pipeline(PipelineConfig.from_mapping(preset)).run(
        acquisition=acquisition, run_dir=tmp_path / "background-run", limit=1, create_visualization=False,
    )
    summary = result.summary()
    correction = summary["background_removal"]
    assert correction["source_frames"] == 6 and correction["selected_frames"] == 1
    assert set(correction["cameras"]) == {"primary", "secondary"}
    for role in ("primary", "secondary"):
        assert (result.run_dir / f"_inputs/background/{role}/005302.png").is_file()
    metrics = json.loads(result.fused_metrics_json.read_text())
    assert metrics["acquisition_config"] == "run:_inputs/background/acquisition.yaml"
    particles = result.particles()
    assert not particles.empty
    assert {"depth_um", "final_diameter_um"}.issubset(particles.columns)


@pytest.mark.integration
@pytest.mark.slow
@requires_cuda
def test_partial_camera_cache_matches_uncached_depth_after_background_removal(tmp_path: Path) -> None:
    from holod3.acquisition import AcquisitionConfig

    original = AcquisitionConfig.load(ROOT / "data/demo/experimental/acquisition.yaml")
    mapping = original.to_dict()
    mapping["frames"] = {
        "primary_holograms": str(original.primary_dir),
        "secondary_holograms": str(original.secondary_dir),
        "minip": None,
    }
    mapping["calibration"]["secondary_distortion_coefficients"] = str(original.distortion_coefficients_path)
    mapping["background_removal"] = {"enabled": True}
    mapping["optics"]["slice_count"] = 8
    acquisition = tmp_path / "acquisition.yaml"
    acquisition.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    # Use the refined Torch path, which disables per-run convolution autotuning.
    preset = PipelineConfig.preset("refined-torch").to_dict()
    preset["detection"]["max_detections"] = 20
    preset["runtime"].update(inline_stages=True, minip_io_workers=2, detector_cudnn_benchmark=False)
    outputs = []
    for size in (0, 8):
        config = PipelineConfig.from_mapping(preset).with_runtime(wavefront_cache_mib=size)
        result = HoloD3Pipeline(config).run(
            acquisition=acquisition, run_dir=tmp_path / f"cache-{size}", limit=3, create_visualization=False,
        )
        summary = result.summary()
        assert summary["performance_options"]["inline_stages"] is True
        prep = next(step for step in summary["steps"] if step["step"] == "prepare_model_minip_images")
        assert prep["summary"]["wavefront_cache_bytes"] == size * 1024**2
        assert result.fused_metrics_json is not None
        metrics = json.loads(result.fused_metrics_json.read_text())
        assert metrics["frames"] == 3 and metrics["wavefront_cache_hits"] == size // 8
        outputs.append((result.raw_detections_csv.read_bytes(), result.particles_csv.read_bytes()))
    assert outputs[0] == outputs[1]
