#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import time
from functools import partial
from itertools import chain
from pathlib import Path


def find_repo_root(start: Path) -> Path:
    for path in [start, *start.parents]:
        if (path / "pyproject.toml").is_file() and (path / "src").is_dir():
            return path
    raise RuntimeError(f"Could not find repo root from {start}")


REPO_ROOT_FOR_IMPORT = find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORT))

from holod3.config import (  # noqa: E402
    DETECTOR_WEIGHTS,
    DetectionConfig,
    validate_complex_options,
    validate_focus_comparison,
    validate_frame_correction,
    validate_minip_taps,
    validate_rim_correction,
)
from holod3.acquisition import AcquisitionConfig  # noqa: E402
from holod3.phase_grid import PhaseGrid, model_domain_warning
from holod3.background import prepare_background_holograms  # noqa: E402
from holod3.reconstruction import WavefrontCache, prepare_minip_images  # noqa: E402
from src.pipeline.runtime import (  # noqa: E402
    DETECTION_DIR,
    REPO_ROOT,
    artifact_fingerprint,
    portable_path,
    preload_detector_dependency,
    repo_path,
    run_overlapped_detection,
    run_step,
    sanitize_json_paths,
)


def mark_intermediate_metrics(path: Path, *, retained: bool) -> None:
    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["intermediate_csv_retained"] = retained
    if not retained:
        for key in ("input", "depth_output", "slice_output"):
            value = payload.get(key)
            if isinstance(value, str):
                payload[f"{key}_name"] = Path(value).name
                payload[key] = None
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _csv_line(fields: list[str]) -> str:
    """Use CSV quoting for CR and LF while keeping the pipeline's LF record terminator."""
    buf = io.StringIO(newline="")
    csv.writer(buf).writerow(fields)
    return buf.getvalue().removesuffix("\r\n") + "\n"


def add_checkpoint_provenance(csv_path: Path, artifacts: dict[str, dict[str, object]]) -> None:
    """Append constant checkpoint fields without parsing or rounding the measured numbers again."""
    values = {}
    for role, record in artifacts.items():
        prefix = f"{role}_checkpoint"
        values[f"{prefix}_id"] = str(record["id"])
        values[f"{prefix}_sha256"] = str(record["sha256"])
        values[f"{prefix}_bytes"] = str(int(record["bytes"]))
    if not values:
        return
    temporary = csv_path.with_name(f".{csv_path.name}.provenance.tmp")
    output = temporary.open("x", encoding="utf-8", newline="")
    try:
        with output as destination, csv_path.open(encoding="utf-8", newline="") as source:
            header = next(csv.reader(source, strict=True), None)
            if not header or len(set(header)) != len(header):
                raise ValueError("Expected a nonempty CSV header with distinct columns")
            replacements = {i: values[k] for i, k in enumerate(header) if k in values}
            extra = [k for k in values if k not in header]
            tail = [values[k] for k in extra]
            suffix = "," + _csv_line(tail)
            destination.write(_csv_line(header + extra))
            for line in source:
                # Unquoted records are already serialized. Check their width and copy the original text.
                if not replacements and '"' not in line and line.count(",") == len(header) - 1:
                    destination.write(line.rstrip("\r\n") + suffix)
                    continue
                # The reader consumes additional physical lines for a quoted multiline field.
                row = next(csv.reader(chain((line,), source), strict=True))
                if len(row) != len(header):
                    raise ValueError("Inconsistent field count in the particle CSV")
                for i, value in replacements.items():
                    row[i] = value
                destination.write(_csv_line(row + tail))
        temporary.replace(csv_path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run HoloD3 detection, depth, and diameter inference from a validated acquisition. "
            "Measurements are independent per frame; this command does not track trajectories."
        )
    )
    p.add_argument("--acquisition-config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=30, help="Maximum frames to process. Use 0 for all selected frames.")
    p.add_argument("--start-index", type=int, default=None)
    p.add_argument("--end-index", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--detector", choices=DETECTOR_WEIGHTS, default="yolo")
    p.add_argument("--detector-device", "--yolo-device", default=None)
    p.add_argument("--detector-weights", "--yolo-weights", type=Path)
    p.add_argument("--depth-checkpoint", type=Path, default=Path("models/production/depth-primary.pt"))
    p.add_argument("--depth-fallback-checkpoint", type=Path, default=Path("models/production/depth-fallback.pt"))
    p.add_argument("--slice-diam-weights", type=Path, default=Path("models/production/diameter.pt"))
    p.add_argument("--conf", type=float)
    p.add_argument("--iou", type=float)
    p.add_argument("--max-det", type=int, default=600)
    p.add_argument("--contrast-in-max", type=int)
    p.add_argument("--detector-imgsz", "--yolo-imgsz", type=int, default=1024)
    p.add_argument("--detector-batch-size", "--yolo-batch-size", type=int, default=8)
    p.add_argument("--detector-image-load-workers", "--yolo-image-load-workers", type=int, default=4)
    p.add_argument("--detector-cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--overlap-detection-roi", action="store_true", help="Measure completed batches during inline CUDA detection.")
    p.add_argument("--inline-stages", action="store_true", help="Share the pipeline process for same-device Torch inference.")
    p.add_argument("--minip-io-workers", type=int, default=0, help="Overlap MinIP reads and PNG writes with reconstruction.")
    p.add_argument("--wavefront-cache-mib", type=int, default=0, help="Device memory for inline reuse of camera fields.")
    p.add_argument(
        "--minip-interpolation-mib", type=int, default=0,
        help="GPU buffer budget for --interpolate-minip, in MiB. Zero keeps the 64-field buffer.",
    )
    p.add_argument(
        "--minip-interpolation-taps", type=int, default=32, choices=(32, 56),
        help="Use 56 for the nonuniform 512-plane schedule. Requires at least 1848 MiB of buffer.",
    )
    p.add_argument(
        "--interpolate-minip", action="store_true",
        help="Approximate interior MinIP fields with a CUDA filter. May change detector inputs.",
    )
    p.add_argument("--fuse-minip-normalization", action="store_true", help="Normalize the CUDA MinIP crop during reduction.")
    p.add_argument("--fused-radial-reductions", action="store_true", help="Use CUDA radial and local gradient kernels.")
    p.add_argument("--depth-model-backend", choices=["tensorrt", "torch"], default="tensorrt")
    p.add_argument("--depth-batch-size", type=int, default=256)
    p.add_argument("--depth-cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse-depth-crops", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-input-reuse", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fuse-ifft-normalization", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-slice-block", type=int, default=8)
    p.add_argument("--depth-crop-size", type=int, default=64)
    p.add_argument("--depth-slice-start", type=int, default=1)
    p.add_argument("--depth-slice-end", type=int, default=0)
    p.add_argument("--depth-slice-step", type=int, default=1)
    p.add_argument("--local-refinement", action="store_true")
    p.add_argument("--depth-scorer", choices=["focus", "radial", "complex"], default="focus")
    p.add_argument("--complex-field-cache-mib", type=int, default=0, help="Field stack limit in MiB (0 streams).")
    p.add_argument("--complex-max-candidates", type=int, choices=[3, 9, 13], default=3)
    p.add_argument("--scale-phase-overlap", action="store_true", help="Use physical optics with reference model units.")
    p.add_argument("--phase-centroids", action="store_true", help="Report diagnostic centres from the phase area mask.")
    p.add_argument("--rim-correction", type=Path, help="Append estimates from the measured phase mask rim.")
    p.add_argument("--frame-correction", type=Path, help="Append depth and diameter estimates using all detections per image.")
    p.add_argument("--focus-comparison", type=Path, help="Compare uncertain foci with a paired phase-mask model.")
    p.add_argument("--axial-correction", type=Path, help="Optional complex depth residual checkpoint.")
    p.add_argument("--diameter-calibration", type=Path)
    p.add_argument("--diam-batch-size", type=int, default=512)
    p.add_argument("--diam-model-backend", choices=["tensorrt", "torch"], default="tensorrt")
    p.add_argument("--bbox-fallback", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-router", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-router-max-diameter-um", type=float, default=75.0)
    p.add_argument(
        "--diameter-underprediction-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--hybrid-ratio-threshold", type=float, default=0.35)
    p.add_argument("--hybrid-min-bbox-side-um", type=float, default=250.0)
    p.add_argument("--direct-roi-track-ids", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--roi-stream-csv-writes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--roi-stream-write-queue-size", type=int, default=8)
    p.add_argument("--roi-image-prefetch-workers", type=int, default=4)
    p.add_argument("--roi-image-prefetch-frames", type=int, default=32)
    p.add_argument("--stream-csv-writes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--particle-csv-backend", choices=("pandas", "polars"), default="pandas")
    p.add_argument("--stream-write-chunk-frames", type=int, default=50)
    p.add_argument("--stream-write-queue-size", type=int, default=4)
    p.add_argument("--prefetch-holo-workers", type=int, default=4)
    p.add_argument("--prefetch-holo-frames", type=int, default=16)
    p.add_argument("--slice-diam-frame-batch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-buffer-reuse", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--depth-inplace-propagation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fused-final-hybrid", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--recenter-on-slice",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Refine particle centers on the estimated reconstructed slice inside the fused step.",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--stop-after-preprocessing",
        action="store_true",
        help="Stop after particle detection and ROI measurement, retaining their staging CSV.",
    )
    p.add_argument(
        "--keep-intermediate-csv",
        action="store_true",
        help="Keep intermediate depth and diameter CSVs for debugging. Fused inference skips these writes by default.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.particle_csv_backend != "pandas" and not args.fused_final_hybrid:
        raise ValueError("--particle-csv-backend polars requires --fused-final-hybrid")
    if args.wavefront_cache_mib < 0:
        raise ValueError("--wavefront-cache-mib must be non-negative")
    validate_minip_taps(args.minip_interpolation_taps, args.interpolate_minip)
    if args.minip_interpolation_mib < 0:
        raise ValueError("--minip-interpolation-mib must be non-negative")
    validate_complex_options(args.depth_scorer, args.complex_field_cache_mib, args.complex_max_candidates)
    if args.fused_radial_reductions and (args.depth_scorer == "focus" or not args.device.startswith("cuda")):
        raise ValueError("--fused-radial-reductions requires radial or complex depth on a CUDA device")
    acquisition_path = repo_path(args.acquisition_config)
    acquisition = AcquisitionConfig.load(acquisition_path)
    if isinstance(acquisition.optics.image_size_px, tuple):
        args.fused_radial_reductions = False  # These CUDA kernels require a square aperture.
    selected_records = acquisition.selected_records(
        limit=args.limit,
        start_index=args.start_index,
        end_index=args.end_index,
    )
    run_dir = repo_path(args.run_dir)
    defaults = DetectionConfig.for_backend(args.detector)
    if args.contrast_in_max is None:
        args.contrast_in_max = defaults.contrast_input_max
    if args.conf is None:
        args.conf = defaults.confidence
    if args.iou is None:
        args.iou = defaults.nms_iou
    detector_weights = repo_path(args.detector_weights or Path(DETECTOR_WEIGHTS[args.detector]))
    depth_checkpoint = repo_path(args.depth_checkpoint)
    depth_fallback_checkpoint = repo_path(args.depth_fallback_checkpoint)
    slice_diam_weights = repo_path(args.slice_diam_weights)
    calibration = repo_path(args.diameter_calibration) if args.diameter_calibration else None
    axial_path = repo_path(args.axial_correction) if args.axial_correction is not None else None
    pair_path = repo_path(args.focus_comparison) if args.focus_comparison is not None else None
    if pair_path:
        validate_focus_comparison(
            axial_path is not None, args.complex_field_cache_mib, args.complex_max_candidates, args.depth_slice_step,
        )
    rim_path = repo_path(args.rim_correction) if args.rim_correction is not None else None
    phase_grid = PhaseGrid(acquisition.optics) if args.scale_phase_overlap else None
    if phase_grid:
        if not rim_path or args.frame_correction or args.depth_slice_end or args.interpolate_minip:
            raise ValueError("Scaled phase overlap requires full-range rim correction, direct MinIP and no frame correction")
        phase_grid.check_cache(acquisition.reconstruction.fft_padding_side, args.complex_field_cache_mib)
        print("Experimental phase overlap: using scaled model coordinates", phase_grid.summary(), file=sys.stderr)
    if rim_path:
        validate_rim_correction(
            pair_path is not None, args.diam_model_backend, args.depth_slice_start, args.depth_slice_end,
        )
        if not phase_grid and (acquisition.optics.slice_count != 1024 or acquisition.optics.image_size_px != 1024):
            raise ValueError("Rim correction requires 1024 px images and 1024 slices unless --scale-phase-overlap is enabled")
    frame_path = repo_path(args.frame_correction) if args.frame_correction is not None else None
    if frame_path:
        validate_frame_correction(
            pair_path is not None, args.phase_centroids, args.depth_slice_start, args.depth_slice_end,
        )
        if acquisition.optics.slice_count != 1024 or acquisition.optics.image_size_px != 1024:
            raise ValueError("Frame correction requires 1024 px images and 1024 slices")
    if axial_path and (args.depth_scorer != "complex" or calibration):
        raise ValueError("Axial correction requires complex depth without four-view calibration")
    if frame_path and acquisition.mode == "single_gabor":
        raise ValueError("Frame correction requires dual-camera phase retrieval")
    domain_warning = model_domain_warning(acquisition.mode, args.scale_phase_overlap)
    if axial_path and domain_warning:
        print(f"Warning: {domain_warning}", file=sys.stderr, flush=True)
    if calibration:
        from src.diam.calibration import DiameterCalibration

        DiameterCalibration.load(calibration, slice_diam_weights)
    py = sys.executable

    model_artifacts = {
        role: artifact_fingerprint(path, run_dir=run_dir)
        for role, path in {
            "detector": detector_weights,
            "depth_primary": depth_checkpoint,
            "depth_fallback": depth_fallback_checkpoint,
            "diameter": slice_diam_weights,
        }.items()
        if path.is_file()
    }
    if pair_path:
        model_artifacts["focus_comparison"] = artifact_fingerprint(pair_path, run_dir=run_dir)
    if rim_path:
        model_artifacts["rim_correction"] = artifact_fingerprint(rim_path, run_dir=run_dir)
    if frame_path:
        model_artifacts["frame_correction"] = artifact_fingerprint(frame_path, run_dir=run_dir)
    if axial_path:
        model_artifacts["depth_correction"] = artifact_fingerprint(axial_path, run_dir=run_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    image_dir = run_dir / "_inputs" / "minip"
    work_dir = run_dir if args.keep_intermediate_csv else run_dir / "_work" / "depth_diam"
    retain_preprocessing = bool(args.keep_intermediate_csv or args.stop_after_preprocessing)
    if args.overwrite and not retain_preprocessing and work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = run_dir / "raw_detections.csv"
    frame_stats_csv = run_dir / "frame_stats.csv"
    raw_summary_json = run_dir / "raw_detection_summary.json"
    measured_preids_csv = work_dir / "tracks_with_diameter_preids.csv"
    measured_csv = work_dir / "tracks_with_diameter.csv"
    measured_summary_json = work_dir / "tracks_with_diameter.summary.json"
    depth_csv = work_dir / "tracks_with_diam_depth.csv"
    slice_csv = work_dir / "tracks_with_estdepth_slice_diameter.csv"
    fused_metrics_json = run_dir / "fused_depth_slice_metrics.json"
    final_csv = run_dir / "particles_3d.csv"
    hybrid_metrics_json = run_dir / "hybrid_diameter_metrics.json"
    pipeline_summary_json = run_dir / "pipeline_summary.json"

    protected_outputs = [
        raw_csv,
        frame_stats_csv,
        raw_summary_json,
        fused_metrics_json,
        final_csv,
        hybrid_metrics_json,
        pipeline_summary_json,
    ]
    existing_outputs = [path for path in protected_outputs if path.exists()]
    if existing_outputs and not args.overwrite:
        raise FileExistsError(
            "Run outputs already exist; choose a new --run-dir or pass --overwrite explicitly: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    overwrite = ["--overwrite"] if args.overwrite else []
    detector_device = args.detector_device if args.detector_device is not None else args.device
    if str(detector_device).startswith("cuda:"):
        detector_device = str(detector_device).split(":", 1)[1]
    # The pipeline worker remains isolated from the calling Python application.
    # Keep separate interpreters for different devices or TensorRT engines.
    inline = (
        args.inline_stages
        and args.depth_model_backend == args.diam_model_backend == "torch"
        and args.device.removeprefix("cuda:") == detector_device
    )
    run_model_step = partial(run_step, inline=True) if inline else run_step

    steps: list[dict[str, object]] = []
    started = time.perf_counter()

    inference_acquisition, prepared_records, background_summary = prepare_background_holograms(
        acquisition,
        selected_records,
        run_dir / "_inputs" / "background",
        device=str(args.device),
        overwrite=args.overwrite,
    )
    if background_summary["enabled"]:
        steps.append(
            {
                "step": "remove_hologram_background",
                "elapsed_sec": background_summary["elapsed_sec"],
                "summary": background_summary,
            }
        )

    prepare_started = time.perf_counter()
    wavefront_cache = None
    if inline and args.wavefront_cache_mib and not args.stop_after_preprocessing and inference_acquisition.minip_dir is None:
        wavefront_cache = WavefrontCache(inference_acquisition, args.wavefront_cache_mib)
    overlap = inline and args.overlap_detection_roi and args.device.startswith("cuda:")
    # Direct dual-camera projection also leaves time to import torchvision.
    # Avoid changing import order for supplied projections or direct single-camera input.
    preload = (
        overlap
        and args.detector == "yolo"
        and inference_acquisition.minip_dir is None
        and (args.interpolate_minip or inference_acquisition.mode == "dual_phase_retrieval")
    )
    with preload_detector_dependency(preload):
        minip_summary = prepare_minip_images(
            inference_acquisition,
            prepared_records,
            image_dir,
            device=str(args.device),
            overwrite=args.overwrite,
            io_workers=args.minip_io_workers,
            fuse_normalization=args.fuse_minip_normalization,
            interpolate_minip=args.interpolate_minip,
            minip_interpolation_mib=args.minip_interpolation_mib,
            minip_interpolation_taps=args.minip_interpolation_taps,
            wavefront_cache=wavefront_cache,
        )
    steps.append(
        {
            "step": "prepare_model_minip_images",
            "elapsed_sec": time.perf_counter() - prepare_started,
            "outputs": [str(image_dir)],
            "summary": minip_summary,
        }
    )

    roi_output_csv = measured_csv if args.direct_roi_track_ids else measured_preids_csv
    detector_cmd = [
        py,
        str(DETECTION_DIR / "raw_detect_best.py"),
        "--detector",
        args.detector,
        "--image-dir",
        str(image_dir),
        "--weights",
        str(detector_weights),
        "--out-csv",
        str(raw_csv),
        "--frame-stats-csv",
        str(frame_stats_csv),
        "--summary-json",
        str(raw_summary_json),
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--max-det",
        str(args.max_det),
        "--contrast-in-max",
        str(args.contrast_in_max),
        "--imgsz",
        str(args.detector_imgsz),
        "--device",
        str(detector_device),
        "--batch-size",
        str(args.detector_batch_size),
        "--image-load-workers",
        str(args.detector_image_load_workers),
    ]
    if isinstance(acquisition.optics.image_size_px, tuple) and args.detector != "yolo":
        detector_cmd.append("--pad-to-square")
    if args.detector == "center":
        args.detector_cudnn_benchmark = False
    if not args.detector_cudnn_benchmark:
        detector_cmd.append("--no-cudnn-benchmark")
    if overlap and args.particle_csv_backend == "polars":
        detector_cmd.append("--polars-csv")
    detector_cmd += overwrite

    roi_cmd = [
        py,
        str(DETECTION_DIR / "raw_detections_depth_input.py"),
        "--raw-csv",
        str(raw_csv),
        "--image-dir",
        str(image_dir),
        "--out-csv",
        str(roi_output_csv),
        "--summary-json",
        str(measured_summary_json),
        "--min-conf",
        str(args.conf),
        "--pixel-pitch-um",
        str(acquisition.optics.pixel_pitch_um),
        "--device",
        str(args.device),
        "--stream-write-queue-size",
        str(args.roi_stream_write_queue_size),
        "--image-prefetch-workers",
        str(args.roi_image_prefetch_workers),
        "--image-prefetch-frames",
        str(args.roi_image_prefetch_frames),
        *overwrite,
    ]
    roi_cmd.append("--bbox-fallback" if args.bbox_fallback else "--no-bbox-fallback")
    roi_center = "detector" if args.detector == "center" else "contrast"
    if roi_center == "detector":
        roi_cmd.extend(["--roi-center", roi_center])
    if args.direct_roi_track_ids:
        roi_cmd.append("--assign-track-ids")
    if args.roi_stream_csv_writes:
        roi_cmd.append("--stream-csv-writes")
    if overlap:
        run_overlapped_detection(detector_cmd, roi_cmd, steps, backend=args.detector)
    else:
        run_model_step(f"{args.detector}_raw_minip_detection", detector_cmd, steps)
        run_model_step("measure_detection_roi_for_depth_input", roi_cmd, steps)

    if not args.direct_roi_track_ids:
        run_step(
            "assign_detection_ids_no_tracking",
            [
                py,
                str(DETECTION_DIR / "add_detection_track_ids.py"),
                "--input",
                str(measured_preids_csv),
                "--output",
                str(measured_csv),
                *overwrite,
            ],
            steps,
        )

    if args.stop_after_preprocessing:
        summary = {
            "event": "pipeline_preprocessing_done",
            "overlap_detection_roi": overlap,
            "preload_torchvision": preload,
            "acquisition": acquisition.name,
            "acquisition_config": portable_path(acquisition_path, acquisition_dir=acquisition.base_dir),
            "acquisition_config_sha256": artifact_fingerprint(acquisition_path)["sha256"],
            "prepared_minip_dir": portable_path(image_dir, run_dir=run_dir),
            "background_removal": background_summary,
            "run_dir": "run:.",
            "raw_detections_csv": portable_path(raw_csv, run_dir=run_dir),
            "measured_roi_csv": portable_path(measured_csv, run_dir=run_dir),
            "detector": args.detector,
            "minip_roi_center": roi_center,
            "model_artifacts": model_artifacts,
            "steps": steps,
            "elapsed_sec": time.perf_counter() - started,
        }
        preprocessing_summary = run_dir / "pipeline_preprocessing_summary.json"
        preprocessing_summary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for metadata_path in run_dir.rglob("*.json"):
            sanitize_json_paths(metadata_path, run_dir=run_dir, acquisition_dir=acquisition.base_dir)
        shareable_summary = json.loads(preprocessing_summary.read_text(encoding="utf-8"))
        print(json.dumps(shareable_summary, ensure_ascii=False, indent=2), flush=True)
        return

    fused_cmd = [
        py,
        str(DETECTION_DIR / "depth_and_slice_fused.py"),
        "--run-dir",
        str(run_dir),
        "--acquisition-config",
        str(inference_acquisition.source_path),
        "--input",
        str(measured_csv),
        "--metrics-output",
        str(fused_metrics_json),
        "--depth-checkpoint",
        str(depth_checkpoint),
        "--depth-fallback-checkpoint",
        str(depth_fallback_checkpoint),
        "--depth-router-max-diameter-um",
        str(args.depth_router_max_diameter_um),
        "--slice-diam-weights",
        str(slice_diam_weights),
        "--device",
        str(args.device),
        "--model-backend",
        str(args.depth_model_backend),
        "--depth-batch-size",
        str(args.depth_batch_size),
        "--slice-block",
        str(args.depth_slice_block),
        "--crop-size",
        str(args.depth_crop_size),
        "--slice-start",
        str(args.depth_slice_start),
        "--slice-end",
        str(args.depth_slice_end),
        "--slice-step",
        str(args.depth_slice_step),
        "--diam-batch-size",
        str(args.diam_batch_size),
        "--diam-model-backend",
        str(args.diam_model_backend),
        "--stream-write-chunk-frames",
        str(args.stream_write_chunk_frames),
        "--stream-write-queue-size",
        str(args.stream_write_queue_size),
        "--prefetch-holo-workers",
        str(args.prefetch_holo_workers),
        "--prefetch-holo-frames",
        str(args.prefetch_holo_frames),
        "--hybrid-ratio-threshold",
        str(args.hybrid_ratio_threshold),
        "--hybrid-min-bbox-side-um",
        str(args.hybrid_min_bbox_side_um),
    ]
    fused_cmd.append("--depth-router" if args.depth_router else "--no-depth-router")
    if args.depth_scorer != "focus":
        fused_cmd.extend(["--depth-scorer", args.depth_scorer])
    if args.complex_field_cache_mib:
        fused_cmd.extend(["--complex-field-cache-mib", str(args.complex_field_cache_mib)])
        fused_cmd.extend(["--complex-max-candidates", str(args.complex_max_candidates)])
    if args.fused_radial_reductions:
        fused_cmd.append("--fused-radial-reductions")
    if args.local_refinement:
        fused_cmd.append("--local-refinement")
    if calibration:
        fused_cmd.extend(["--diameter-calibration", str(calibration)])
    fused_cmd.append("--depth-cuda-graphs" if args.depth_cuda_graphs else "--no-depth-cuda-graphs")
    fused_cmd.append("--reuse-depth-crops" if args.reuse_depth_crops else "--no-reuse-depth-crops")
    fused_cmd.append("--depth-input-reuse" if args.depth_input_reuse else "--no-depth-input-reuse")
    fused_cmd.append("--fuse-ifft-normalization" if args.fuse_ifft_normalization else "--no-fuse-ifft-normalization")
    fused_cmd.append(
        "--diameter-underprediction-fallback"
        if args.diameter_underprediction_fallback
        else "--no-diameter-underprediction-fallback"
    )
    if args.fused_final_hybrid and not args.keep_intermediate_csv:
        fused_cmd.append("--final-only")
    else:
        fused_cmd += ["--depth-output", str(depth_csv), "--slice-output", str(slice_csv)]
    if args.fused_final_hybrid:
        fused_cmd += [
            "--final-output",
            str(final_csv),
            "--hybrid-metrics-output",
            str(hybrid_metrics_json),
        ]
    if args.particle_csv_backend != "pandas":
        fused_cmd.extend(["--particle-csv-backend", args.particle_csv_backend])
    if args.stream_csv_writes:
        fused_cmd.append("--stream-csv-writes")
    fused_cmd.append("--slice-diam-frame-batch" if args.slice_diam_frame_batch else "--no-slice-diam-frame-batch")
    fused_cmd.append("--depth-buffer-reuse" if args.depth_buffer_reuse else "--no-depth-buffer-reuse")
    fused_cmd.append(
        "--depth-inplace-propagation"
        if args.depth_inplace_propagation
        else "--no-depth-inplace-propagation"
    )
    if args.recenter_on_slice:
        fused_cmd.append("--recenter-on-slice")
    if phase_grid:
        fused_cmd.append("--scale-phase-overlap")
    if args.phase_centroids:
        fused_cmd.append("--phase-centroids")
    if pair_path:
        fused_cmd.extend(["--focus-comparison", str(pair_path)])
    if rim_path:
        fused_cmd.extend(["--rim-correction", str(rim_path)])
    if frame_path:
        fused_cmd.extend(["--frame-correction", str(frame_path)])
    if axial_path:
        fused_cmd.extend(["--axial-correction", str(axial_path)])
    cached = {"wavefront_cache": wavefront_cache} if wavefront_cache is not None and wavefront_cache.used_bytes else {}
    run_model_step("estimate_depth_and_slice_diameter_fused", fused_cmd, steps, **cached)

    if not args.fused_final_hybrid:
        run_step(
            "apply_hybrid_diameter_rule",
            [
                py,
                str(DETECTION_DIR / "apply_hybrid_diameter.py"),
                "--input",
                str(slice_csv),
                "--output",
                str(final_csv),
                "--metrics-output",
                str(hybrid_metrics_json),
                "--pixel-pitch-um",
                str(acquisition.optics.pixel_pitch_um),
                "--slice-spacing-um",
                str(acquisition.optics.slice_spacing_um),
                "--reconstruction-start-um",
                str(acquisition.optics.reconstruction_start_um),
                "--ratio-threshold",
                str(args.hybrid_ratio_threshold),
                "--min-bbox-side-um",
                str(args.hybrid_min_bbox_side_um),
                *overwrite,
            ],
            steps,
        )

    mark_intermediate_metrics(fused_metrics_json, retained=args.keep_intermediate_csv)
    mark_intermediate_metrics(hybrid_metrics_json, retained=args.keep_intermediate_csv)
    add_checkpoint_provenance(final_csv, model_artifacts)

    total_elapsed = time.perf_counter() - started
    summary = {
        "method": "hologram_detection_depth_and_diameter",
        "acquisition": acquisition.name,
        "acquisition_config": portable_path(acquisition_path, acquisition_dir=acquisition.base_dir),
        "acquisition_config_sha256": artifact_fingerprint(acquisition_path)["sha256"],
        "holography_mode": acquisition.mode,
        "phase_retrieval_iterations": acquisition.effective_phase_retrieval_iterations,
        "model_domain_warning": domain_warning,
        "prepared_minip_dir": portable_path(image_dir, run_dir=run_dir),
        "run_dir": "run:.",
        "selected_frames": len(selected_records),
        "background_removal": background_summary,
        "device": str(args.device),
        "phase_scaling": phase_grid.summary() if phase_grid else None,
        "optics": {
            "image_size_px": acquisition.optics.image_size_px,
            "wavelength_um": float(acquisition.optics.wavelength_um),
            "pixel_pitch_um": float(acquisition.optics.pixel_pitch_um),
            "reconstruction_start_um": float(acquisition.optics.reconstruction_start_um),
            "slice_spacing_um": float(acquisition.optics.slice_spacing_um),
            "slice_count": int(acquisition.optics.slice_count),
        },
        "recenter_on_slice": bool(args.recenter_on_slice),
        "local_refinement": bool(args.local_refinement),
        "depth_scorer": args.depth_scorer,
        "depth_slice_step": int(args.depth_slice_step),
        "diameter_calibration": artifact_fingerprint(calibration, run_dir=run_dir) if calibration else None,
        "fallbacks": {
            "minip_bbox": bool(args.bbox_fallback),
            "depth_router": bool(args.depth_router),
            "depth_router_max_diameter_um": float(args.depth_router_max_diameter_um),
            "diameter_underprediction": bool(args.diameter_underprediction_fallback),
            "diameter_ratio_threshold": float(args.hybrid_ratio_threshold),
            "diameter_min_bbox_side_um": float(args.hybrid_min_bbox_side_um),
        },
        "detector": args.detector,
        "minip_roi_center": roi_center,
        "model_artifacts": model_artifacts,
        "performance_options": {
            "particle_csv_backend": args.particle_csv_backend,
            f"{args.detector}_batch_size": int(args.detector_batch_size),
            f"{args.detector}_image_size": int(args.detector_imgsz),
            f"{args.detector}_image_load_workers": int(args.detector_image_load_workers),
            "detector_cudnn_benchmark": bool(args.detector_cudnn_benchmark),
            "inline_stages": inline,
            "overlap_detection_roi": overlap,
            "preload_torchvision": preload,
            "minip_io_workers": args.minip_io_workers,
            "wavefront_cache_mib": args.wavefront_cache_mib,
            "fuse_minip_normalization": args.fuse_minip_normalization,
            "interpolate_minip": args.interpolate_minip,
            "minip_interpolation_mib": args.minip_interpolation_mib,
            "minip_interpolation_taps": args.minip_interpolation_taps,
            "fused_radial_reductions": args.fused_radial_reductions,
            "complex_field_cache_mib": args.complex_field_cache_mib,
            "complex_max_candidates": args.complex_max_candidates,
            "phase_centroids": args.phase_centroids,
            "axial_correction": axial_path is not None,
            "focus_comparison": pair_path is not None,
            "frame_correction": frame_path is not None,
            "rim_correction": rim_path is not None,
            "roi_image_prefetch_workers": int(args.roi_image_prefetch_workers),
            "roi_image_prefetch_frames": int(args.roi_image_prefetch_frames),
            "prefetch_holo_workers": int(args.prefetch_holo_workers),
            "prefetch_holo_frames": int(args.prefetch_holo_frames),
            "fft_padding_side": int(acquisition.reconstruction.fft_padding_side),
            "slice_diam_frame_batch": bool(args.slice_diam_frame_batch),
            "depth_buffer_reuse": bool(args.depth_buffer_reuse),
            "depth_inplace_propagation": bool(args.depth_inplace_propagation),
            "depth_cuda_graphs": bool(args.depth_cuda_graphs),
            "reuse_depth_crops": bool(args.reuse_depth_crops),
            "depth_input_reuse": bool(args.depth_input_reuse),
            "fuse_ifft_normalization": bool(args.fuse_ifft_normalization),
        },
        "outputs": {
            "raw_detections_csv": portable_path(raw_csv, run_dir=run_dir),
            "particles_3d_csv": portable_path(final_csv, run_dir=run_dir),
            "fused_depth_slice_metrics_json": portable_path(fused_metrics_json, run_dir=run_dir),
            "hybrid_metrics_json": portable_path(hybrid_metrics_json, run_dir=run_dir),
        },
        "intermediate_csv_retained": bool(args.keep_intermediate_csv),
        "intermediate_csv_dir": portable_path(work_dir, run_dir=run_dir) if args.keep_intermediate_csv else None,
        "steps": steps,
        "elapsed_sec": total_elapsed,
    }
    pipeline_summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for metadata_path in run_dir.rglob("*.json"):
        sanitize_json_paths(metadata_path, run_dir=run_dir, acquisition_dir=acquisition.base_dir)
    if not args.keep_intermediate_csv and work_dir.exists():
        shutil.rmtree(work_dir)
        if work_dir.parent.is_dir() and not any(work_dir.parent.iterdir()):
            work_dir.parent.rmdir()
    shareable_summary = json.loads(pipeline_summary_json.read_text(encoding="utf-8"))
    print(json.dumps({"event": "pipeline_done", **shareable_summary}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
