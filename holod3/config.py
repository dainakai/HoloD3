"""Typed configuration for the public HoloD3 API."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml

from holod3.acquisition import AcquisitionConfig
from holod3.phase_grid import PhaseGrid, reference_grid

DETECTOR_WEIGHTS = {
    "yolo": "models/production/detector.pt",
    "rfdetr": "models/optional/rfdetr-large.pth",
    "center": "models/optional/center.pt",
}


def repository_root() -> Path:
    """Return the HoloD3 asset root.

    Editable installations discover the root from this package. A packaged
    application may point at an external asset checkout with ``HOLOD3_ROOT``.
    """

    override = os.environ.get("HOLOD3_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[1]
    if not (root / "pyproject.toml").is_file():
        raise RuntimeError(f"HoloD3 root does not contain pyproject.toml: {root}")
    return root


def resolve_asset_path(value: str | Path, root: Path | None = None) -> Path:
    """Resolve a repository-relative or explicit external asset path."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return ((root or repository_root()) / path).resolve()


@dataclass(frozen=True)
class ModelConfig:
    yolo: str | None
    depth_primary: str
    depth_fallback: str
    diameter: str
    rfdetr: str | None = None
    center: str | None = None

    def paths(self) -> dict[str, str]:
        return {name: path for name, path in asdict(self).items() if path is not None}


@dataclass(frozen=True)
class DetectionConfig:
    image_size: int = 1024
    confidence: float = 0.10
    nms_iou: float = 0.15
    max_detections: int = 600
    batch_size: int = 8
    image_load_workers: int = 4
    contrast_input_max: int = 75
    backend: str = "yolo"
    use_native_size: bool = False

    def input_size(self, side: int) -> int:
        """Keep the recorded pixel scale where the detector supports dynamic inputs."""
        if not self.use_native_size or self.backend == "rfdetr":
            return self.image_size
        stride = 2 if self.backend == "center" else 32
        return (side + stride - 1) // stride * stride

    @classmethod
    def for_backend(cls, backend: str) -> DetectionConfig:
        if backend == "center":
            return cls(backend=backend, confidence=0.25, nms_iou=1.0, contrast_input_max=255)
        if backend == "rfdetr":
            return cls(backend=backend, confidence=0.25, nms_iou=0.50, contrast_input_max=255)
        if backend != "yolo":
            raise ValueError(f"Unknown detector {backend!r}. Choose from {', '.join(DETECTOR_WEIGHTS)}.")
        return cls()


@dataclass(frozen=True)
class ReconstructionConfig:
    crop_size: int = 64
    slice_start: int = 1
    slice_end: int = 0
    slice_step: int = 1
    slice_block: int = 8
    recenter_on_reconstructed_slice: bool = False
    local_refinement: bool = False
    diameter_calibration: str | None = None
    depth_scorer: str = "focus"
    complex_max_candidates: int = 3
    phase_centroids: bool = False
    axial_correction: str | None = None
    focus_comparison: str | None = None
    frame_correction: str | None = None
    rim_correction: str | None = None
    scale_phase_overlap: bool = False


@dataclass(frozen=True)
class FallbackConfig:
    minip_bbox: bool = True
    depth_router: bool = True
    depth_router_max_diameter_um: float = 75.0
    diameter_underprediction: bool = True
    diameter_ratio_threshold: float = 0.35
    diameter_min_bbox_side_um: float = 250.0


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "cuda:0"
    yolo_device: str = "0"
    depth_model_backend: str = "tensorrt"
    diameter_model_backend: str = "tensorrt"
    depth_batch_size: int = 256
    depth_cuda_graphs: bool = False
    reuse_depth_crops: bool = False
    depth_input_reuse: bool = False
    fuse_ifft_normalization: bool = False
    diameter_batch_size: int = 512
    strict_backend: bool = True
    roi_image_prefetch_workers: int = 4
    roi_image_prefetch_frames: int = 32
    hologram_prefetch_workers: int = 4
    hologram_prefetch_frames: int = 16
    stream_csv_writes: bool = True
    keep_intermediate_csv: bool = False
    detector_cudnn_benchmark: bool = True
    inline_stages: bool = False
    overlap_detection_roi: bool = False
    fused_radial_reductions: bool = False
    minip_io_workers: int = 0
    wavefront_cache_mib: int = 0
    fuse_minip_normalization: bool = False
    interpolate_minip: bool = False
    complex_field_cache_mib: int = 0
    minip_interpolation_mib: int = 0
    particle_csv_backend: str = "pandas"
    minip_interpolation_taps: int = 32


def validate_minip_taps(taps: int, enabled: bool) -> None:
    if type(taps) is not int or taps not in (32, 56):
        raise ValueError("minip_interpolation_taps must be 32 or 56")
    if taps == 56 and not enabled:
        raise ValueError("minip_interpolation_taps=56 requires interpolate_minip")


def validate_focus_comparison(axial: bool, cache_mib: int, max_candidates: int, slice_step: int) -> None:
    """The paired model ranks two alternatives in the same cached 13-peak search."""
    if not axial or not cache_mib or max_candidates != 13 or slice_step != 16:
        raise ValueError("Focus comparison requires cached complex depth with axial correction, step 16 and 13 candidates")


def validate_rim_correction(comparison: bool, backend: str, start: int, end: int) -> None:
    if not comparison or backend != "torch" or start != 1 or end not in (0, 1024):
        raise ValueError("Rim correction requires focus comparison, Torch diameter and the full 1024-slice range")


def validate_frame_correction(comparison: bool, centroids: bool, start: int, end: int) -> None:
    if not comparison or not centroids or start != 1 or end not in (0, 1024):
        raise ValueError("Frame correction requires focus comparison, phase centroids and the full 1024-slice range")


def validate_complex_options(scorer: str, cache_mib: int, max_candidates: int) -> None:
    """Check the same cache policy at the API and both command-line entry points."""
    if type(cache_mib) is not int or cache_mib < 0:
        raise ValueError("runtime.complex_field_cache_mib must be a non-negative integer")
    if type(max_candidates) is not int or max_candidates not in (3, 9, 13):
        raise ValueError("reconstruction.complex_max_candidates must be 3, 9 or 13")
    if cache_mib and scorer != "complex":
        raise ValueError("runtime.complex_field_cache_mib requires the complex depth scorer")
    if max_candidates > 3 and not cache_mib:
        raise ValueError("Additional candidates need a complex field cache")


@dataclass(frozen=True)
class PipelineConfig:
    """Model, fallback, and runtime policy for the HoloD3 inference chain."""

    schema_version: int
    preset_name: str
    description: str
    models: ModelConfig
    detection: DetectionConfig
    reconstruction: ReconstructionConfig
    fallbacks: FallbackConfig
    runtime: RuntimeConfig

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PipelineConfig:
        required = {
            "schema_version",
            "preset_name",
            "description",
            "models",
            "detection",
            "reconstruction",
            "fallbacks",
            "runtime",
        }
        missing = sorted(required - set(value))
        unknown = sorted(set(value) - required)
        if missing or unknown:
            raise ValueError(f"Inference config keys mismatch: missing={missing}, unknown={unknown}")
        detection = dict(value["detection"])
        defaults = DetectionConfig.for_backend(detection.get("backend", "yolo"))
        config = cls(
            schema_version=int(value["schema_version"]),
            preset_name=str(value["preset_name"]),
            description=str(value["description"]),
            models=ModelConfig(**{"yolo": None, **value["models"]}),
            detection=replace(defaults, **detection),
            reconstruction=ReconstructionConfig(**dict(value["reconstruction"])),
            fallbacks=FallbackConfig(**dict(value["fallbacks"])),
            runtime=RuntimeConfig(**dict(value["runtime"])),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        resolved = resolve_asset_path(path)
        try:
            payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not read inference config {resolved}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError(f"Inference config must contain a mapping: {resolved}")
        return cls.from_mapping(payload)

    @classmethod
    def for_acquisition(
        cls,
        acquisition: str | Path | AcquisitionConfig,
        *,
        phase_overlap: bool | None = None,
        fallback: str = "production",
    ) -> PipelineConfig:
        """Resolve the automatic policy once per acquisition, before applying user overrides."""
        if phase_overlap is not None and not isinstance(phase_overlap, bool):
            raise ValueError("phase_overlap must be True, False or None")
        acq = acquisition if isinstance(acquisition, AcquisitionConfig) else AcquisitionConfig.load(acquisition)
        recovering = acq.effective_phase_retrieval_iterations > 0
        if phase_overlap is False or (phase_overlap is None and not recovering):
            return cls.preset(fallback)

        reason = None
        if not reference_grid(acq.optics):
            if phase_overlap:
                PhaseGrid(acq.optics)  # Fail before launching a detector on an invalid depth interval.
                return cls.preset("phase-overlap-scaled")
            reason = (
                "automatic selection requires 1024 px, 1024 slices, 0.6328 um wavelength, 10 um/px and "
                "100 um slice spacing. Use --phase-overlap for experimental scaling"
            )
        config = cls.preset("phase-overlap-i56")
        if reason is None and phase_overlap is None:
            recon = config.reconstruction
            weights = (config.models.depth_primary, config.models.diameter, recon.axial_correction,
                       recon.focus_comparison, recon.rim_correction)
            missing = [p for p in weights if p and not resolve_asset_path(p).is_file()]
            if missing:
                reason = "missing weights: " + ", ".join(missing)
        if reason:
            warnings.warn(f"Phase overlap unavailable ({reason}). Using {fallback}.", RuntimeWarning, stacklevel=2)
            return cls.preset(fallback)

        return config._portable_phase_runtime()

    def _portable_phase_runtime(self) -> PipelineConfig:
        # The standard installation does not require the optional GPU or CSV extras.
        try:
            cuda_kernels = find_spec("cuda.bindings") is not None
        except ModuleNotFoundError:
            cuda_kernels = False
        return self.with_runtime(
            device="auto", yolo_device="auto", fused_radial_reductions=cuda_kernels,
            particle_csv_backend="polars" if find_spec("polars") else "pandas",
        )

    @classmethod
    def preset(cls, name: str = "production") -> PipelineConfig:
        if name == "phase-overlap-scaled":
            base = cls.preset("phase-overlap")
            return replace(
                base, preset_name=name,
                description="Experimental phase overlap with physical propagation and scaled model coordinates.",
                detection=replace(base.detection, use_native_size=True),
                reconstruction=replace(base.reconstruction, scale_phase_overlap=True),
                runtime=replace(base.runtime, complex_field_cache_mib=4096),
            )._portable_phase_runtime()
        if name in {"phase-overlap-i32", "phase-overlap-i56"}:
            base = cls.preset("phase-overlap")
            taps = 56 if name == "phase-overlap-i56" else 32
            return replace(base, preset_name=name).with_runtime(
                interpolate_minip=True, minip_interpolation_taps=taps,
            )
        if name == "radial-area":
            base = cls.preset("refined-area-torch")
            return replace(
                base,
                preset_name=name,
                description="Experimental radial depth ranking and area estimation on locally refocused crops.",
                models=replace(
                    base.models,
                    depth_primary="models/experimental/depth-radial.pt",
                    diameter="models/experimental/diameter-refocused.pt",
                ),
                detection=replace(base.detection, batch_size=8, image_load_workers=4),
                reconstruction=replace(base.reconstruction, depth_scorer="radial", slice_step=8),
                runtime=replace(base.runtime, detector_cudnn_benchmark=False),
            )
        if name in {"refined-area", "refined-area-torch"}:
            base = cls.preset(name.replace("-area", ""))
            return replace(
                base,
                preset_name=name,
                description="Local focus refinement with the compact area-based diameter model.",
                models=replace(base.models, diameter="models/experimental/diameter-area.pt"),
                reconstruction=replace(base.reconstruction, diameter_calibration=None),
            )
        aliases = {
            "strict": "production.yaml",
            "production": "production.yaml",
            "portable": "portable-torch.yaml",
            "torch": "portable-torch.yaml",
            "portable-torch": "portable-torch.yaml",
            "phase-overlap": "phase-overlap.yaml",
            "refined-torch": "refined-torch.yaml",
            "refined": "refined.yaml",
        }
        try:
            filename = aliases[name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown preset {name!r}. Choose production, portable-torch, refined, refined-torch, "
                "refined-area, refined-area-torch, radial-area, phase-overlap, phase-overlap-scaled, phase-overlap-i32 or phase-overlap-i56."
            ) from exc
        return cls.load(repository_root() / "configs" / "inference" / filename)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported inference schema_version: {self.schema_version}")
        backend = self.detection.backend
        if not isinstance(self.detection.use_native_size, bool):
            raise ValueError("detection.use_native_size must be a boolean")
        if backend not in DETECTOR_WEIGHTS:
            raise ValueError(f"detection.backend must be one of {', '.join(DETECTOR_WEIGHTS)}")
        paths = self.models.paths()
        for name in self.required_model_fields():
            if not isinstance(paths.get(name), (str, Path)) or not str(paths[name]).strip():
                raise ValueError(f"models.{name} is required for this configuration")
        if not math.isfinite(self.detection.confidence) or not 0.0 <= self.detection.confidence <= 1.0:
            raise ValueError("detection.confidence must be between 0 and 1")
        if not math.isfinite(self.detection.nms_iou) or not 0.0 <= self.detection.nms_iou <= 1.0:
            raise ValueError("detection.nms_iou must be between 0 and 1")
        positive_integers = {
            "detection.image_size": self.detection.image_size,
            "detection.max_detections": self.detection.max_detections,
            "detection.batch_size": self.detection.batch_size,
            "detection.contrast_input_max": self.detection.contrast_input_max,
            "reconstruction.crop_size": self.reconstruction.crop_size,
            "reconstruction.slice_start": self.reconstruction.slice_start,
            "reconstruction.slice_step": self.reconstruction.slice_step,
            "reconstruction.slice_block": self.reconstruction.slice_block,
            "runtime.depth_batch_size": self.runtime.depth_batch_size,
            "runtime.diameter_batch_size": self.runtime.diameter_batch_size,
            "runtime.roi_image_prefetch_frames": self.runtime.roi_image_prefetch_frames,
            "runtime.hologram_prefetch_frames": self.runtime.hologram_prefetch_frames,
        }
        nonnegative_integers = {
            "detection.image_load_workers": self.detection.image_load_workers,
            "reconstruction.slice_end": self.reconstruction.slice_end,
            "runtime.roi_image_prefetch_workers": self.runtime.roi_image_prefetch_workers,
            "runtime.hologram_prefetch_workers": self.runtime.hologram_prefetch_workers,
            "runtime.minip_io_workers": self.runtime.minip_io_workers,
            "runtime.minip_interpolation_mib": self.runtime.minip_interpolation_mib,
            "runtime.wavefront_cache_mib": self.runtime.wavefront_cache_mib,
        }
        for field, value in positive_integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be positive")
        if backend == "rfdetr" and self.detection.image_size % 32:
            raise ValueError("RF-DETR Large requires detection.image_size to be a multiple of 32")
        if backend == "center" and self.detection.image_size % 2:
            raise ValueError("The center detector requires an even detection.image_size")
        if backend == "center" and self.detection.nms_iou != 1.0:
            raise ValueError("The center detector uses local peak suppression. Leave detection.nms_iou at 1.0.")
        for field, value in nonnegative_integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if not isinstance(self.reconstruction.local_refinement, bool):
            raise ValueError("reconstruction.local_refinement must be a boolean")
        correction = self.reconstruction.axial_correction
        if correction is not None:
            if not isinstance(correction, str) or not correction.strip():
                raise ValueError("reconstruction.axial_correction must be a path or null")
            if self.reconstruction.depth_scorer != "complex" or self.reconstruction.diameter_calibration is not None:
                raise ValueError("Axial correction requires complex depth without four-view diameter calibration")
        comparison = self.reconstruction.focus_comparison
        if comparison is not None:
            if not isinstance(comparison, str) or not comparison.strip():
                raise ValueError("reconstruction.focus_comparison must be a path or null")
            validate_focus_comparison(
                correction is not None, self.runtime.complex_field_cache_mib,
                self.reconstruction.complex_max_candidates, self.reconstruction.slice_step,
            )
        if not isinstance(self.reconstruction.phase_centroids, bool):
            raise ValueError("reconstruction.phase_centroids must be a boolean")
        if self.reconstruction.phase_centroids and (
            self.reconstruction.depth_scorer != "complex"
            or self.runtime.diameter_model_backend != "torch"
            or self.reconstruction.diameter_calibration is not None
        ):
            raise ValueError("Phase centroids require complex depth and the Torch phase diameter model")
        rim = self.reconstruction.rim_correction
        if rim is not None:
            if not isinstance(rim, str) or not rim.strip():
                raise ValueError("reconstruction.rim_correction must be a path or null")
            validate_rim_correction(
                comparison is not None, self.runtime.diameter_model_backend,
                self.reconstruction.slice_start, self.reconstruction.slice_end,
            )
        if not isinstance(self.reconstruction.scale_phase_overlap, bool):
            raise ValueError("reconstruction.scale_phase_overlap must be a boolean")
        if self.reconstruction.scale_phase_overlap and (
            not rim or self.reconstruction.frame_correction or self.reconstruction.slice_end != 0
            or self.runtime.interpolate_minip
        ):
            raise ValueError("Scaled phase overlap requires rim correction, full range (end 0), direct MinIP and no frame correction")
        frame = self.reconstruction.frame_correction
        if frame is not None:
            if not isinstance(frame, str) or not frame.strip():
                raise ValueError("reconstruction.frame_correction must be a path or null")
            validate_frame_correction(
                comparison is not None, self.reconstruction.phase_centroids,
                self.reconstruction.slice_start, self.reconstruction.slice_end,
            )
        if self.reconstruction.depth_scorer not in ("focus", "radial", "complex"):
            raise ValueError("reconstruction.depth_scorer must be focus, radial or complex")
        validate_complex_options(
            self.reconstruction.depth_scorer, self.runtime.complex_field_cache_mib,
            self.reconstruction.complex_max_candidates,
        )
        if self.reconstruction.depth_scorer in ("radial", "complex"):
            if not self.reconstruction.local_refinement or self.fallbacks.depth_router:
                raise ValueError("Radial depth requires local refinement with the depth router disabled")
            if self.runtime.depth_model_backend != "torch" or self.runtime.depth_cuda_graphs:
                raise ValueError("Radial depth requires the torch depth backend without depth CUDA graphs")
        calibration = self.reconstruction.diameter_calibration
        if calibration is not None and (not isinstance(calibration, str) or not calibration.strip()):
            raise ValueError("reconstruction.diameter_calibration must be a path or null")
        if (self.reconstruction.local_refinement or calibration) and self.reconstruction.crop_size != 64:
            raise ValueError("Local refinement and diameter calibration require 64 px crops")
        validate_minip_taps(self.runtime.minip_interpolation_taps, self.runtime.interpolate_minip)
        if self.runtime.particle_csv_backend not in ("pandas", "polars"):
            raise ValueError("runtime.particle_csv_backend must be pandas or polars")
        if self.runtime.depth_model_backend not in {"torch", "tensorrt"}:
            raise ValueError("runtime.depth_model_backend must be torch or tensorrt")
        for name in (
            "depth_cuda_graphs", "reuse_depth_crops", "depth_input_reuse", "fuse_ifft_normalization",
            "detector_cudnn_benchmark", "inline_stages", "fused_radial_reductions", "fuse_minip_normalization",
            "interpolate_minip", "overlap_detection_roi",
        ):
            if not isinstance(getattr(self.runtime, name), bool):
                raise ValueError(f"runtime.{name} must be a boolean")
        if self.runtime.fused_radial_reductions and self.reconstruction.depth_scorer == "focus":
            raise ValueError("runtime.fused_radial_reductions requires radial depth")
        if self.runtime.diameter_model_backend not in {"torch", "tensorrt"}:
            raise ValueError("runtime.diameter_model_backend must be torch or tensorrt")
        if not self.runtime.device.strip() or not self.runtime.yolo_device.strip():
            raise ValueError("runtime device values must not be empty")
        if self.runtime.strict_backend and {
            self.runtime.depth_model_backend,
            self.runtime.diameter_model_backend,
        } != {"tensorrt"}:
            raise ValueError("strict_backend requires TensorRT for both learned reconstruction models")
        if self.runtime.strict_backend and (
            self.runtime.device == "auto" or self.runtime.yolo_device == "auto"
        ):
            raise ValueError("strict_backend requires explicit CUDA device values")
        if (
            not math.isfinite(self.fallbacks.depth_router_max_diameter_um)
            or self.fallbacks.depth_router_max_diameter_um <= 0
        ):
            raise ValueError("fallbacks.depth_router_max_diameter_um must be positive")
        if (
            not math.isfinite(self.fallbacks.diameter_ratio_threshold)
            or not 0.0 < self.fallbacks.diameter_ratio_threshold < 1.0
        ):
            raise ValueError("fallbacks.diameter_ratio_threshold must be between 0 and 1")
        if (
            not math.isfinite(self.fallbacks.diameter_min_bbox_side_um)
            or self.fallbacks.diameter_min_bbox_side_um <= 0
        ):
            raise ValueError("fallbacks.diameter_min_bbox_side_um must be positive")

    def model_paths(self, root: Path | None = None) -> dict[str, Path]:
        return {key: resolve_asset_path(value, root) for key, value in self.models.paths().items()}

    def required_model_fields(self) -> set[str]:
        fields = {self.detection.backend, "depth_primary", "diameter"}
        if self.fallbacks.depth_router:
            fields.add("depth_fallback")
        return fields

    def require_model_files(self, root: Path | None = None) -> dict[str, Path]:
        paths = self.model_paths(root)
        required = self.required_model_fields()
        missing = [f"{key}: {path}" for key, path in paths.items() if key in required and not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing model artifacts:\n- " + "\n- ".join(missing))
        return paths

    def with_runtime(self, **changes: Any) -> PipelineConfig:
        updated = replace(self, runtime=replace(self.runtime, **changes))
        updated.validate()
        return updated

    def with_models(self, **changes: Any) -> PipelineConfig:
        updated = replace(self, models=replace(self.models, **changes))
        updated.validate()
        return updated

    def with_detector(self, backend: str, *, weights: str | Path | None = None) -> PipelineConfig:
        """Switch just the MinIP detector, preserving runtime and downstream model choices."""
        defaults = DetectionConfig.for_backend(backend)
        detection = self.detection
        if backend != detection.backend:
            detection = replace(
                detection,
                backend=backend,
                confidence=defaults.confidence,
                nms_iou=defaults.nms_iou,
                contrast_input_max=defaults.contrast_input_max,
            )
        path = str(weights) if weights is not None else self.models.paths().get(backend, DETECTOR_WEIGHTS[backend])
        return replace(self, detection=detection).with_models(**{backend: path})

    def with_fallbacks(self, **changes: Any) -> PipelineConfig:
        updated = replace(self, fallbacks=replace(self.fallbacks, **changes))
        updated.validate()
        return updated

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "models": self.models.paths()}
