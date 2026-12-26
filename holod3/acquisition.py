"""Validated, portable descriptions of hologram acquisitions.

An acquisition file describes images and optical geometry.  It intentionally
does not contain model paths, GPU choices, or training settings; those belong
to an inference preset.  Relative paths are resolved from the acquisition
file, which makes a complete acquisition directory movable as one unit.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

HolographyMode = Literal["dual_phase_retrieval", "single_gabor"]
GABOR_MODEL_WARNING = (
    "Single-Gabor uses one intensity image with zero initial phase. "
    "The supplied depth and diameter models were trained on dual-camera phase retrieval; "
    "single-Gabor accuracy is not validated."
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _natural_key(value: str) -> list[str | int]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


@dataclass(frozen=True)
class TransformStep:
    """One image transformation applied to a normalized grayscale array."""

    function: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: Any) -> TransformStep:
        if isinstance(value, str):
            return cls(function=value)
        if not isinstance(value, Mapping):
            raise ValueError("Each transform must be a function string or a mapping.")
        unknown = sorted(set(value) - {"function", "kwargs"})
        if unknown or "function" not in value:
            raise ValueError(f"Transform keys mismatch: missing function or unknown={unknown}")
        kwargs = value.get("kwargs", {})
        if not isinstance(kwargs, Mapping):
            raise ValueError("transform.kwargs must be a mapping")
        return cls(function=str(value["function"]), kwargs=dict(kwargs))


@dataclass(frozen=True)
class FrameSources:
    """Directories containing synchronized images with matching file stems."""

    primary_holograms: str
    secondary_holograms: str | None = None
    minip: str | None = None


@dataclass(frozen=True)
class OpticsConfig:
    """Optical geometry in micrometres and pixels."""

    wavelength_um: float
    pixel_pitch_um: float
    image_size_px: int | tuple[int, int]
    reconstruction_start_um: float
    slice_spacing_um: float
    slice_count: int
    phase_retrieval_distance_um: float | None = None

    def __post_init__(self) -> None:
        size = self.image_size_px
        if isinstance(size, (tuple, list)):
            if len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
                raise ValueError("optics.image_size_px must be a side length or [width, height] in positive integers")
            object.__setattr__(self, "image_size_px", size[0] if size[0] == size[1] else tuple(size))
        elif type(size) is not int:
            raise ValueError("optics.image_size_px must be an integer or [width, height]")

    @property
    def image_shape(self) -> tuple[int, int]:
        """Native array order. The YAML pair is width first."""
        size = self.image_size_px
        return (size[1], size[0]) if isinstance(size, tuple) else (size, size)

    @property
    def image_side(self) -> int:
        """Side of the square working field, distinct from the measured aperture."""
        return max(self.image_shape)


@dataclass(frozen=True)
class ReconstructionSettings:
    """Numerical settings that affect reconstructed images."""

    phase_retrieval_iterations: int = 3
    fft_padding_side: int = 1536
    minip_slice_step: int = 2


@dataclass(frozen=True)
class CalibrationConfig:
    """Optional spatial calibration applied to the secondary image."""

    secondary_distortion_coefficients: str | None = None


@dataclass(frozen=True)
class BackgroundRemovalConfig:
    """Optional temporal background correction, with intensity levels in [0, 255]."""

    enabled: bool = False
    window: int = 129
    anchor_stride: int = 32
    batch_size: int = 16
    lowpass: int = 0
    target_level: float | None = None
    median_backend: str = "auto"
    save_workers: int = 4

    @classmethod
    def from_mapping(cls, value: Any) -> BackgroundRemovalConfig:
        if not isinstance(value, Mapping):
            raise ValueError("background_removal must be a mapping")
        unknown = sorted(set(value) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown background_removal keys: {unknown}")
        return cls(**dict(value))

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("background_removal.enabled must be a boolean")
        for name in ("window", "anchor_stride", "batch_size", "lowpass", "save_workers"):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, int):
                raise ValueError(f"background_removal.{name} must be an integer")
            minimum = 0 if name in {"lowpass", "save_workers"} else 1
            if number < minimum:
                raise ValueError(f"background_removal.{name} must be at least {minimum}")
        if self.window % 2 == 0:
            raise ValueError("background_removal.window must be odd")
        if self.median_backend not in ("auto", "torch", "cuda-window", "cuda-rolling"):
            raise ValueError("background_removal.median_backend must be auto, torch, cuda-window, or cuda-rolling")
        if self.median_backend == "cuda-rolling" and self.window > 255:
            raise ValueError("background_removal.window must be <= 255 for cuda-rolling")
        if self.target_level is not None and (
            isinstance(self.target_level, bool)
            or not isinstance(self.target_level, (int, float))
            or not math.isfinite(self.target_level)
            or not 0 <= self.target_level <= 255
        ):
            raise ValueError("background_removal.target_level must be finite and in [0, 255]")


@dataclass(frozen=True)
class FrameRecord:
    """Resolved files for one synchronized frame."""

    stem: str
    primary: Path
    secondary: Path | None
    minip: Path | None


@dataclass(frozen=True)
class AcquisitionConfig:
    """A complete, model-independent acquisition contract."""

    schema_version: int
    name: str
    description: str
    mode: HolographyMode
    frames: FrameSources
    optics: OpticsConfig
    reconstruction: ReconstructionSettings = field(default_factory=ReconstructionSettings)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    transforms: dict[str, tuple[TransformStep, ...]] = field(default_factory=dict)
    background_removal: BackgroundRemovalConfig = field(default_factory=BackgroundRemovalConfig)
    source_path: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        source_path: str | Path | None = None,
    ) -> AcquisitionConfig:
        required = {"schema_version", "name", "description", "mode", "frames", "optics"}
        optional = {"reconstruction", "calibration", "transforms", "background_removal"}
        missing = sorted(required - set(value))
        unknown = sorted(set(value) - required - optional)
        if missing or unknown:
            raise ValueError(f"Acquisition config keys mismatch: missing={missing}, unknown={unknown}")

        transform_value = value.get("transforms", {})
        if not isinstance(transform_value, Mapping):
            raise ValueError("transforms must be a mapping")
        allowed_roles = {"minip", "primary", "secondary"}
        unknown_roles = sorted(set(transform_value) - allowed_roles)
        if unknown_roles:
            raise ValueError(f"Unknown transform roles: {unknown_roles}")
        transforms: dict[str, tuple[TransformStep, ...]] = {}
        for role in allowed_roles:
            steps = transform_value.get(role, [])
            if not isinstance(steps, list):
                raise ValueError(f"transforms.{role} must be a list")
            transforms[role] = tuple(TransformStep.from_value(item) for item in steps)

        optics = OpticsConfig(**dict(value["optics"]))
        settings = dict(value.get("reconstruction", {}))
        side = optics.image_side
        default_side = ReconstructionSettings.fft_padding_side
        # Keep the original default when it is valid for an existing file.
        if settings.get("fft_padding_side") == "auto" or (
            "fft_padding_side" not in settings and (side > default_side or (default_side - side) % 2)
        ):
            settings["fft_padding_side"] = side + 2 * ((side + 3) // 4)
        config = cls(
            schema_version=int(value["schema_version"]),
            name=str(value["name"]),
            description=str(value["description"]),
            mode=str(value["mode"]),  # type: ignore[arg-type]
            frames=FrameSources(**dict(value["frames"])),
            optics=optics,
            reconstruction=ReconstructionSettings(**settings),
            calibration=CalibrationConfig(**dict(value.get("calibration", {}))),
            transforms=transforms,
            background_removal=BackgroundRemovalConfig.from_mapping(value.get("background_removal", {})),
            source_path=Path(source_path).expanduser().resolve() if source_path is not None else None,
        )
        config.validate_schema()
        return config

    @classmethod
    def load(cls, path: str | Path) -> AcquisitionConfig:
        resolved = Path(path).expanduser().resolve()
        try:
            value = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not read acquisition config {resolved}: {exc}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"Acquisition config must contain a mapping: {resolved}")
        return cls.from_mapping(value, source_path=resolved)

    @property
    def base_dir(self) -> Path:
        if self.source_path is None:
            raise ValueError("Path resolution requires an acquisition loaded from a file.")
        return self.source_path.parent

    def resolve_path(self, value: str | None) -> Path | None:
        if value is None:
            return None
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def primary_dir(self) -> Path:
        path = self.resolve_path(self.frames.primary_holograms)
        assert path is not None
        return path

    @property
    def secondary_dir(self) -> Path | None:
        return self.resolve_path(self.frames.secondary_holograms)

    @property
    def minip_dir(self) -> Path | None:
        return self.resolve_path(self.frames.minip)

    @property
    def distortion_coefficients_path(self) -> Path | None:
        return self.resolve_path(self.calibration.secondary_distortion_coefficients)

    @property
    def effective_phase_retrieval_iterations(self) -> int:
        """Single Gabor always bypasses retrieval, even with inherited dual-camera settings."""
        return self.reconstruction.phase_retrieval_iterations if self.mode == "dual_phase_retrieval" else 0

    def validate_camera_mode(self) -> None:
        if self.mode not in {"dual_phase_retrieval", "single_gabor"}:
            raise ValueError("mode must be dual_phase_retrieval or single_gabor")
        if self.mode == "dual_phase_retrieval":
            if not self.frames.secondary_holograms:
                raise ValueError("dual_phase_retrieval requires frames.secondary_holograms")
            if self.optics.phase_retrieval_distance_um is None:
                raise ValueError("dual_phase_retrieval requires optics.phase_retrieval_distance_um")
        if self.mode == "single_gabor" and self.frames.secondary_holograms is not None:
            raise ValueError("single_gabor accepts one hologram directory; omit frames.secondary_holograms")

    def validate_schema(self) -> None:
        self.background_removal.validate()
        if self.background_removal.enabled and self.frames.minip is not None:
            raise ValueError(
                "background_removal.enabled requires frames.minip: null so MinIP and depth/diameter "
                "use the same corrected holograms."
            )
        if self.schema_version != 1:
            raise ValueError(f"Unsupported acquisition schema_version: {self.schema_version}")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        self.validate_camera_mode()
        positive = {
            "optics.wavelength_um": self.optics.wavelength_um,
            "optics.pixel_pitch_um": self.optics.pixel_pitch_um,
            "optics.image_size_px": self.optics.image_side,
            "optics.slice_spacing_um": self.optics.slice_spacing_um,
            "optics.slice_count": self.optics.slice_count,
            "reconstruction.fft_padding_side": self.reconstruction.fft_padding_side,
            "reconstruction.minip_slice_step": self.reconstruction.minip_slice_step,
        }
        integer_fields = {
            "optics.image_size_px": self.optics.image_side,
            "optics.slice_count": self.optics.slice_count,
            "reconstruction.phase_retrieval_iterations": self.reconstruction.phase_retrieval_iterations,
            "reconstruction.fft_padding_side": self.reconstruction.fft_padding_side,
            "reconstruction.minip_slice_step": self.reconstruction.minip_slice_step,
        }
        for label, number in integer_fields.items():
            if isinstance(number, bool) or not isinstance(number, int):
                raise ValueError(f"{label} must be an integer")
        for label, number in positive.items():
            if not math.isfinite(float(number)) or float(number) <= 0:
                raise ValueError(f"{label} must be positive")
        if not math.isfinite(float(self.optics.reconstruction_start_um)):
            raise ValueError("optics.reconstruction_start_um must be finite")
        phase_distance = self.optics.phase_retrieval_distance_um
        if phase_distance is not None and (
            not math.isfinite(float(phase_distance)) or float(phase_distance) <= 0
        ):
            raise ValueError("optics.phase_retrieval_distance_um must be positive when provided")
        if self.reconstruction.phase_retrieval_iterations < 0:
            raise ValueError("reconstruction.phase_retrieval_iterations must be non-negative")
        if self.reconstruction.fft_padding_side < self.optics.image_side:
            raise ValueError("reconstruction.fft_padding_side must be at least optics.image_size_px")
        if (self.reconstruction.fft_padding_side - self.optics.image_side) % 2:
            raise ValueError("fft padding minus image size must be even for a centred crop")

    @staticmethod
    def _image_map(directory: Path, label: str) -> dict[str, Path]:
        if not directory.is_dir():
            raise FileNotFoundError(f"{label} directory does not exist: {directory}")
        by_stem: dict[str, Path] = {}
        with os.scandir(directory) as entries:
            for entry in entries:
                stem, _, extension = entry.name.rpartition(".")
                if not stem or f".{extension.lower()}" not in IMAGE_SUFFIXES:
                    continue
                path = Path(entry.path)
                # Reuse the directory's file type. Keep Path's handling of broken or cyclic links.
                is_file = path.is_file() if entry.is_symlink() else entry.is_file()
                if not is_file:
                    continue
                if stem in by_stem:
                    raise ValueError(f"{label} has duplicate image stem {stem!r}: {directory}")
                by_stem[stem] = path
        if not by_stem:
            raise FileNotFoundError(f"{label} directory contains no supported images: {directory}")
        return by_stem

    def frame_records(self, *, require_minip: bool = False) -> list[FrameRecord]:
        """Resolve synchronized frames and reject partial or ambiguous inputs."""

        primary = self._image_map(self.primary_dir, "primary hologram")
        if self.background_removal.enabled and len(primary) < 2:
            raise ValueError("Background removal requires at least two source frames; disable it for an isolated hologram.")
        secondary_dir = self.secondary_dir
        secondary = self._image_map(secondary_dir, "secondary hologram") if secondary_dir is not None else None
        minip_dir = self.minip_dir
        minip = self._image_map(minip_dir, "MinIP") if minip_dir is not None else None
        if require_minip and minip is None:
            raise FileNotFoundError("This operation requires frames.minip, but the acquisition generates it from raw data.")

        expected = set(primary)
        comparisons = [("secondary hologram", secondary), ("MinIP", minip)]
        for label, mapping in comparisons:
            if mapping is None:
                continue
            missing = sorted(expected - set(mapping), key=_natural_key)
            extra = sorted(set(mapping) - expected, key=_natural_key)
            if missing or extra:
                sample_missing = missing[:5]
                sample_extra = extra[:5]
                raise ValueError(
                    f"{label} stems do not match primary holograms: "
                    f"missing={sample_missing} ({len(missing)} total), extra={sample_extra} ({len(extra)} total)"
                )

        self.load_distortion_coefficients()

        # Only the primary camera sets frame order. Preserve the filename tie-break
        # for stems with identical natural keys, such as "1" and "01".
        names = sorted(primary, key=lambda stem: _natural_key(primary[stem].name))
        return [
            FrameRecord(
                stem=stem,
                primary=primary[stem],
                secondary=secondary[stem] if secondary is not None else None,
                minip=minip[stem] if minip is not None else None,
            )
            for stem in sorted(names, key=_natural_key)
        ]

    def load_distortion_coefficients(self) -> np.ndarray | None:
        """Load and validate the optional 12-value quadratic calibration."""

        path = self.distortion_coefficients_path
        if path is None:
            return None
        if not path.is_file():
            raise FileNotFoundError(f"Distortion coefficient file does not exist: {path}")
        raw = np.loadtxt(path, dtype=np.float64)
        values = raw[:, 0] if raw.ndim == 2 else raw
        if values.shape != (12,):
            raise ValueError(f"Distortion calibration must contain 12 coefficients: {path}")
        if not np.isfinite(values).all():
            raise ValueError(f"Distortion calibration contains NaN or infinite values: {path}")
        return values

    def validate_image_contracts(self, records: list[FrameRecord] | None = None) -> list[FrameRecord]:
        """Execute configured transforms and verify every input image shape."""

        from holod3.transforms import apply_transforms, load_transformed_image

        selected = records if records is not None else self.frame_records()
        expected = self.optics.image_shape
        sensor_shapes: dict[str, tuple[int, int]] = {}
        for record in selected:
            for role, path in (
                ("primary", record.primary),
                ("secondary", record.secondary),
                ("minip", record.minip),
            ):
                if path is None:
                    continue
                if self.background_removal.enabled and role != "minip":
                    from src.preprocessing.backrem_adaptive import load_gray

                    raw = load_gray(path)
                    previous_shape = sensor_shapes.setdefault(role, raw.shape)
                    if raw.shape != previous_shape:
                        raise ValueError(f"Background removal requires consistent {role} sensor dimensions: {path}")
                    lowpass = self.background_removal.lowpass
                    if lowpass > 1 and lowpass // 2 >= min(raw.shape):
                        raise ValueError("background_removal.lowpass is too large for the input image dimensions")
                    image = apply_transforms(raw, self.transform_steps(role), base_dir=self.base_dir)
                else:
                    image = load_transformed_image(path, self.transform_steps(role), base_dir=self.base_dir)
                if image.shape != expected:
                    raise ValueError(
                        f"{role} frame {record.stem!r} has shape {image.shape}; "
                        f"expected {expected} after transforms."
                    )
        return selected

    def selected_records(
        self,
        *,
        limit: int = 0,
        start_index: int | None = None,
        end_index: int | None = None,
    ) -> list[FrameRecord]:
        if limit < 0:
            raise ValueError("limit must be zero or greater")
        if start_index is not None and start_index < 0:
            raise ValueError("start_index must be zero or greater")
        if end_index is not None and end_index < 0:
            raise ValueError("end_index must be zero or greater")
        if start_index is not None and end_index is not None and end_index < start_index:
            raise ValueError("end_index must be greater than or equal to start_index")
        records = self.frame_records()
        first = max(0, start_index or 0)
        last = len(records) if end_index is None else min(len(records), end_index + 1)
        selected = records[first:last]
        if limit > 0:
            selected = selected[:limit]
        if not selected:
            raise ValueError("No acquisition frames were selected.")
        return selected

    def transform_steps(self, role: str) -> tuple[TransformStep, ...]:
        return self.transforms.get(role, ())

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("source_path", None)
        if isinstance(self.optics.image_size_px, tuple):
            value["optics"]["image_size_px"] = list(self.optics.image_size_px)
        value["transforms"] = {
            role: [asdict(step) for step in steps]
            for role, steps in self.transforms.items()
            if steps
        }
        return value
