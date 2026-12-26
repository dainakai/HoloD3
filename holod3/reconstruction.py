"""Shared dual-camera and single-hologram reconstruction primitives."""

from __future__ import annotations

import math
import warnings
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import torch

from holod3.acquisition import AcquisitionConfig, FrameRecord
from holod3.config import validate_minip_taps
from holod3.transforms import BUILTINS, load_transformed_image, save_grayscale_png


@dataclass(frozen=True)
class PropagationSetup:
    image_size: int
    padding_side: int
    slice_count: int
    slice_spacing_um: float
    reconstruction_start_um: float
    phase_forward: torch.Tensor | None
    phase_inverse: torch.Tensor | None
    initial_transfer: torch.Tensor
    slice_transfer: torch.Tensor
    distortion_coefficients: np.ndarray | None


def transfer_sqrt_array(size: int, wavelength_um: float, pixel_pitch_um: float, device: torch.device) -> torch.Tensor:
    axis = torch.arange(size, device=device, dtype=torch.float32) - (size // 2)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    scale = float(wavelength_um) / float(size) / float(pixel_pitch_um)
    value = 1.0 - (xx * scale) ** 2 - (yy * scale) ** 2
    if bool((value < 0).any().item()):
        raise ValueError(
            "The optical sampling produces evanescent frequencies. Increase pixel_pitch_um or adjust image_size_px."
        )
    return value


def transfer(distance_um: float, wavelength_um: float, sqrt_part: torch.Tensor) -> torch.Tensor:
    phase = (2.0 * math.pi * float(distance_um) / float(wavelength_um)) * torch.sqrt(sqrt_part)
    return torch.exp(1j * phase).to(torch.complex64)


def build_propagation_setup(config: AcquisitionConfig, device: torch.device) -> PropagationSetup:
    optics = config.optics
    numerical = config.reconstruction
    padded_sqrt = transfer_sqrt_array(
        numerical.fft_padding_side,
        optics.wavelength_um,
        optics.pixel_pitch_um,
        device,
    )
    phase_forward = phase_inverse = None
    if config.mode == "dual_phase_retrieval":
        assert optics.phase_retrieval_distance_um is not None
        height, width = optics.image_shape
        if height == width:
            base_sqrt = transfer_sqrt_array(height, optics.wavelength_um, optics.pixel_pitch_um, device)
        else:
            # Impose camera constraints only on measured pixels, with native frequency bins.
            fy = torch.fft.fftshift(torch.fft.fftfreq(height, d=optics.pixel_pitch_um, device=device))
            fx = torch.fft.fftshift(torch.fft.fftfreq(width, d=optics.pixel_pitch_um, device=device))
            base_sqrt = 1 - optics.wavelength_um**2 * (fy[:, None].square() + fx.square())
            if (base_sqrt < 0).any():
                raise ValueError("The optical sampling produces evanescent frequencies")
        phase_forward = transfer(optics.phase_retrieval_distance_um, optics.wavelength_um, base_sqrt)
        phase_inverse = transfer(-optics.phase_retrieval_distance_um, optics.wavelength_um, base_sqrt)

    coefficients = config.load_distortion_coefficients()

    return PropagationSetup(
        image_size=optics.image_side,
        padding_side=numerical.fft_padding_side,
        slice_count=optics.slice_count,
        slice_spacing_um=optics.slice_spacing_um,
        reconstruction_start_um=optics.reconstruction_start_um,
        phase_forward=phase_forward,
        phase_inverse=phase_inverse,
        initial_transfer=torch.fft.ifftshift(
            transfer(-optics.reconstruction_start_um, optics.wavelength_um, padded_sqrt)
        ),
        slice_transfer=torch.fft.ifftshift(transfer(-optics.slice_spacing_um, optics.wavelength_um, padded_sqrt)),
        distortion_coefficients=coefficients,
    )


# Only the last square calibration is retained, never an image. At 2048²
# an intp index and a boolean mask occupy at most 36 MiB on a 64-bit host.
_CALIBRATION_LIMIT = 2048
_CALIBRATION_LOCK = Lock()


def _quadratic_coordinates(side: int, coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.arange(1, side + 1, dtype=np.float64)
    i, j = axis[:, None], axis[None, :]

    def coordinate(c: np.ndarray) -> np.ndarray:
        # Keep multiplication and addition order, including ties at half pixels.
        return np.rint(
            c[0] + c[1] * j + c[2] * i + c[3] * j * j + c[4] * i * j + c[5] * i * i
        ).astype(np.int64)

    x = coordinate(coefficients[:6])
    y = coordinate(coefficients[6:])
    valid = (x >= 1) & (x <= side) & (y >= 1) & (y <= side)
    return x, y, valid


@lru_cache(maxsize=1)
def _calibration_map(side: int, packed: bytes) -> tuple[np.ndarray, np.ndarray]:
    x, y, valid = _quadratic_coordinates(side, np.frombuffer(packed, dtype=np.float64))
    invalid = ~valid
    # Invalid coordinates still need a safe gather index before mean filling.
    x[invalid] = 1
    y[invalid] = 1
    index = ((y - 1) * side + x - 1).astype(np.intp, copy=False)
    index.setflags(write=False)
    invalid.setflags(write=False)
    return index, invalid


def quadratic_distortion_correction(image: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Apply the original 12-coefficient, one-based quadratic calibration."""

    height, width = image.shape
    if height != width:
        raise ValueError(f"Quadratic calibration requires a square image, got {image.shape}.")
    if (
        0 < height <= _CALIBRATION_LIMIT and image.dtype == np.float32 and image.flags.c_contiguous
        and isinstance(coefficients, np.ndarray) and coefficients.shape == (12,) and coefficients.dtype == np.float64
    ):
        # A cold lru_cache can otherwise build the same map in every loader thread.
        # A value key also covers calibration files replaced or modified in place.
        with _CALIBRATION_LOCK:
            index, invalid = _calibration_map(height, coefficients.tobytes())
        output = image.take(index)
        output[invalid] = float(image.mean())
        return output
    ref_x, ref_y, valid = _quadratic_coordinates(height, coefficients)
    output = np.full_like(image, float(image.mean()), dtype=np.float32)
    output[valid] = image[ref_y[valid] - 1, ref_x[valid] - 1]
    return output


def phase_retrieval_wavefront(
    primary: torch.Tensor,
    secondary: torch.Tensor,
    forward: torch.Tensor,
    inverse: torch.Tensor,
    iterations: int,
) -> torch.Tensor:
    primary_amplitude = torch.sqrt(torch.clamp(primary, min=0.0))
    secondary_amplitude = torch.sqrt(torch.clamp(secondary, min=0.0))
    wavefront = primary_amplitude.to(torch.complex64)
    forward_unshifted = torch.fft.ifftshift(forward)
    inverse_unshifted = torch.fft.ifftshift(inverse)
    for _ in range(int(iterations)):
        at_secondary = torch.fft.ifft2(torch.fft.fft2(wavefront) * forward_unshifted)
        at_secondary = secondary_amplitude * torch.exp(1j * torch.angle(at_secondary))
        wavefront = torch.fft.ifft2(torch.fft.fft2(at_secondary) * inverse_unshifted)
        wavefront = primary_amplitude * torch.exp(1j * torch.angle(wavefront))
    return wavefront


def gabor_wavefront(primary: torch.Tensor) -> torch.Tensor:
    """Create the zero-phase inline-Gabor wavefront from one intensity image."""

    return torch.sqrt(torch.clamp(primary, min=0.0)).to(torch.complex64)


def load_wavefront(
    config: AcquisitionConfig,
    record: FrameRecord,
    setup: PropagationSetup,
    device: torch.device,
) -> torch.Tensor:
    primary_np, secondary_np = load_frame_arrays(config, record, setup)
    return wavefront_from_arrays(config, primary_np, secondary_np, setup, device)


def load_frame_arrays(
    config: AcquisitionConfig,
    record: FrameRecord,
    setup: PropagationSetup,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load, transform, calibrate, and shape-check one frame on the CPU."""

    if config.background_removal.enabled:
        raise ValueError(
            "Prepare temporal backgrounds with prepare_background_holograms or HoloD3Pipeline.run "
            "before loading a wavefront."
        )
    primary_np = load_transformed_image(
        record.primary,
        config.transform_steps("primary"),
        base_dir=config.base_dir,
    )
    expected = config.optics.image_shape
    if primary_np.shape != expected:
        raise ValueError(
            f"Primary frame {record.primary.name} has shape {primary_np.shape}; "
            f"expected {expected} after transforms."
        )
    if config.mode == "single_gabor":
        return primary_np, None

    if record.secondary is None or setup.phase_forward is None or setup.phase_inverse is None:
        raise RuntimeError("Dual-camera reconstruction is missing a synchronized secondary image or transfer.")
    secondary_np = load_transformed_image(
        record.secondary,
        config.transform_steps("secondary"),
        base_dir=config.base_dir,
    )
    if secondary_np.shape != expected:
        raise ValueError(
            f"Secondary frame {record.secondary.name} has shape {secondary_np.shape}; "
            f"expected {expected} after transforms."
        )
    if setup.distortion_coefficients is not None:
        height, width = expected
        if height != width:
            canvas = np.full((setup.image_size, setup.image_size), secondary_np.mean(), dtype=secondary_np.dtype)
            canvas[:height, :width] = secondary_np
            secondary_np = canvas
        secondary_np = quadratic_distortion_correction(secondary_np, setup.distortion_coefficients)[:height, :width]
    return primary_np, secondary_np


def wavefront_from_arrays(
    config: AcquisitionConfig,
    primary_np: np.ndarray,
    secondary_np: np.ndarray | None,
    setup: PropagationSetup,
    device: torch.device,
) -> torch.Tensor:
    """Move prepared arrays to a device and construct the configured wavefront."""

    primary = torch.from_numpy(primary_np).to(device=device, dtype=torch.float32)
    if config.mode == "single_gabor":
        field = gabor_wavefront(primary)
    else:
        if secondary_np is None or setup.phase_forward is None or setup.phase_inverse is None:
            raise RuntimeError("Dual-camera reconstruction is missing a secondary image or transfer.")
        secondary = torch.from_numpy(secondary_np).to(device=device, dtype=torch.float32)
        field = phase_retrieval_wavefront(
            primary, secondary, setup.phase_forward, setup.phase_inverse,
            config.reconstruction.phase_retrieval_iterations,
        )
    height, width = field.shape
    if height == width:
        return field
    # Pad only after phase retrieval. The sensor origin and pixel spacing are unchanged.
    canvas = field.new_empty((setup.image_size, setup.image_size))
    canvas.fill_(field.mean())
    canvas[:height, :width] = field
    return canvas


def mean_pad_wavefront(wavefront: torch.Tensor, side: int) -> torch.Tensor:
    input_side = int(wavefront.shape[-1])
    padded = torch.empty((side, side), device=wavefront.device, dtype=torch.complex64)
    padded.fill_(wavefront.mean())
    offset = (side - input_side) // 2
    padded[offset : offset + input_side, offset : offset + input_side] = wavefront
    return padded


def minimum_intensity_projection(
    wavefront: torch.Tensor,
    setup: PropagationSetup,
    *,
    slice_step: int = 1,
    backend: str = "auto",
    fuse_normalization: bool = False,
) -> torch.Tensor:
    """Reconstruct the same planes with optional fused CUDA intensity reduction.

    ``torch`` retains the reference implementation. ``auto`` uses the CUDA
    kernel when available, otherwise Torch; ``cuda`` requires the kernel.
    On CUDA, ``fuse_normalization`` scales the central crop in the reduction
    kernel. Differentiable calls retain the Torch path and its autograd behavior.
    """

    if backend not in {"auto", "torch", "cuda"}:
        raise ValueError("MinIP backend must be auto, torch, or cuda")
    eligible = wavefront.device.type == "cuda" and wavefront.dtype == torch.complex64
    eligible = eligible and not (
        torch.is_grad_enabled()
        and any(tensor.requires_grad for tensor in (wavefront, setup.initial_transfer, setup.slice_transfer))
    )
    updater = _cuda_minip_updater(wavefront.device.index) if eligible and backend != "torch" else None
    if updater is None:
        if backend == "cuda":
            raise RuntimeError("CUDA MinIP requires a complex64 CUDA wavefront, inference, and working cuda-python/NVRTC")
        return _minimum_intensity_projection_torch(wavefront, setup, slice_step=slice_step)

    step = max(1, int(slice_step))
    if setup.slice_count < 1:
        raise RuntimeError("No reconstruction slices were selected.")
    offset = (setup.padding_side - setup.image_size) // 2
    frequency = torch.fft.fft2(mean_pad_wavefront(wavefront, setup.padding_side)) * setup.initial_transfer
    field = None if fuse_normalization else torch.empty_like(frequency)
    projection = torch.ones((setup.image_size, setup.image_size), device=wavefront.device, dtype=torch.float32)
    # Keep the reference's T**step arithmetic, including step=1, and recurrence.
    step_transfer = setup.slice_transfer**step if setup.slice_count > step else None
    quadrant = None
    if field is None and step_transfer is not None:
        quadrant = updater.prepare_even_transfer(frequency, step_transfer)
    for slice_index in range(0, setup.slice_count, step):
        if slice_index and quadrant is None:
            frequency.mul_(step_transfer)
        if field is None:
            # The out= variant copies the whole padded field. Consume cuFFT's
            # unscaled result directly and normalize only the measured pixels.
            # The transform has its own output. The reduction can advance
            # the spectrum for the next plane on the same stream.
            advance = (frequency, quadrant) if quadrant is not None and slice_index + step < setup.slice_count else None
            updater.update(
                torch.fft.ifft2(frequency, norm="forward"), projection, offset,
                normalize_ifft=True, advance=advance,
            )
        else:
            torch.fft.ifft2(frequency, out=field)
            updater.update(field, projection, offset)
    return projection


@lru_cache(maxsize=8)
def _cuda_minip_updater(device_index: int) -> Any:
    try:
        from src.common.cuda_minip_kernels import CudaMinIPUpdater

        return CudaMinIPUpdater.build(device_index)
    except (ImportError, OSError, RuntimeError) as exc:
        warnings.warn(f"CUDA MinIP kernel unavailable; using Torch ({type(exc).__name__}).", RuntimeWarning, stacklevel=2)
        return None


def _minimum_intensity_projection_torch(
    wavefront: torch.Tensor,
    setup: PropagationSetup,
    *,
    slice_step: int = 1,
) -> torch.Tensor:
    """Original arithmetic and allocation order, retained as the portable oracle."""

    offset = (setup.padding_side - setup.image_size) // 2
    frequency = torch.fft.fft2(mean_pad_wavefront(wavefront, setup.padding_side)) * setup.initial_transfer
    projection: torch.Tensor | None = None
    previous_slice = 0
    for slice_index in range(0, setup.slice_count, max(1, int(slice_step))):
        gap = slice_index - previous_slice
        if gap:
            frequency = frequency * (setup.slice_transfer**gap)
        previous_slice = slice_index
        field = torch.fft.ifft2(frequency)
        intensity = (field.real.square() + field.imag.square()).clamp_(0.0, 1.0)
        central = intensity[offset : offset + setup.image_size, offset : offset + setup.image_size]
        projection = central if projection is None else torch.minimum(projection, central)
    if projection is None:
        raise RuntimeError("No reconstruction slices were selected.")
    return projection


def _minip_inputs(
    config: AcquisitionConfig,
    records: list[FrameRecord],
    setup: PropagationSetup,
    pool: ThreadPoolExecutor | None,
    workers: int,
) -> Iterator[tuple[FrameRecord, np.ndarray, np.ndarray | None]]:
    """Read ahead at most one frame per worker, consuming frames in acquisition order."""

    def load(record: FrameRecord) -> tuple[np.ndarray, np.ndarray | None]:
        if record.minip is not None:
            return load_transformed_image(record.minip, config.transform_steps("minip"), base_dir=config.base_dir), None
        return load_frame_arrays(config, record, setup)

    if pool is None:
        for record in records:
            yield record, *load(record)
        return

    pending = deque(pool.submit(load, record) for record in records[:workers])
    for index, record in enumerate(records):
        arrays = pending.popleft().result()
        if index + workers < len(records):
            pending.append(pool.submit(load, records[index + workers]))
        yield record, *arrays


class WavefrontCache:
    """Keep a bounded prefix of reconstructed camera fields for one inline depth run."""

    def __init__(self, config: AcquisitionConfig, capacity_mib: int) -> None:
        if type(capacity_mib) is not int or capacity_mib < 0:
            raise ValueError("Wavefront cache size must be a non-negative integer in MiB")
        self.config = config
        self.capacity_bytes = capacity_mib * 1024**2
        self.used_bytes = 0
        self._fields: dict[FrameRecord, torch.Tensor] = {}

    def store(self, record: FrameRecord, field: torch.Tensor) -> None:
        # Charge the full storage even when the tensor is a view.
        size = field.untyped_storage().nbytes()
        if size <= self.capacity_bytes - self.used_bytes and record not in self._fields:
            self._fields[record] = field.detach()
            self.used_bytes += size

    def consume(self, config: AcquisitionConfig, device: torch.device) -> dict[FrameRecord, torch.Tensor]:
        """Transfer ownership once. A changed acquisition or device is a cache miss."""
        fields, self._fields = self._fields, {}
        self.used_bytes = 0
        if config != self.config or config.base_dir != self.config.base_dir:
            return {}
        return {record: field for record, field in fields.items() if field.device == device}


def _build_minip_interpolator(
    config: AcquisitionConfig, setup: PropagationSetup, wave: torch.Tensor, reserve_bytes: int, budget_mib: int,
    taps: int = 32,
) -> Any:
    """Check prerequisites once on the first measured camera field, before writing a projection."""
    if wave.device.type != "cuda":
        raise ValueError("MinIP interpolation requires CUDA")
    updater = _cuda_minip_updater(wave.device.index)
    if updater is None:
        raise ValueError("CUDA MinIP kernels unavailable")
    from src.common.cuda_minip_interpolation import CudaMinIPInterpolator

    return CudaMinIPInterpolator(
        config, setup, wave, updater, reserve_bytes=reserve_bytes, budget_mib=budget_mib, taps=taps,
    )


def prepare_minip_images(
    config: AcquisitionConfig,
    records: list[FrameRecord],
    output_dir: str | Path,
    *,
    device: str = "cuda:0",
    overwrite: bool = False,
    io_workers: int = 0,
    fuse_normalization: bool = False,
    interpolate_minip: bool = False,
    minip_interpolation_mib: int = 0,
    minip_interpolation_taps: int = 32,
    wavefront_cache: WavefrontCache | None = None,
) -> dict[str, Any]:
    """Materialize MinIP PNGs, optionally overlapping host I/O with ordered reconstruction."""

    validate_minip_taps(minip_interpolation_taps, interpolate_minip)
    if type(interpolate_minip) is not bool:
        raise ValueError("interpolate_minip must be a boolean")
    if type(minip_interpolation_mib) is not int or minip_interpolation_mib < 0:
        raise ValueError("minip_interpolation_mib must be a non-negative integer")
    if type(io_workers) is not int or io_workers < 0:
        raise ValueError("io_workers must be a non-negative integer")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    background_summary = None
    if config.background_removal.enabled:
        from holod3.background import prepare_background_holograms

        config, records, background_summary = prepare_background_holograms(
            config, records, destination / "_background", device=device, overwrite=overwrite,
        )
    torch_device = torch.device(device if torch.cuda.is_available() or not str(device).startswith("cuda") else "cpu")
    setup = build_propagation_setup(config, torch_device)
    generated = config.minip_dir is None
    outputs = [destination / f"{record.stem}.png" for record in records]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Duplicate MinIP output names")
    if not overwrite:
        for output in outputs:
            if output.exists():
                raise FileExistsError(
                    f"Prepared MinIP already exists: {output}. Choose a new run directory or pass --overwrite."
                )
    # User transforms may carry state, own a device, or depend on call order.
    workers = min(io_workers, len(records))
    if any(step.function not in BUILTINS for steps in config.transforms.values() for step in steps):
        workers = 0
        wavefront_cache = None
    if wavefront_cache is not None and (
        config != wavefront_cache.config or config.base_dir != wavefront_cache.config.base_dir
    ):
        raise ValueError("Wavefront cache belongs to another acquisition")
    requested = interpolate_minip
    interpolator = None
    fallback = None
    reconstructed = 0
    step = config.reconstruction.minip_slice_step
    planes = len(range(0, setup.slice_count, step))
    writes: deque[Future[Path]] = deque()
    executor = ThreadPoolExecutor(max_workers=workers) if workers else nullcontext()
    with torch.inference_mode(), executor as pool:
        inputs = _minip_inputs(config, records, setup, pool, workers)
        for output, (record, primary, secondary) in zip(outputs, inputs, strict=True):
            if record.minip is not None:
                image = primary
            else:
                wavefront = wavefront_from_arrays(config, primary, secondary, setup, torch_device)
                if wavefront_cache is not None:
                    wavefront_cache.store(record, wavefront)
                if requested and not reconstructed:
                    remaining = 0
                    if wavefront_cache is not None:
                        available = wavefront_cache.capacity_bytes - wavefront_cache.used_bytes
                        remaining = min(available, (len(records) - 1) * wavefront.untyped_storage().nbytes())
                    try:
                        interpolator = _build_minip_interpolator(
                            config, setup, wavefront, remaining, minip_interpolation_mib, minip_interpolation_taps,
                        )
                    except (ValueError, ImportError, OSError, RuntimeError) as exc:
                        # Only initialization can fall back. Never mix methods partway through a run.
                        fallback = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                        warnings.warn(
                            f"MinIP interpolation unavailable ({fallback}). Using direct reconstruction.",
                            RuntimeWarning, stacklevel=2,
                        )
                if interpolator is None:
                    projection = minimum_intensity_projection(
                        wavefront, setup, slice_step=step, fuse_normalization=fuse_normalization,
                    )
                else:
                    projection = interpolator.project(wavefront)
                reconstructed += 1
                height, width = config.optics.image_shape
                image = projection[:height, :width].detach().cpu().numpy()
                del projection
                if config.transform_steps("minip"):
                    from holod3.transforms import apply_transforms

                    image = apply_transforms(image, config.transform_steps("minip"), base_dir=config.base_dir)
            expected = config.optics.image_shape
            if image.shape != expected:
                raise ValueError(
                    f"MinIP frame {record.stem!r} has shape {image.shape}; "
                    f"expected {expected} after transforms."
                )
            if pool is None:
                save_grayscale_png(output, image)
            else:
                if len(writes) >= workers:
                    writes.popleft().result()
                writes.append(pool.submit(save_grayscale_png, output, image))
        for write in writes:
            write.result()
    if overwrite:
        selected_names = {path.name for path in outputs}
        for stale in destination.glob("*.png"):
            if stale.name not in selected_names:
                stale.unlink()
    transforms = len(interpolator.steps) if interpolator is not None else planes
    summary = {
        "mode": config.mode,
        "source": "reconstructed" if generated else "provided",
        "frames": len(outputs),
        "output_dir": str(destination),
        "device": str(torch_device),
        "io_workers": workers,
        "fuse_normalization_requested": fuse_normalization,
        "interpolation_requested": requested,
        "projection_method": (
            f"interpolated_{minip_interpolation_taps}" if interpolator else ("direct" if reconstructed else "provided")
        ),
        "interpolation_fallback": fallback,
        "interpolation_buffer_bytes": interpolator.buffer_bytes if interpolator else 0,
        "interpolation_buffer_fields": interpolator.capacity if interpolator else 0,
        "reconstructed_frames": reconstructed,
        "inverse_ffts_per_frame": transforms if reconstructed else 0,
        "interpolated_planes_per_frame": planes - transforms if reconstructed else 0,
        "wavefront_cache_bytes": wavefront_cache.used_bytes if wavefront_cache is not None else 0,
    }
    if background_summary is not None:
        summary["background_removal"] = background_summary
    return summary
