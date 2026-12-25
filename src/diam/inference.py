"""Production SliceDiamModel inference helpers shared by pipeline backends."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from src.diam.calibration import DiameterCalibration, predict_views
from src.diam.model import DEFAULT_TRAINING_PITCH_UM, AreaDiameterNet, PhaseAreaDiameterNet

if TYPE_CHECKING:
    from src.diam.rim import RimCorrection


def training_pitch_um(model: torch.nn.Module, norm: dict[str, float]) -> float:
    """Resolve the pixel size represented by the model's diameter output."""
    if isinstance(model, AreaDiameterNet):
        return model.pitch_um  # The fixed-grid area head integrates a physical area.
    pitch = float(norm.get("training_pixel_pitch_um", DEFAULT_TRAINING_PITCH_UM))
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("training_pixel_pitch_um must be finite and positive")
    return pitch


def convert_diameter_pitch(
    estimates: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Change the length unit after model calibration and before physical fallback selection."""
    if scale == 1.0:
        return estimates
    diameter, sigma, mu_log, sigma_log = estimates
    return diameter * scale, sigma * scale, mu_log + math.log(scale), sigma_log


def phase_mask_moments(logits: torch.Tensor) -> torch.Tensor:
    """Return x, y in the 64 px crop and the mass-weighted mean of 1 - occupancy."""
    if logits.ndim != 3 or logits.shape[1:] != (16, 16):
        raise ValueError("Phase masks must be a batch of 16 x 16 logits")
    axis = torch.arange(16, device=logits.device, dtype=torch.float32) * 4 + 1.5
    mask = logits.float().sigmoid()
    area = mask.sum((1, 2))
    x = (mask.sum(1) * axis).sum(1)
    y = (mask.sum(2) * axis).sum(1)
    diffuse = (mask * (1 - mask)).sum((1, 2))
    # An empty mask has no centroid. Keep the crop centre and mark maximum softness.
    empty = area < 1e-7
    mass = area.clamp_min(1e-7)
    return torch.stack(
        (torch.where(empty, 31.5, x / mass), torch.where(empty, 31.5, y / mass), torch.where(empty, 1.0, diffuse / mass)),
        dim=1,
    )


@torch.inference_mode()
def predict_diameter_batch(
    model: torch.nn.Module,
    crops: torch.Tensor,
    norm: dict[str, float],
    calibration_scale: float,
    calibration: DiameterCalibration | None = None,
    *,
    phase_moments: np.ndarray | None = None,
    rim_model: RimCorrection | None = None,
    rim_output: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict diameter and uncertainty, optionally filling a batch of phase mask moments."""

    if (rim_model is None) != (rim_output is None) or (
        rim_output is not None and (
            not isinstance(model, PhaseAreaDiameterNet) or rim_output.shape != (len(crops), 3)
            or not np.issubdtype(rim_output.dtype, np.floating)
        )
    ):
        raise ValueError("Rim correction requires a phase diameter model, rim model and floating (N, 3) output")
    if phase_moments is not None and (
        not isinstance(model, PhaseAreaDiameterNet)
        or phase_moments.shape != (len(crops), 3)
        or not np.issubdtype(phase_moments.dtype, np.floating)
    ):
        raise ValueError("Phase moments require a phase diameter model and a floating (N, 3) output")

    if isinstance(model, PhaseAreaDiameterNet):
        if calibration is not None:
            raise ValueError("The four-view intensity calibration is incompatible with phase diameter")
        if crops.ndim != 4 or crops.shape[1:] != (3, 64, 64) or not crops.is_floating_point():
            raise ValueError("Phase diameter requires three floating-point channels from complex refocusing")
        # Only intensity is unsigned. Real and imaginary values have already been
        # quantized relative to the mean carrier in ComplexFocus.refocus.
        intensity = torch.round(crops[:, :1].clamp(0.0, 1.0) * 255.0).div(255.0)
        inputs = torch.cat((intensity, crops[:, 1:]), dim=1)
    else:
        inputs = torch.round(crops.clamp(0.0, 1.0) * 255.0).div(255.0)[:, None, :, :].contiguous()
    if calibration is not None:
        views, sigma_log, _ = predict_views(model, inputs, norm, calibration_scale)
        prediction_um = calibration.correct(views.mean(0))
        return prediction_um, prediction_um * sigma_log, np.log(prediction_um), sigma_log
    if phase_moments is None and rim_model is None:
        mu_norm, sigma_norm = model(inputs)
    else:
        diameter, scale, logits = model.measurement(inputs)
        mu_norm, sigma_norm = (diameter / model.reference_um).log(), scale / diameter
        if phase_moments is not None:
            phase_moments[:] = phase_mask_moments(logits).cpu().numpy()
        if rim_model is not None and rim_output is not None:
            rim_output[:] = rim_model.predict(inputs, diameter, scale * calibration_scale, logits)
    mu_log = mu_norm.detach().float().cpu().numpy() * norm["log_diam_std"] + norm["log_diam_mean"]
    sigma_log = sigma_norm.detach().float().cpu().numpy() * norm["log_diam_std"] * calibration_scale
    prediction_um = np.exp(mu_log)
    sigma_um = prediction_um * sigma_log
    return prediction_um, sigma_um, mu_log, sigma_log


def optimize_slice_model_backend(
    model: torch.nn.Module,
    *,
    backend: str,
    device: torch.device,
    batch_size: int,
    crop_size: int,
) -> tuple[torch.nn.Module, dict[str, Any], float]:
    """Return the Torch model directly or compile it for strict TensorRT FP16."""

    started = time.perf_counter()
    info: dict[str, Any] = {
        "model_backend": backend,
        "inference_precision": "fp16" if backend == "tensorrt" else "fp32",
        "trt_dynamic_max_batch": None,
    }
    if backend == "torch":
        return model, info, time.perf_counter() - started
    if isinstance(model, PhaseAreaDiameterNet):
        raise ValueError("Phase diameter requires the Torch backend")
    if backend != "tensorrt":
        raise RuntimeError(f"Unknown diameter model backend: {backend}")
    if device.type != "cuda":
        raise RuntimeError("The TensorRT diameter backend requires CUDA. Use the Torch backend on CPU.")

    try:
        import torch_tensorrt
    except Exception as exc:
        raise RuntimeError(
            "The TensorRT diameter backend requires torch-tensorrt. Install with `uv sync --extra gpu`."
        ) from exc

    # Profiling every tactic for the small occupancy head can dominate short
    # runs. Leave the compiler policy of the original checkpoints untouched.
    options = {"optimization_level": 0} if isinstance(model, AreaDiameterNet) else {}
    optimized = torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=[
            torch_tensorrt.Input(
                min_shape=(1, 1, crop_size, crop_size),
                opt_shape=(batch_size, 1, crop_size, crop_size),
                max_shape=(batch_size, 1, crop_size, crop_size),
                dtype=torch.float32,
            )
        ],
        enabled_precisions={torch.float16},
        use_explicit_typing=False,
        min_block_size=1,
        truncate_double=True,
        **options,
    )
    optimized.eval()
    info["trt_dynamic_max_batch"] = int(batch_size)
    info["trt_optimization_level"] = options.get("optimization_level")
    return optimized, info, time.perf_counter() - started


__all__ = ["optimize_slice_model_backend", "predict_diameter_batch"]
