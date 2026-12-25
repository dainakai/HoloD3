"""CUDA implementation of optional complex-field MinIP approximation."""
from __future__ import annotations

import ctypes
from functools import lru_cache

import torch
from cuda.bindings import driver as cu

from holod3.acquisition import AcquisitionConfig
from holod3.config import validate_minip_taps
from holod3.minip_coset import TAPS as COSET_TAPS
from holod3.minip_coset import coset_capacity, coset_coefficients, coset_plan
from holod3.minip_interpolation import TAPS, buffer_capacity, check_sampling, interpolation_weights, projection_steps
from holod3.reconstruction import PropagationSetup, mean_pad_wavefront
from src.common.cuda_minip_kernels import CudaMinIPUpdater, compile_minip_module
from src.common.cuda_roi_kernels import _check_cuda, _one

_RECORD = r"""
__device__ __forceinline__ float2 multiply(float2 a, float2 b) {
    return make_float2(
        __fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)),
        __fmaf_rn(a.x, b.y, __fmul_rn(a.y, b.x)));
}

__device__ __forceinline__ float minimum_power(float best, float2 v) {
    float p = __fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y));
    return isnan(best) ? best : (isnan(p) ? p : fminf(best, p));
}

extern "C" __global__ void minip_record(
    float2* __restrict__ spectrum, const float2* __restrict__ quadrant,
    const float2* __restrict__ wave, float* __restrict__ projection, float2* __restrict__ data,
    int side, int n, int slot, int advance, float scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= side * side) return;
    if (advance > 0) {
        int row = i / side, col = i - row * side;
        float2 b = quadrant[min(row, side - row) * (side / 2 + 1) + min(col, side - col)];
        // Keep each rounded multiplication even when skipping inverse FFTs.
        float2 a = multiply(spectrum[i], b);
        if (advance > 1) a = multiply(a, b);
#ifdef COSET
        if (advance > 2) a = multiply(a, b);
#endif
        spectrum[i] = a;
    }
    if (i < n * n) {
        int y = i / n, margin = (side - n) / 2;
        // Read the wave once. History is only revisited after many full transforms.
        // Prefer keeping the recurrent spectrum, transfer and projection in cache.
        float2 a = __ldcs(wave + (y + margin) * side + (i - y * n) + margin);
        float2 v = multiply(a, make_float2(scale, 0.f));
        if (slot >= 0) __stcs(data + (long long)slot * n * n + i, v);
        // Unbuffered boundary fields are never visited by the interpolation pass.
        if (!defer_power || slot < 0) projection[i] = minimum_power(projection[i], v);
    }
}
"""


_UNIFORM = r"""
const int K = @TAPS@;
const int capacity = @RING@;
__constant__ float2 coefficient[K] = {@COEFFICIENTS@};

extern "C" __global__ void minip_interpolate(
    const float2* __restrict__ data, float* __restrict__ projection, int pixels, int first, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    float best = projection[i];
    float2 history[K];
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) {
        history[j] = data[(long long)((first + j) % capacity) * pixels + i];
        if (defer_power) best = minimum_power(best, history[j]);
    }
    #pragma unroll 1
    for (int t = 0; t < count; ++t) {
        history[K - 1] = data[(long long)((first + K - 1 + t) % capacity) * pixels + i];
        if (defer_power) best = minimum_power(best, history[K - 1]);
        float x = 0.f, y = 0.f;
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            x = __fmaf_rn(history[j].x, coefficient[j].x, x);
            x = __fmaf_rn(-history[j].y, coefficient[j].y, x);
            y = __fmaf_rn(history[j].x, coefficient[j].y, y);
            y = __fmaf_rn(history[j].y, coefficient[j].x, y);
        }
        best = minimum_power(best, make_float2(x, y));
        #pragma unroll
        for (int j = 0; j < K - 1; ++j) history[j] = history[j + 1];
    }
    projection[i] = best;
}
"""


_COSET = r"""
const int K = @TAPS@;
const int NW = @WINDOWS@;
__constant__ float2 coefficient[@SIZE@] = {@COEFFICIENTS@};
__constant__ int ptr[NW+1] = {@PTR@};
__constant__ int row[@TARGETS@] = {@INDEX@};
extern "C" __global__ void minip_interpolate(
    const float2* __restrict__ data, float* __restrict__ projection, int pixels, int first, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    float best = projection[i];
    float2 history[K];
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) {
        history[j] = data[(long long)j * pixels + i];
        if (defer_power) best = minimum_power(best, history[j]);
    }
    int last = 0;
    #pragma unroll 1
    for (int w = 0; w < NW; ++w) {
        history[K - 1] = data[(long long)(w + K - 1) * pixels + i];
        if (defer_power) best = minimum_power(best, history[K - 1]);
        int stop = ptr[w + 1];
        #pragma unroll 1
        for (; last < stop; ++last) {
            int base = row[last] * K;
            float x = 0.f, y = 0.f;
            #pragma unroll
            for (int j = 0; j < K; ++j) {
                float2 c = coefficient[base + j];
                x = __fmaf_rn(history[j].x, c.x, x);
                x = __fmaf_rn(-history[j].y, c.y, x);
                y = __fmaf_rn(history[j].x, c.y, y);
                y = __fmaf_rn(history[j].y, c.x, y);
            }
            best = minimum_power(best, make_float2(x, y));
        }
        #pragma unroll
        for (int j = 0; j < K - 1; ++j) history[j] = history[j + 1];
    }
    projection[i] = best;
}
"""


@lru_cache(maxsize=8)
def _kernels(
    device_index: int, coefficients: tuple[complex, ...], capacity: int, *, defer_power: bool,
) -> tuple[object, object, object]:
    literals = ",".join(f"{{{v.real:.10e}f,{v.imag:.10e}f}}" for v in coefficients)
    if len(coefficients) == TAPS:
        source = _RECORD + _UNIFORM.replace("@TAPS@", str(TAPS)).replace("@RING@", str(capacity))
    else:
        plan = coset_plan()
        if capacity != len(plan.steps) or len(coefficients) != plan.weights.size:
            raise ValueError("Invalid 56-tap interpolation kernel geometry")
        source = "#define COSET 1\n" + _RECORD + _COSET
        for key, value in {
            "TAPS": COSET_TAPS, "WINDOWS": len(plan.ptr) - 1,
            "SIZE": len(coefficients), "TARGETS": len(plan.rows),
            "PTR": ",".join(map(str, plan.ptr)), "INDEX": ",".join(map(str, plan.rows)),
        }.items():
            source = source.replace(f"@{key}@", str(value))
    source = f"constexpr bool defer_power = {str(defer_power).lower()};\n" + source.replace("@COEFFICIENTS@", literals)
    with torch.cuda.device(device_index):
        module = compile_minip_module(device_index, source)
        record = _one(cu.cuModuleGetFunction(module, b"minip_record"))
        interpolate = _one(cu.cuModuleGetFunction(module, b"minip_interpolate"))
    return module, record, interpolate


def _launch(function: object, size: int, stream: int, args: tuple) -> None:
    _check_cuda(cu.cuLaunchKernel(function, (size + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args, 0))


class CudaMinIPInterpolator:
    """Own one workspace per preparation call. The current stream executes the entire projection."""

    def __init__(
        self, config: AcquisitionConfig, setup: PropagationSetup, wavefront: torch.Tensor,
        updater: CudaMinIPUpdater, *, reserve_bytes: int = 0, budget_mib: int = 0, taps: int = TAPS,
    ) -> None:
        validate_minip_taps(taps, True)
        planes = check_sampling(config)
        self.side = config.reconstruction.fft_padding_side
        self.size = config.optics.image_size_px
        self.device = torch.device("cuda", updater.device_index)
        self.initial_transfer = setup.initial_transfer
        if (
            self.size != setup.image_size or self.side != setup.padding_side or setup.slice_count != config.optics.slice_count
            or setup.slice_spacing_um != config.optics.slice_spacing_um or reserve_bytes < 0
        ):
            raise ValueError("Incompatible interpolation setup")
        for transfer in (self.initial_transfer, setup.slice_transfer):
            if (
                transfer.device != self.device or transfer.shape != (self.side, self.side)
                or transfer.dtype != torch.complex64 or transfer.requires_grad
            ):
                raise ValueError("Invalid interpolation transfer")
        # Allow room for the camera cache, the padded transforms, cuFFT workspace and construction checks.
        free, _ = torch.cuda.mem_get_info(self.device)
        available = free - reserve_bytes - 10 * self.initial_transfer.nbytes
        step = setup.slice_transfer**2
        if taps == COSET_TAPS:
            self.capacity = coset_capacity(config, budget_mib, available)
            weights = coset_coefficients(step).ravel()
            self.steps = coset_plan().steps
        else:
            self.capacity = buffer_capacity(planes, self.size, budget_mib, available)
            self.steps = projection_steps(planes, self.capacity)
            weights = interpolation_weights(step)
        trial = self._spectrum(wavefront)
        quadrant = updater.prepare_even_transfer(trial, step)
        if quadrant is None:
            raise ValueError("Incompatible CUDA complex arithmetic or asymmetric MinIP transfer")
        self.quadrant = quadrant
        # On these schedules each stored field enters a register window exactly once.
        # Fold its power into the same minimum there, saving a projection read/write
        # per stored field. Shorter rings and other grids keep immediate reductions.
        defer_power = planes == 512 and (taps == COSET_TAPS or self.capacity == 256)
        self.module, self.record, self.interpolate = _kernels(
            updater.device_index, tuple(weights.tolist()), self.capacity, defer_power=defer_power,
        )
        self.data = torch.empty((self.capacity, self.size, self.size), device=self.device, dtype=torch.complex64)
        self.buffer_bytes = self.data.nbytes
        with torch.cuda.device(self.device):
            advance = max(s.advance for s in self.steps)
            expected = trial * step
            for _ in range(advance - 1):
                expected.mul_(step)
            dummy = torch.ones((self.size, self.size), device=self.device, dtype=torch.float32)
            self._record(trial, expected, dummy, -1, advance, torch.cuda.current_stream(self.device).cuda_stream)
            if not torch.equal(trial.view(torch.int32), expected.view(torch.int32)):
                raise ValueError("CUDA propagation differs from the direct recurrence")

    def _spectrum(self, wave: torch.Tensor) -> torch.Tensor:
        if (
            wave.device != self.device or wave.shape != (self.size, self.size)
            or wave.dtype != torch.complex64 or wave.requires_grad
        ):
            raise ValueError("Invalid wavefront for interpolated MinIP")
        return (torch.fft.fft2(mean_pad_wavefront(wave, self.side)) * self.initial_transfer).contiguous()

    def _record(
        self, spectrum: torch.Tensor, field: torch.Tensor, projection: torch.Tensor,
        slot: int, advance: int, stream: int,
    ) -> None:
        params = (
            (spectrum.data_ptr(), self.quadrant.data_ptr(), field.data_ptr(), projection.data_ptr(),
             self.data.data_ptr(), self.side, self.size, slot, advance, 1.0 / self.side**2),
            (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 4 + (ctypes.c_float,),
        )
        _launch(self.record, self.side**2, stream, params)

    def project(self, wavefront: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            freq = self._spectrum(wavefront)
            result = torch.ones((self.size, self.size), device=self.device, dtype=torch.float32)
            for slot, advance, start, count in self.steps:
                field = torch.fft.ifft2(freq, norm="forward").contiguous()
                self._record(freq, field, result, slot, advance, stream)
                del field
                if count:
                    params = (
                        (self.data.data_ptr(), result.data_ptr(), result.numel(), start % self.capacity, count),
                        (ctypes.c_void_p,) * 2 + (ctypes.c_int,) * 3,
                    )
                    _launch(self.interpolate, result.numel(), stream, params)
            return result
