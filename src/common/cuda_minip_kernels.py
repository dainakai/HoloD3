"""Optional CUDA reduction of a complex reconstruction into its central MinIP."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

from src.common.cuda_roi_kernels import _check_cuda, _enum_value, _one

_SOURCE = r"""
__device__ __forceinline__ void reduce_pixel(
    long long i,
    const float2* __restrict__ field, float* __restrict__ projection,
    int image_side, int field_side, int offset, float inverse_scale
) {
    if (i >= (long long)image_side * image_side) return;
    const long long row = i / image_side + offset;
    const long long col = i % image_side + offset;
    float2 v = field[row * field_side + col];
    if (inverse_scale > 0.0f) {
        // Match Torch's complex multiplication by (1 / N, 0), including Inf * 0.
        v = make_float2(
            __fmaf_rn(v.x, inverse_scale, -__fmul_rn(v.y, 0.0f)),
            __fmaf_rn(v.x, 0.0f, __fmul_rn(v.y, inverse_scale)));
    }
    // Match Torch's separate square/add operations, including subnormal values.
    const float intensity = __fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y));
    const float clipped = isnan(intensity) ? intensity : fminf(fmaxf(intensity, 0.0f), 1.0f);
    const float previous = projection[i];
    // torch.minimum propagates NaNs; fminf on its own does not.
    projection[i] = isnan(previous) ? previous : (isnan(clipped) ? clipped : fminf(previous, clipped));
}

extern "C" __global__ void minip_update(
    const float2* __restrict__ field, float* __restrict__ projection,
    int image_side, int field_side, int offset, float inverse_scale
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    reduce_pixel(i, field, projection, image_side, field_side, offset, inverse_scale);
}

extern "C" __global__ void minip_advance(
    const float2* __restrict__ field, float* __restrict__ projection,
    int image_side, int field_side, int offset, float inverse_scale,
    float2* __restrict__ frequency, const float2* __restrict__ quadrant
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= field_side * field_side) return;
    const int y = i / field_side;
    const int x = i - y * field_side;
    // Unshifted transfer. DC and the Nyquist row/column occur exactly once.
    const int j = min(y, field_side - y) * (field_side / 2 + 1) + min(x, field_side - x);
    const float2 a = frequency[i];
    const float2 b = quadrant[j];
    frequency[i] = make_float2(
        __fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)),
        __fmaf_rn(a.x, b.y, __fmul_rn(a.y, b.x)));
    reduce_pixel(i, field, projection, image_side, field_side, offset, inverse_scale);
}
"""


def compile_minip_module(device_index: int, source: str) -> object:
    """Compile both MinIP paths with identical floating-point options."""
    with torch.cuda.device(device_index):
        torch.empty(1, device=f"cuda:{device_index}")
        major, minor = torch.cuda.get_device_capability(device_index)
        program = _one(nvrtc.nvrtcCreateProgram(source.encode(), b"minip.cu", 0, [], []), "NVRTC")
        try:
            options = [
                b"--std=c++17",
                f"--gpu-architecture=sm_{major}{minor}".encode(),
                b"--fmad=false",
                b"--ftz=false",
            ]
            result = nvrtc.nvrtcCompileProgram(program, len(options), options)
            if _enum_value(result[0]) != 0:
                log = bytearray(int(_one(nvrtc.nvrtcGetProgramLogSize(program), "NVRTC")))
                _check_cuda(nvrtc.nvrtcGetProgramLog(program, log), "NVRTC")
                raise RuntimeError(log.decode(errors="replace"))
            data = bytearray(int(_one(nvrtc.nvrtcGetCUBINSize(program), "NVRTC")))
            _check_cuda(nvrtc.nvrtcGetCUBIN(program, data), "NVRTC")
        finally:
            _check_cuda(nvrtc.nvrtcDestroyProgram(program), "NVRTC")
        module = _one(cu.cuModuleLoadData(bytes(data)))
    return module


def even_transfer_quadrant(
    frequency: torch.Tensor, transfer: torch.Tensor, device: torch.device,
) -> torch.Tensor | None:
    """Require bitwise symmetry around both unshifted frequency axes, including signed zeros."""
    if frequency.ndim != 2 or frequency.layout != torch.strided or transfer.layout != torch.strided:
        return None
    side = frequency.shape[0]
    if (
        side < 2 or side % 2 or side > 46340
        or frequency.shape != (side, side) or transfer.shape != frequency.shape
        or frequency.device != device or transfer.device != frequency.device
        or frequency.dtype != torch.complex64 or transfer.dtype != torch.complex64
        or not frequency.is_contiguous() or not transfer.is_contiguous()
        or frequency.is_conj() or transfer.is_conj() or frequency.is_neg() or transfer.is_neg()
        or frequency.requires_grad or transfer.requires_grad
    ):
        return None
    width = side // 2 + 1
    # Check both axes independently, including the signs of zeros.
    bits = transfer.view(torch.int32).view(side, side, 2)
    if not torch.equal(bits[width:], bits[1 : width - 1].flip(0)):
        return None
    if not torch.equal(bits[:width, width:], bits[:width, 1 : width - 1].flip(1)):
        return None
    return transfer[:width, :width].contiguous()


@dataclass
class CudaMinIPUpdater:
    device_index: int
    module: object
    function: object
    advance_function: object

    @classmethod
    def build(cls, device_index: int) -> CudaMinIPUpdater:
        with torch.cuda.device(device_index):
            module = compile_minip_module(device_index, _SOURCE)
            function = _one(cu.cuModuleGetFunction(module, b"minip_update"))
            advance_function = _one(cu.cuModuleGetFunction(module, b"minip_advance"))
        return cls(device_index, module, function, advance_function)

    def prepare_even_transfer(self, frequency: torch.Tensor, transfer: torch.Tensor) -> torch.Tensor | None:
        """Check exact axis symmetry and the device's complex multiplication before the first plane."""
        quadrant = even_transfer_quadrant(frequency, transfer, torch.device("cuda", self.device_index))
        if quadrant is None:
            return None
        # Test the current inputs without advancing the actual spectrum.
        trial = frequency.clone()
        dummy = torch.ones((1, 1), device=frequency.device)
        self.update(frequency, dummy, 0, normalize_ifft=True, advance=(trial, quadrant))
        target = frequency * transfer
        if not torch.equal(trial.view(torch.int32), target.view(torch.int32)):
            return None
        return quadrant

    def update(
        self, field: torch.Tensor, projection: torch.Tensor, offset: int, *, normalize_ifft: bool = False,
        advance: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Reduce one plane. Set normalize_ifft only for an unscaled inverse transform."""
        device = torch.device(f"cuda:{self.device_index}")
        if field.device != device or projection.device != device:
            raise ValueError("MinIP buffers must be on the kernel's CUDA device")
        if field.dtype != torch.complex64 or projection.dtype != torch.float32:
            raise ValueError("MinIP requires complex64 fields and float32 projections")
        if not field.is_contiguous() or not projection.is_contiguous():
            raise ValueError("MinIP buffers must be contiguous")
        if field.ndim != 2 or projection.ndim != 2 or field.shape[0] != field.shape[1]:
            raise ValueError("MinIP requires square two-dimensional buffers")
        side = int(projection.shape[0])
        if side < 1 or projection.shape[1] != side or offset < 0 or offset + side > field.shape[0]:
            raise ValueError("MinIP crop lies outside the field")
        scale = 1.0 / field.numel() if normalize_ifft else 0.0
        params = (
            (field.data_ptr(), projection.data_ptr(), side, int(field.shape[1]), int(offset), scale),
            (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float),
        )
        function, count = self.function, side * side
        if advance is not None:
            spectrum, quadrant = advance
            n = field.shape[0]
            width = n // 2 + 1
            if (
                n % 2 or n > 46340 or spectrum.shape != field.shape or quadrant.shape != (width, width)
                or spectrum.dtype != torch.complex64 or quadrant.dtype != torch.complex64
                or spectrum.device != device or quadrant.device != device
                or not spectrum.is_contiguous() or not quadrant.is_contiguous()
                or spectrum.requires_grad or quadrant.requires_grad
                or spectrum.is_conj() or spectrum.is_neg() or quadrant.is_conj() or quadrant.is_neg()
            ):
                raise ValueError("Invalid spectrum or quadrant for MinIP propagation")
            for other in (field, projection, quadrant):
                if (
                    spectrum.data_ptr() < other.data_ptr() + other.nbytes
                    and other.data_ptr() < spectrum.data_ptr() + spectrum.nbytes
                ):
                    raise ValueError("MinIP spectrum must be separate from other buffers")
            function, count = self.advance_function, n * n
            params = (
                (*params[0], spectrum.data_ptr(), quadrant.data_ptr()),
                (*params[1], ctypes.c_void_p, ctypes.c_void_p),
            )
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device).cuda_stream
            _check_cuda(cu.cuLaunchKernel(function, (count + 255) // 256, 1, 1, 256, 1, 1, 0, stream, params, 0))
