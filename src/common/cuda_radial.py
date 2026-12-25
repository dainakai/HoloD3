"""Optional fused CUDA reductions for the 64 px radial depth model."""

from __future__ import annotations

import ctypes

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

from src.common.cuda_minip_kernels import even_transfer_quadrant
from src.common.cuda_roi_kernels import _check_cuda, _enum_value, _one
from src.depth.complex import carrier_alignment, measured_carrier
from src.depth.radial import ring_coordinates

_SOURCE = r"""
__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int stride=16; stride>0; stride>>=1)
        value+=__shfl_down_sync(0xffffffffu,value,stride);
    return value;
}
__device__ __forceinline__ float power(float2 u) {
    return fminf(1.f,u.x*u.x + u.y*u.y);
}
__device__ __forceinline__ float magnitude(float2 u) {
    return sqrtf(u.x*u.x + u.y*u.y);
}
extern "C" __global__ void advance_spectrum(
    float2* __restrict__ spectrum, const float2* __restrict__ quadrant, int side) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=side*side) return;
    int y=i/side, x=i-y*side;
    float2 b=quadrant[min(y,side-y)*(side/2+1)+min(x,side-x)];
    float2 a=spectrum[i];
    spectrum[i]=make_float2(
        __fmaf_rn(a.x,b.x,-__fmul_rn(a.y,b.y)),
        __fmaf_rn(a.x,b.y,__fmul_rn(a.y,b.x)));
}
extern "C" __global__ void radial(
    const float2 *__restrict__ field, const int *__restrict__ x0,
    const int *__restrict__ y0, const int *__restrict__ order,
    const int *__restrict__ starts, const float4 *__restrict__ basis,
    float *__restrict__ out, int side, int size, int offset) {
    // One block per detection. Each warp reduces one annulus.
    const int target=blockIdx.x;
    const int tid=threadIdx.x, ring=tid/32, lane=tid%32;
    const int x=max(-64,min(x0[target],size)), y=max(-64,min(y0[target],size));
    const bool inside=x>=0 && y>=0 && x+64<=size && y+64<=size;
    float pad=0;
    // Only border detections require the mean of the entire valid square.
    if (!inside) {
        __shared__ float sums[16];
        float s=0;
        for (int j=tid;j<4096;j+=512) {
            int px=x+(j&63), py=y+(j>>6);
            if ((unsigned)px<(unsigned)size && (unsigned)py<(unsigned)size)
                s+=power(field[(long long)(py+offset)*side+(px+offset)]);
        }
        s=warp_sum(s);
        if (!lane) sums[ring]=s;
        __syncthreads();
        if (!ring) {
            float v=lane<16 ? sums[lane] : 0.f;
            v=warp_sum(v);
            if (!lane) sums[0]=v;
        }
        __syncthreads();
        int w=max(0,min(x+64,size)-max(x,0)), h=max(0,min(y+64,size)-max(y,0));
        pad=sums[0]/float(max(w*h,1));
    }
    float avg=0,sq=0,a=0,b=0,c=0,d=0;
    const int end=starts[ring+1], first=starts[ring];
    for(int i=first+lane;i<end;i+=32) {
        int j=order[i], px=x+(j&63), py=y+(j>>6);
        float v=pad;
        if (inside || ((unsigned)px<(unsigned)size && (unsigned)py<(unsigned)size))
            v=power(field[(long long)(py+offset)*side+(px+offset)]);
        const float4 h=basis[i];
        avg+=v; sq+=v*v;
        a+=v*h.x; b+=v*h.y; c+=v*h.z; d+=v*h.w;
    }
    avg=warp_sum(avg); sq=warp_sum(sq);
    a=warp_sum(a); b=warp_sum(b); c=warp_sum(c); d=warp_sum(d);
    if (!lane) {
        float inv=1.f/float(end-first);
        float mean=avg*inv;
        float *dst=out+(long long)target*64+ring;
        dst[0]=mean;
        dst[16]=sqrtf(fmaxf(0.f,sq*inv-mean*mean));
        dst[32]=sqrtf(a*a+b*b)*inv;
        dst[48]=sqrtf(c*c+d*d)*inv;
    }
}
extern "C" __global__ void gradients(
    const float2 *__restrict__ planes, const unsigned char *__restrict__ valid,
    const float *__restrict__ radius, float *__restrict__ out, int depth) {
    // A block reduces the central aperture of one propagated 96 x 96 field.
    int i=blockIdx.x;
    int n=i/depth;
    int tid=threadIdx.x;
    float r=radius[n]+5.f;
    float score=0.f;
    const float2 *f=planes+(long long)i*9216+16*96+16;
    const unsigned char *m=valid+(long long)n*4096;
    for (int j=tid;j<4096;j+=256) {
        int x=j&63,y=j>>6;
        float a=float(x)-31.5f, b=float(y)-31.5f;
        if (x && y && a*a+b*b<r*r && m[j] && m[j-1] && m[j-64]) {
            const float2 *u=f+y*96+x;
            float v=magnitude(u[0]);
            float dx=v-magnitude(u[-1]),dy=v-magnitude(u[-96]);
            float g=dx*dx+dy*dy;
            score+=g*g;
        }
    }
    score=warp_sum(score);
    __shared__ float sums[8];
    if (!(tid&31)) sums[tid>>5]=score;
    __syncthreads();
    if(tid<32) {
        score=warp_sum(tid<8?sums[tid]:0.f);
        if(!tid) out[i]=score;
    }
}

// A warp owns a particle. Insertions in acquisition order keep the earlier plane on ties.
extern "C" __global__ void keep(const float2* logits, float* values, float* aux,
                               long long* ids, long long* slots,
                               int n, int k, int length, int start) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row>=n) return;
    unsigned full=0xffffffffu;
    int j=threadIdx.x&31;
    int pos=row*k+j;
    float v=j<k?values[pos]:0.f;
    float a=j<k?aux[pos]:0.f;
    int id=j<k?(int)ids[pos]:-1;
    int dest=j<k?(int)slots[pos]:-1;
    for(int i=0;i<length;i++){
        float2 u=logits[row*length+i];
        if (!isfinite(u.x) || !isfinite(u.y)) continue;
        unsigned mask=__ballot_sync(full,j<k && u.x>v);
        if(!mask) continue;
        int added=__ffs(mask)-1;
        int free_slot=__shfl_sync(full,dest,k-1);
        float old_v=__shfl_up_sync(full,v,1);
        float old_a=__shfl_up_sync(full,a,1);
        int old_id=__shfl_up_sync(full,id,1);
        int old_dest=__shfl_up_sync(full,dest,1);
        if(j==added){
            v=u.x; a=u.y; id=start+i; dest=free_slot;
        } else if(j>added){
            v=old_v; a=old_a; id=old_id; dest=old_dest;
        }
    }
    if(j<k){values[pos]=v;aux[pos]=a;ids[pos]=id;slots[pos]=dest;}
}
// Only copy winners that originated in this block. Old patches stay in their slots.
extern "C" __global__ void store_patch(const float2 *fields, const long long *xs, const long long *ys,
                                      const long long *ids, const long long *slots, float2 *out,
                                      int side, int k, int start, int shift, int length){
    int i=blockIdx.x;
    int row=i/k;
    int offset=(int)ids[i]-start;
    if ((unsigned)offset >= (unsigned)length) return;
    int dest=(int)slots[i];
    if((unsigned)dest>=(unsigned)k) return;
    const float2 *f=fields+(long long)(offset+shift)*side*side;
    float2 *p=out+(long long)(row*k+dest)*9216;
    for(int j=threadIdx.x;j<9216;j+=blockDim.x) {
        int x=(int)xs[row*96+j%96],y=(int)ys[row*96+j/96];
        p[j]=((unsigned)x<(unsigned)side && (unsigned)y<(unsigned)side) ? f[(long long)y*side+x] : make_float2(0.f,0.f);
    }
}
// Preserve the Torch preprocessing order even though the radial kernels allow multiply-add contraction.
// A CUDA tensor divided by a scalar in Torch uses multiplication by its FP32 reciprocal.

__device__ __forceinline__ float laplacian(const float* x, int i, int y, int col) {
    const float top=x[i - (y>0 ? 64:0)], bottom=x[i + (y<63 ? 64:0)];
    const float left=x[i - (col>0)], right=x[i + (col<63)];
    const float vertical=__fadd_rn(top,bottom);
    return __fsub_rn(__fadd_rn(__fadd_rn(vertical,left),right),__fmul_rn(4.0f,x[i]));
}

extern "C" __global__ void spatial(const unsigned char* x, const float* r, float4* out, int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const int k=i&4095, j=i*2-k;
    const float a=__fmul_rn(float(int(x[j])-128),1.0f/120.0f);
    const float b=__fmul_rn(float(int(x[j+4096])-128),1.0f/120.0f);
    const float v=__fadd_rn(__fmul_rn(a,a),__fmul_rn(b,b));
    out[i]=make_float4(__fsub_rn(a,0.54f)*6.0f,b*6.0f,__fsub_rn(v,0.30f)*6.0f,r[k]);
}

extern "C" __global__ void axial(const float* x, const float* r, float4* out, int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const int k=i&4095, j=i*3-k*2;
    const int y=k/64,col=k&63;
    const float v=x[j], a=x[j+4096], b=x[j+8192];
    const float dv=laplacian(x,j,y,col), da=laplacian(x,j+4096,y,col), db=laplacian(x,j+8192,y,col);
    const float flux=__fsub_rn(__fmul_rn(a,db),__fmul_rn(b,da));
    out[i*2]=make_float4((v-0.30f)*8.0f,(a-0.54f)*8.0f,b*8.0f,r[k]);
    out[i*2+1]=make_float4(dv*6.0f,da*6.0f,db*6.0f,flux*6.0f);
}

extern "C" __global__ void phase(const float* x, const float* r, float* out, int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const int k=i&4095, j=i*3-k*2, o=i*4-k*3;
    out[o]=(x[j]-0.30f)*8.0f;
    out[o+4096]=r[k];
    out[o+8192]=(x[j+4096]-0.50f)*8.0f;
    out[o+12288]=x[j+8192]*8.0f;
}
// Quantize the rotated field to the same byte bins as encode_wave, including ties to even.
// Invalid pixels receive the unrotated spatial mean before the rotation.

__device__ __forceinline__ unsigned char quantize_aligned(float value) {
    if (isnan(value)) return 0;
    float v=__fmul_rn(value,120.0f);
    v=fminf(127.0f,fmaxf(-127.0f,v));
    return (unsigned char)(__float2int_rn(v)+128);
}

// Match the rounded complex product by a real boolean mask in Torch.
__device__ __forceinline__ float2 mask_sample(float2 a, float b) {
    return make_float2(__fmaf_rn(a.x,b,-__fmul_rn(a.y,0.f)),__fmaf_rn(a.y,b,__fmul_rn(a.x,0.f)));
}

// Each warp reads one contiguous span of a measured field. The validity mask
// selects the smaller spatial classifier crop. The full halo is used for FFTs.
extern "C" __global__ void cached_crop(
    const float2* __restrict__ fields, const long long* __restrict__ xs, const long long* __restrict__ ys,
    const long long* __restrict__ rows, const long long* __restrict__ planes, const bool* __restrict__ input_valid,
    float2* __restrict__ out, bool* __restrict__ valid, int* __restrict__ ok, int side, int n, int depth
) {
    const int item=blockIdx.y, k=blockIdx.x*blockDim.x+threadIdx.x;
    const long long plane=planes[item], row=rows[item];
    if ((unsigned long long)row >= (unsigned)n || (unsigned long long)plane >= (unsigned)depth) {
        atomicExch(ok, 0);
        return;
    }
    const int dx=valid ? 16+k%64 : k%96;
    const int dy=valid ? 16+k/64 : k/96;
    const long long px=xs[row*96+dx], py=ys[row*96+dy];
    if ((unsigned long long)px >= (unsigned)side || (unsigned long long)py >= (unsigned)side) {
        atomicExch(ok, 0);
        return;
    }
    const int j=item*(valid ? 4096 : 9216)+k;
    float2 a=fields[(plane*side+py)*side+px];
    if (valid) {
        const bool use=input_valid[row*4096+k];
        valid[j]=use;
        a=mask_sample(a,use ? 1.f : 0.f);
    }
    out[j]=a;
}

// Discard the 16 px propagation halo and prepare both sums in one pass.
// Reproduce abs().square().clamp_max(1) before masking. Directly summing
// squares rounds differently and can change a subsequent 8 bit intensity.
extern "C" __global__ void aperture_samples(
    const float2* __restrict__ field, const bool* __restrict__ valid,
    float2* __restrict__ measured, float* __restrict__ intensity
) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x, row=i>>12, k=i&4095;
    const int j=row*9216+((k>>6)+16)*96+(k&63)+16;
    const float2 a=field[j];
    const float m=valid[i] ? 1.f : 0.f;
    const float v=hypotf(a.x,a.y);
    const float u=__fmul_rn(v,v);
    intensity[i]=__fmul_rn(u>1.f ? 1.f : u,m);
    measured[i]=mask_sample(a,m);
}

extern "C" __global__ void align_wave(
    const float2* __restrict__ field, const bool* __restrict__ valid,
    const float2* __restrict__ dc, const float2* __restrict__ phase,
    const float* __restrict__ intensity, unsigned char* __restrict__ encoded,
    float* __restrict__ out, const float* __restrict__ mean, int pixels, int pitch, int step
) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pixels) return;
    const int row=i>>12, k=i&4095;
    const int pos=row*step+(k>>6)*pitch+(k&63);
    const float2 a=valid[i] ? field[pos] : dc[row];
    const float2 b=phase[row];
    const float x=__fmaf_rn(a.x,b.x,-__fmul_rn(a.y,b.y));
    const float y=__fmaf_rn(a.x,b.y,__fmul_rn(a.y,b.x));
    const unsigned char real=quantize_aligned(x), imag=quantize_aligned(y);
    if (out) {
        const int j=row*12288+k;
        out[j]=(mean && !valid[i]) ? mean[row] : intensity[i];
        out[j+4096]=__fmul_rn(float(int(real)-128),1.0f/120.0f);
        out[j+8192]=__fmul_rn(float(int(imag)-128),1.0f/120.0f);
    } else {
        const int j=row*8192+k;
        encoded[j]=real;
        encoded[j+4096]=imag;
    }
}
// One 96x96 plane per grid row. Preserve the signed zero produced by the
// complex scalar multiplication, including at the zero-frequency bin.

extern "C" __global__ void shift_spectrum(const float2* __restrict__ spectrum,
    const float* __restrict__ delta, const float* __restrict__ phase, float2* __restrict__ shifted) {
    const int k=blockIdx.x*256+threadIdx.x;
    const int row=blockIdx.y;
    const int index=row*9216+k;
    const float d=delta[row], a=phase[k];
    const float angle=__fmaf_rn(d,a,__fmul_rn(__fmul_rn(d,0.0f),0.0f));
    float y,x;
    sincosf(angle,&y,&x);
    const float2 z=spectrum[index];
    const float real=__fmaf_rn(z.x,x,-__fmul_rn(z.y,y));
    const float imag=__fmaf_rn(z.x,y,__fmul_rn(z.y,x));
    shifted[index]=make_float2(real,imag);
}
// Retain the order of each float32 operation in the eager context features.
extern "C" __global__ void rank_context(const float* __restrict__ h, float* __restrict__ out,
                                       int n, int planes, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / width;
    int col = row % planes;
    float centre = h[i];
    float left = col ? h[i - width] : centre;
    float right = col + 1 < planes ? h[i + width] : centre;
    int dest = i + 2 * width * row;
    out[dest] = centre;
    out[dest + width] = __fsub_rn(__fadd_rn(left, right), __fmul_rn(2.f, centre));
    out[dest + 2 * width] = fabsf(__fsub_rn(left, right));
}

// In a full field cache each column is one slice, including the final short step.
// One warp per detection, up to 128 planes. Preserve the first maximum, including
// when every peak is suppressed, and the exact sign of a selected zero.
extern "C" __global__ void rank_peaks(
    const float* __restrict__ scores, const int* __restrict__ slices,
    long long* __restrict__ indices, float* __restrict__ values,
    int n, int planes, int count, int exclusion) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n) return;
    const unsigned full = 0xffffffffu;
    int lane = threadIdx.x & 31;
    const float missing = __int_as_float(0xff800000);
    int z[4];
    float s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = lane + j * 32;
        z[j] = c < planes ? slices[c] : 0;
        s[j] = c < planes ? scores[row * planes + c] : missing;
    }
    for (int k = 0; k < count; ++k) {
        float best = s[0];
        int ix = lane;
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (s[j] > best) {
                ix = lane + j * 32;
                best = s[j];
            }
        }
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            float v = __shfl_down_sync(full, best, step);
            int t = __shfl_down_sync(full, ix, step);
            if (v > best || (v == best && t < ix)) {
                best = v;
                ix = t;
            }
        }
        ix = __shfl_sync(full, ix, 0);
        if (lane == 0) {
            indices[row * count + k] = ix;
            values[row * count + k] = best;
        }
        int winner = slices[ix];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (abs(z[j] - winner) <= exclusion) s[j] = missing;
        }
    }
}
"""


class CudaRadialReductions:
    """Reduce a field directly to 64 features, then reduce local fields to sharpness scores."""

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise ValueError("Radial CUDA reductions require a CUDA device")
        index = torch.cuda.current_device() if device.index is None else device.index
        self.device = torch.device("cuda", index)
        with torch.cuda.device(self.device):
            torch.empty(1, device=self.device)
            major, minor = torch.cuda.get_device_capability(self.device)
            program = _one(nvrtc.nvrtcCreateProgram(_SOURCE.encode(), b"radial.cu", 0, [], []), "NVRTC")
            try:
                options = [b"--std=c++17", f"--gpu-architecture=sm_{major}{minor}".encode()]
                status = nvrtc.nvrtcCompileProgram(program, len(options), options)
                if _enum_value(status[0]):
                    log = bytearray(int(_one(nvrtc.nvrtcGetProgramLogSize(program), "NVRTC")))
                    _check_cuda(nvrtc.nvrtcGetProgramLog(program, log), "NVRTC")
                    raise RuntimeError(log.decode(errors="replace"))
                cubin = bytearray(int(_one(nvrtc.nvrtcGetCUBINSize(program), "NVRTC")))
                _check_cuda(nvrtc.nvrtcGetCUBIN(program, cubin), "NVRTC")
            finally:
                _check_cuda(nvrtc.nvrtcDestroyProgram(program), "NVRTC")
            self.module = _one(cu.cuModuleLoadData(bytes(cubin)))
            self.keep_kernel = _one(cu.cuModuleGetFunction(self.module, b"keep"))
            self.patch_kernel = _one(cu.cuModuleGetFunction(self.module, b"store_patch"))
            self.gradient_kernel = _one(cu.cuModuleGetFunction(self.module, b"gradients"))
            self.advance_kernel = _one(cu.cuModuleGetFunction(self.module, b"advance_spectrum"))
            self.quadrant_steps = 0
            self.profile_kernel = _one(cu.cuModuleGetFunction(self.module, b"radial"))
            self.input_kernels = {
                head: _one(cu.cuModuleGetFunction(self.module, head.encode())) for head in ("spatial", "axial", "phase")
            }
            self.input_rows = dict.fromkeys(self.input_kernels, 0)
            self.aperture_kernel = _one(cu.cuModuleGetFunction(self.module, b"aperture_samples"))
            self.aperture_rows = 0
            self.cached_kernel = _one(cu.cuModuleGetFunction(self.module, b"cached_crop"))
            self.cached_rows = {"halo": 0, "encoded": 0}
            self.align_kernel = _one(cu.cuModuleGetFunction(self.module, b"align_wave"))
            self.wave_rows = {"encoded": 0, "phase": 0}
            self.shift_kernel = _one(cu.cuModuleGetFunction(self.module, b"shift_spectrum"))
            self.shift_rows = 0
            self.context_kernel = _one(cu.cuModuleGetFunction(self.module, b"rank_context"))
            self.peaks_kernel = _one(cu.cuModuleGetFunction(self.module, b"rank_peaks"))
            self.context_rows = 0
            self.peak_rows = 0

        bins, harmonics = ring_coordinates(torch.device("cpu"))
        rings = bins.long()
        order = rings.argsort(stable=True)
        order = order[rings[order] < 16]
        starts = torch.cat((torch.tensor([0]), rings.bincount()[:16].cumsum(0)))
        self.order = order.to(self.device, torch.int32)
        self.starts = starts.to(self.device, torch.int32)
        self.basis = harmonics[order].to(self.device).contiguous()

    def _launch(
        self, kernel: object, blocks: int, threads: int, buffers: tuple[torch.Tensor, ...], constants: tuple[int, ...]
    ) -> None:
        if any(t.device != self.device or not t.is_contiguous() for t in buffers):
            raise ValueError("Radial buffers must be contiguous and on the kernel's CUDA device")
        if not blocks:
            return
        params = (
            tuple(t.data_ptr() for t in buffers) + constants,
            (ctypes.c_void_p,) * len(buffers) + (ctypes.c_int,) * len(constants),
        )
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _check_cuda(cu.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, params, 0))

    def _advance(self, spectrum: torch.Tensor, quadrant: torch.Tensor) -> None:
        if not torch.is_inference_mode_enabled():
            raise ValueError("In-place propagation requires inference mode")
        side = spectrum.shape[0] if spectrum.ndim == 2 else 0
        width = side // 2 + 1
        if (
            not 2 <= side <= 46340 or side % 2 or spectrum.shape != (side, side)
            or quadrant.shape != (width, width)
            or any(
                t.layout != torch.strided or t.dtype != torch.complex64 or t.is_conj() or t.is_neg() or t.requires_grad
                for t in (spectrum, quadrant)
            )
            or spectrum.untyped_storage().data_ptr() == quadrant.untyped_storage().data_ptr()
        ):
            raise ValueError("Expected separate complex64 spectrum and compatible transfer quadrant")
        self._launch(self.advance_kernel, (side * side + 255) // 256, 256, (spectrum, quadrant), (side,))

    def propagate(
        self, spectrum: torch.Tensor, transfer: torch.Tensor, gap: int,
        steps: dict[int, tuple[torch.Tensor, bool]],
    ) -> None:
        """Reuse at most two acquisition-specific transfers. Fall back to Torch on any bit difference."""
        if gap not in steps:
            full = transfer ** gap
            if len(steps) >= 2:
                spectrum.mul_(full)
                return
            quadrant = even_transfer_quadrant(spectrum, full, self.device)
            if quadrant is not None:
                trial = spectrum.clone()
                self._advance(trial, quadrant)
                target = spectrum * full
                if not torch.equal(trial.view(torch.int32), target.view(torch.int32)):
                    quadrant = None
            steps[gap] = (full, False) if quadrant is None else (quadrant, True)
        step, reduced = steps[gap]
        if reduced:
            self._advance(spectrum, step)
            self.quadrant_steps += 1
        else:
            spectrum.mul_(step)

    def rank_context(self, h: torch.Tensor) -> torch.Tensor:
        """Pack the centre, second difference and absolute first difference in one pass."""
        if not torch.is_inference_mode_enabled():
            raise ValueError("Radial context requires inference mode")
        if (
            h.ndim != 3 or h.dtype != torch.float32 or h.is_neg() or h.layout != torch.strided
            or not 0 < h.size(1) < 2**31 or not 0 < h.size(2) <= 512 or 3 * h.numel() >= 2**31
        ):
            raise ValueError("Expected float32 radial features with shape (particles, planes, width)")
        n, planes, width = h.shape
        out = h.new_empty((n, planes, width * 3))
        self._launch(self.context_kernel, (h.numel() + 255) // 256, 256, (h, out), (h.numel(), planes, width))
        self.context_rows += n * planes
        return out

    def rank_peaks(
        self, scores: torch.Tensor, slices: torch.Tensor, count: int, exclusion: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select separated peaks from the full cache after invalid logits have been masked."""
        if not torch.is_inference_mode_enabled():
            raise ValueError("Radial peak selection requires inference mode")
        if (
            scores.ndim != 2 or scores.dtype != torch.float32 or scores.is_neg()
            or not 1 <= scores.size(1) <= 128 or scores.numel() >= 2**31
            or slices.shape != (scores.size(1),) or slices.dtype != torch.int32 or slices.is_neg()
            or type(count) is not int or not 1 <= count <= 13 or len(scores) * max(32, count) >= 2**31
            or type(exclusion) is not int or not 0 <= exclusion < 2**31
        ):
            raise ValueError("Expected full-cache float32 scores, int32 slices and valid peak settings")
        n, planes = scores.shape
        indices = scores.new_empty((n, count), dtype=torch.long)
        values = scores.new_empty((n, count))
        self._launch(
            self.peaks_kernel, (n + 7) // 8, 256, (scores, slices, indices, values), (n, planes, count, exclusion)
        )
        self.peak_rows += n
        return indices, values

    def shift_spectrum(self, spectrum: torch.Tensor, delta: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """Multiply a local spectrum by the fractional transfer without materializing the transfer."""
        if not torch.is_inference_mode_enabled():
            raise ValueError("Spectrum shift requires inference mode")
        if (
            spectrum.ndim != 3 or spectrum.shape[1:] != (96, 96)
            or spectrum.dtype != torch.complex64 or len(spectrum) > 65535
        ):
            raise ValueError("Expected a batch of 96 px complex64 spectra")
        if delta.shape != (len(spectrum),) or delta.dtype != torch.float32:
            raise ValueError("Expected a float32 shift for each spectrum")
        if phase.shape != (96, 96) or phase.dtype != torch.float32:
            raise ValueError("Expected a float32 local phase grid")
        for tensor in (spectrum, delta, phase):
            if (
                tensor.device != self.device or tensor.layout != torch.strided or not tensor.is_contiguous()
                or tensor.is_neg() or tensor.is_conj()
            ):
                raise ValueError("Expected contiguous spectrum inputs on the kernel's CUDA device")
        out = torch.empty_like(spectrum)
        if len(spectrum):
            args = (
                (spectrum.data_ptr(), delta.data_ptr(), phase.data_ptr(), out.data_ptr()),
                (ctypes.c_void_p,) * 4,
            )
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device).cuda_stream
                _check_cuda(cu.cuLaunchKernel(self.shift_kernel, 36, len(spectrum), 1, 256, 1, 1, 0, stream, args, 0))
            self.shift_rows += len(spectrum)
        return out

    def refocused_channels(self, field: torch.Tensor, valid: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        """Mean-pad intensity and align the measured wave using one aperture per detection."""
        if not torch.is_inference_mode_enabled():
            raise ValueError("Refocused channels require inference mode")
        if field.ndim != 3 or field.shape[1:] != (96, 96) or field.dtype != torch.complex64 or len(field) > 65535:
            raise ValueError("Expected a batch of 96 px complex64 fields")
        n = len(field)
        if valid.shape != (n, 64, 64) or valid.dtype != torch.bool:
            raise ValueError("Expected a 64 px boolean aperture mask per field")
        if count.shape != (n,) or count.dtype != torch.int32:
            raise ValueError("Expected one int32 aperture count per field")
        if any(
            x.layout != torch.strided or not x.is_contiguous() or x.device != self.device or x.is_conj() or x.is_neg()
            for x in (field, valid, count)
        ):
            raise ValueError("Expected plain contiguous inputs on the kernel's CUDA device")
        samples = field.new_empty(valid.shape)
        intensity = field.new_empty(valid.shape, dtype=torch.float32)
        self._launch(self.aperture_kernel, n * 16, 256, (field, valid, samples, intensity), ())
        mean = intensity.sum((1, 2)) / count
        self.aperture_rows += n
        return self._aligned_channels(samples, valid, intensity, count=count, mean=mean)

    def cached_crop(
        self, fields: torch.Tensor, xx: torch.Tensor, yy: torch.Tensor, rows: torch.Tensor,
        planes: torch.Tensor, *, valid: torch.Tensor | None = None, count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fetch the complex halo, or encode valid 64 px measurements for the spatial model."""
        if not torch.is_inference_mode_enabled():
            raise ValueError("Cached crops require inference mode")
        if (
            fields.ndim != 3 or fields.size(1) != fields.size(2) or not fields.size(1)
            or not fields.size(0) or max(fields.shape) >= 2**31 or fields.dtype != torch.complex64
            or xx.ndim != 3 or xx.shape[1:] != (1, 96) or yy.shape != (len(xx), 96, 1) or len(xx) >= 2**31
            or rows.ndim != 1 or planes.shape != rows.shape or len(rows) > 65535
            or any(t.dtype != torch.long for t in (xx, yy, rows, planes))
        ):
            raise ValueError("Expected cached complex64 fields, 96 coordinates per axis and matching int64 indices")
        if valid is not None and (valid.shape != (len(xx), 64, 64) or valid.dtype != torch.bool):
            raise ValueError("Expected a boolean aperture mask per detection")
        if (valid is None) != (count is None) or (
            count is not None and (count.shape != (len(xx),) or count.dtype != torch.int32)
        ):
            raise ValueError("Each aperture mask needs one int32 count")
        for tensor in (fields, xx, yy, rows, planes, valid, count):
            if tensor is not None and (
                tensor.layout != torch.strided or tensor.device != self.device or tensor.is_neg() or tensor.is_conj()
            ):
                raise ValueError("Expected plain cache tensors on the kernel's CUDA device")
        if any(not t.is_contiguous() for t in (fields, xx, yy, valid) if t is not None):
            raise ValueError("Cached fields, crop coordinates and masks must be contiguous")
        rows, planes = rows.contiguous(), planes.contiguous()
        width, threads = (96, 256) if valid is None else (64, 128)
        patch = fields.new_empty((len(rows), width, width))
        mask = valid.new_empty(patch.shape) if valid is not None else None
        if len(rows):
            ok = torch.ones((), dtype=torch.int32, device=self.device)
            args = (
                (fields.data_ptr(), xx.data_ptr(), yy.data_ptr(), rows.data_ptr(), planes.data_ptr(),
                 valid.data_ptr() if valid is not None else 0, patch.data_ptr(), mask.data_ptr() if mask is not None else 0,
                 ok.data_ptr(), fields.size(2), len(xx), len(fields)),
                (ctypes.c_void_p,) * 9 + (ctypes.c_int,) * 3,
            )
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device).cuda_stream
                _check_cuda(cu.cuLaunchKernel(
                    self.cached_kernel, width**2 // threads, len(rows), 1, threads, 1, 1, 0, stream, args, 0,
                ))
                torch._assert_async(ok, "Crop outside the cached complex field")
            self.cached_rows["halo" if mask is None else "encoded"] += len(rows)
        if mask is None:
            return patch
        assert count is not None
        return self._aligned_channels(patch, mask, None, count=count[rows])

    def align_wave(
        self, patch: torch.Tensor, valid: torch.Tensor, intensity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Produce the two byte channels, or concatenate their decoded values with intensity."""
        if not torch.is_inference_mode_enabled():
            raise ValueError("Wave alignment requires inference mode")
        if patch.ndim != 3 or patch.shape[1:] != (64, 64) or patch.dtype != torch.complex64 or len(patch) > 65535:
            raise ValueError("Expected a batch of 64 px complex64 patches")
        if valid.shape != patch.shape or valid.dtype != torch.bool or not valid.is_contiguous():
            raise ValueError("Expected a contiguous validity mask for each patch")
        if intensity is not None and (
            intensity.shape != patch.shape or intensity.dtype != torch.float32 or not intensity.is_contiguous()
        ):
            raise ValueError("Expected contiguous float32 intensity crops")
        for tensor in (patch, valid, intensity):
            if tensor is not None and (
                tensor.layout != torch.strided or tensor.device != self.device or tensor.is_neg() or tensor.is_conj()
            ):
                raise ValueError("Expected plain wave inputs on the kernel's CUDA device")
        return self._aligned_channels(patch, valid, intensity)

    def _aligned_channels(
        self, patch: torch.Tensor, valid: torch.Tensor, intensity: torch.Tensor | None,
        *, count: torch.Tensor | None = None, mean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = len(patch)
        phase = intensity is not None
        out = torch.empty((n, 3 if phase else 2, 64, 64), device=self.device, dtype=torch.float32 if phase else torch.uint8)
        if not n:
            return out
        # A provided count identifies a patch already multiplied by the aperture in CUDA.
        dc, rotation = carrier_alignment(patch, valid) if count is None else measured_carrier(patch, count)
        # Accept both gathered crops and central views with a 16 px propagation halo.
        if patch.stride() not in ((4096, 64, 1), (9216, 96, 1)):
            patch = patch.clone(memory_format=torch.contiguous_format)
        rotation = rotation.resolve_conj().resolve_neg()
        params = (
            (patch.data_ptr(), valid.data_ptr(), dc.data_ptr(), rotation.data_ptr(),
             intensity.data_ptr() if intensity is not None else 0, 0 if phase else out.data_ptr(),
             out.data_ptr() if phase else 0, mean.data_ptr() if mean is not None else 0,
             n * 4096, patch.stride(1), patch.stride(0)),
            (ctypes.c_void_p,) * 8 + (ctypes.c_int,) * 3,
        )
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _check_cuda(cu.cuLaunchKernel(self.align_kernel, n * 16, 1, 1, 256, 1, 1, 0, stream, params, 0))
        self.wave_rows["phase" if phase else "encoded"] += n
        return out

    def cnn_inputs(self, head: str, x: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """Pack inference crops directly into the layout expected by the first convolution."""
        if head not in self.input_kernels or not torch.is_inference_mode_enabled():
            raise ValueError("Expected a known CNN head in inference mode")
        channels, dtype = (2, torch.uint8) if head == "spatial" else (3, torch.float32)
        if x.ndim != 4 or x.shape[1:] != (channels, 64, 64) or x.dtype != dtype or len(x) > 65535:
            raise ValueError("Unexpected format or batch size for 64 px CNN inputs")
        if radius.shape != (1, 1, 64, 64) or radius.dtype != torch.float32:
            raise ValueError("Expected a float32 radius map for 64 px CNN inputs")
        if any(t.device != self.device or t.is_neg() or t.layout != torch.strided for t in (x, radius)):
            raise ValueError("Expected plain CNN tensors on the kernel's CUDA device")
        # Spatial and axial heads already use channels-last. Phase diameter receives NCHW.
        out = torch.empty(
            (len(x), 8 if head == "axial" else 4, 64, 64), device=self.device, dtype=torch.float32,
            memory_format=torch.contiguous_format if head == "phase" else torch.channels_last,
        )
        storage = out if head == "phase" else out.permute(0, 2, 3, 1)
        pixels = len(x) * 4096
        self._launch(
            self.input_kernels[head], pixels // 256, 256, (x.contiguous(), radius.contiguous(), storage), (pixels,),
        )
        self.input_rows[head] += len(x)
        return out

    def profiles(
        self, field: torch.Tensor, x: torch.Tensor, y: torch.Tensor, size: int, offset: int, out: torch.Tensor
    ) -> None:
        """Write one row per ROI. Missing pixels use the mean of the valid part of that ROI."""
        if field.ndim != 2 or field.shape[0] != field.shape[1] or field.dtype != torch.complex64:
            raise ValueError("Radial reconstruction requires a square complex64 field")
        side = int(field.shape[0])
        if size < 1 or offset < 0 or size + offset > side:
            raise ValueError("Radial image lies outside the field")
        if x.ndim != 1 or y.shape != x.shape or x.dtype != torch.int32 or y.dtype != torch.int32:
            raise ValueError("Radial crop origins must be matching int32 vectors")
        n = len(x)
        if out.shape != (n, 64) or out.dtype != torch.float32:
            raise ValueError("Expected a float32 radial output with shape (n, 64)")
        self._launch(
            self.profile_kernel, n, 512, (field, x, y, self.order, self.starts, self.basis, out), (side, size, offset)
        )

    def sharpness(self, fields: torch.Tensor, valid: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """Sum the fourth power of gradient magnitude inside the local aperture."""
        if fields.ndim != 4 or fields.shape[2:] != (96, 96) or fields.dtype != torch.complex64:
            raise ValueError("Expected complex64 local fields with shape (n, planes, 96, 96)")
        n, planes = fields.shape[:2]
        if valid.shape != (n, 64, 64) or valid.dtype != torch.bool:
            raise ValueError("Expected a boolean central mask with shape (n, 64, 64)")
        if radius.shape != (n,) or radius.dtype != torch.float32:
            raise ValueError("Expected one float32 radius per local field")
        out = torch.empty((n, planes), device=self.device, dtype=torch.float32)
        self._launch(self.gradient_kernel, n * planes, 256, (fields, valid, radius, out), (planes,))
        return out

    def retain_peaks(
        self,
        logits: torch.Tensor,
        scores: torch.Tensor,
        sizes: torch.Tensor,
        ids: torch.Tensor,
        slots: torch.Tensor,
        fields: torch.Tensor,
        xx: torch.Tensor,
        yy: torch.Tensor,
        patches: torch.Tensor,
        start: int,
        shift: int,
    ) -> None:
        """Update a score-sorted table and move only the fresh complex patches into it."""
        if logits.ndim != 3 or logits.shape[2] != 2 or logits.dtype != torch.float32:
            raise ValueError("Expected float32 radial scores and sizes (n, planes, 2)")
        n, length = logits.shape[:2]
        if scores.ndim != 2 or scores.shape[0] != n or not 1 <= scores.shape[1] <= 32:
            raise ValueError("Peak capacity must be between one and 32")
        k = scores.shape[1]
        if any(t.shape != (n, k) or t.dtype != torch.float32 for t in (scores, sizes)):
            raise ValueError("Expected float32 peak scores and sizes")
        if any(t.shape != (n, k) or t.dtype != torch.long for t in (ids, slots)):
            raise ValueError("Expected int64 plane and storage indices")
        if fields.ndim != 3 or fields.shape[1] != fields.shape[2] or fields.dtype != torch.complex64:
            raise ValueError("Expected a block of square complex64 fields")
        if start < 0 or shift < 0 or not length or length + shift > fields.shape[0]:
            raise ValueError("Invalid plane range in peak block")
        if patches.shape != (n, k, 96, 96) or patches.dtype != torch.complex64:
            raise ValueError("Expected complex64 patches with shape (n, capacity, 96, 96)")
        if xx.shape != (n, 1, 96) or yy.shape != (n, 96, 1) or xx.dtype != torch.long or yy.dtype != torch.long:
            raise ValueError("Expected 96 int64 coordinates per particle and axis")
        self._launch(self.keep_kernel, (n + 3) // 4, 128, (logits, scores, sizes, ids, slots), (n, k, length, start))
        self._launch(
            self.patch_kernel, n * k, 256, (fields, xx, yy, ids, slots, patches),
            (fields.shape[1], k, start, shift, length),
        )
