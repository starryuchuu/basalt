// src/kernels/cuda/ptq1_0.cu - PrismML PTQ1_0 ternary (1.75 bpw, g128) + signed FWHT-1024 kernels for Blackwell (sm_120).
// - Fused RMSNorm / AttnGate / SwiGLU + signs + FWHT-1024 + Q8_1 (decode) / INT8 (prefill)
// - Decode GEMV/window-GEMM: 2-row activation-sharing coalesced dp4a (bitwise invariant across T)
// - Prefill GEMM: zero-scratch pipelined PTQ1_0 -> swizzled SMEM -> INT8 Tensor Core m16n8k32 MMA (exact ternary & FP16 scale)
#include "basalt/kernels/ptq1_0.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels::ptq1_0 {
namespace {

struct BlockPtq1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    __half d;
};
static_assert(sizeof(BlockPtq1_0) == kBlockBytes, "BlockPtq1_0 must be 28 bytes");

__device__ __forceinline__ int dp4a_us(uint32_t a_u8, int b_s8, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a_u8), "r"(b_s8), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t trit_step(uint32_t& vlo, uint32_t& vhi) {
    const uint32_t wlo = vlo * 3u;
    const uint32_t whi = vhi * 3u;
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

// Convert 4 packed unsigned trits {0, 1, 2} -> 4 packed signed int8 {-1, 0, +1} in 2 ALU ops with zero borrow!
// 0 -> (0+0x7F)^0x80 = 0xFF (-1); 1 -> (1+0x7F)^0x80 = 0x00 (0); 2 -> (2+0x7F)^0x80 = 0x01 (+1).
__device__ __forceinline__ uint32_t trits_u8_to_s8(uint32_t q) {
    return (q + 0x7F7F7F7Fu) ^ 0x80808080u;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ unsigned su(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

constexpr int kFloatMagic = 0x4B400000;
constexpr float kFloatMagicF = 12582912.0f;

__device__ __forceinline__ void mma_s8_magic(int& c0, int& c1, int& c2, int& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
    int m = kFloatMagic;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(m), "r"(m), "r"(m), "r"(m));
}

__device__ __forceinline__ void mma_s8_acc(int& c0, int& c1, int& c2, int& c3,
                                           unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                           unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void butterfly_f(float& lo, float& hi) {
    const float a = lo, b = hi;
    lo = a + b;
    hi = a - b;
}

__device__ __forceinline__ void unpack_bf16x4(uint2 w, float (&v)[4]) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
}

// Register-first 1024-point Sylvester Walsh-Hadamard Transform in a 256-thread CTA (2 __syncthreads() total).
// Thread `tid` holds contiguous elements 4*tid .. 4*tid+3 in `v[0..3]`.
// Returns normalized (1/32) * H_1024 in `s[0..1023]` AND in `v[0..3]`.
__device__ __forceinline__ void fwht_1024_reg(float (&v)[4], float* __restrict__ s, int tid) {
    const int lane = tid & 31;
    // Strides 1 and 2 in registers
    butterfly_f(v[0], v[1]);
    butterfly_f(v[2], v[3]);
    butterfly_f(v[0], v[2]);
    butterfly_f(v[1], v[3]);
    // Strides 4..64 via warp shuffles (lane bit b corresponds to element bit b+2)
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = upper ? (other - v[i]) : (v[i] + other);
        }
    }
    *reinterpret_cast<float4*>(&s[4 * tid]) = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    // Strides 128, 256, 512 across the 8 warps
    if (tid < 128) {
        float u[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) u[w] = s[w * 128 + tid];
        #pragma unroll
        for (int st = 1; st < 8; st <<= 1) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if ((w & st) == 0) butterfly_f(u[w], u[w + st]);
            }
        }
        #pragma unroll
        for (int w = 0; w < 8; ++w) s[w * 128 + tid] = u[w] * 0.03125f;
    }
    __syncthreads();
}

// ---- 1024-point Sylvester Walsh-Hadamard Transform in a 256-thread CTA (2 __syncthreads() total) ----
__device__ __forceinline__ void fwht_1024_smem(float* s, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = warp * 128;

    float r0 = s[base + 0 * 32 + lane];
    float r1 = s[base + 1 * 32 + lane];
    float r2 = s[base + 2 * 32 + lane];
    float r3 = s[base + 3 * 32 + lane];

    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float t0 = __shfl_xor_sync(0xFFFFFFFFu, r0, h);
        float t1 = __shfl_xor_sync(0xFFFFFFFFu, r1, h);
        float t2 = __shfl_xor_sync(0xFFFFFFFFu, r2, h);
        float t3 = __shfl_xor_sync(0xFFFFFFFFu, r3, h);
        if ((lane & h) == 0) {
            r0 = r0 + t0; r1 = r1 + t1; r2 = r2 + t2; r3 = r3 + t3;
        } else {
            r0 = t0 - r0; r1 = t1 - r1; r2 = t2 - r2; r3 = t3 - r3;
        }
    }

    {
        float a0 = r0 + r1, a1 = r0 - r1;
        float a2 = r2 + r3, a3 = r2 - r3;
        r0 = a0 + a2; r2 = a0 - a2;
        r1 = a1 + a3; r3 = a1 - a3;
    }

    s[base + 0 * 32 + lane] = r0;
    s[base + 1 * 32 + lane] = r1;
    s[base + 2 * 32 + lane] = r2;
    s[base + 3 * 32 + lane] = r3;
    __syncthreads();

    if (tid < 128) {
        float v0 = s[tid + 0 * 128];
        float v1 = s[tid + 1 * 128];
        float v2 = s[tid + 2 * 128];
        float v3 = s[tid + 3 * 128];
        float v4 = s[tid + 4 * 128];
        float v5 = s[tid + 5 * 128];
        float v6 = s[tid + 6 * 128];
        float v7 = s[tid + 7 * 128];

        float b0 = v0 + v1, b1 = v0 - v1;
        float b2 = v2 + v3, b3 = v2 - v3;
        float b4 = v4 + v5, b5 = v4 - v5;
        float b6 = v6 + v7, b7 = v6 - v7;

        float c0 = b0 + b2, c2 = b0 - b2;
        float c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6;
        float c5 = b5 + b7, c7 = b5 - b7;

        s[tid + 0 * 128] = c0 + c4; s[tid + 4 * 128] = c0 - c4;
        s[tid + 1 * 128] = c1 + c5; s[tid + 5 * 128] = c1 - c5;
        s[tid + 2 * 128] = c2 + c6; s[tid + 6 * 128] = c2 - c6;
        s[tid + 3 * 128] = c3 + c7; s[tid + 7 * 128] = c3 - c7;
    }
    __syncthreads();
}

// Quantize one rotated 1024-float block in s[0..1023] into planar Q8_1 (8 blocks of 128 elems)
__device__ __forceinline__ void quantize_s1024_to_pt(const float* s, int tid, int fblk, int nblk, uint8_t* col_base) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kb = fblk * 8 + warp;
    __half2* ds_out = reinterpret_cast<__half2*>(col_base + (size_t) 8 * nblk * 16 + (size_t) kb * 16);

    #pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const float val = s[warp * 128 + sb * 32 + lane];
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d = amax * (1.0f / 127.0f);
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * id);
        q = max(-127, min(127, q));

        int isum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, off);
        }

        const int plane = sb * 2 + (lane >> 4);
        const int byte_idx = lane & 15;
        col_base[(size_t) plane * nblk * 16 + (size_t) kb * 16 + byte_idx] = (uint8_t) (int8_t) q;

        if (lane == 0) {
            ds_out[sb] = __halves2half2(__float2half(d), __short_as_half((short) isum));
        }
    }
}

// Forward FWHT-1024 + optional GDN V-permute + pre-signs -> Planar-Transposed Q8_1 (2 barriers total)
template <bool UsePdl = false>
__global__ void __launch_bounds__(256)
k_fwht_quantize_pt(const float* __restrict__ x, int T, int K,
                   const float* __restrict__ signs, bool gdn_v_perm,
                   int hd, int nk, int rep,
                   uint8_t* __restrict__ pt_act) {
    const int n_fblk = K / kFwhtBlock;
    const int nblk = K / kBlockElems;
    const int row = blockIdx.y;
    const int fblk = blockIdx.x;
    if (row >= T || fblk >= n_fblk) {
        if constexpr (UsePdl) { pdl_wait(); pdl_launch_dependents(); }
        return;
    }

    __shared__ __align__(16) float s[kFwhtBlock];
    const int tid = threadIdx.x;
    const float* x_row = x + (size_t) row * K;
    const int k0 = fblk * kFwhtBlock;
    const int base_k = k0 + 4 * tid;
    const float4 sv = signs ? __ldg(reinterpret_cast<const float4*>(signs + base_k)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (UsePdl) pdl_wait();

    float v[4];
    if (!gdn_v_perm) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + base_k));
        v[0] = xv.x; v[1] = xv.y; v[2] = xv.z; v[3] = xv.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dst_k = base_k + i;
            const int d = dst_k % hd;
            const int r = (dst_k / hd) % rep;
            const int k = dst_k / (hd * rep);
            v[i] = __ldg(x_row + (d + hd * (k + nk * r)));
        }
    }
    if (signs) {
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
    }

    fwht_1024_reg(v, s, tid);
    if constexpr (UsePdl) pdl_launch_dependents();
    uint8_t* col_base = pt_act + (size_t) row * (size_t) nblk * 9 * 16;
    quantize_s1024_to_pt(s, tid, fblk, nblk, col_base);
}

// Fused RMSNorm (BF16 residual) + pre-signs + FWHT-1024 + Planar Q8_1 quantize (decode).
// Grid: (K/1024, T) when T < sms so all FWHT blocks run in parallel across SMs,
// or (1, T) when whole_row == true. Fixed-order reduction guarantees bitwise determinism.
template <bool UsePdl = false>
__global__ void __launch_bounds__(256)
k_rms_norm_fwht_quantize_pt(const uint16_t* __restrict__ x_bf16,
                            const float* __restrict__ norm_w, float eps,
                            int T, int K,
                            const float* __restrict__ signs,
                            bool whole_row,
                            uint8_t* __restrict__ pt_act,
                            float* __restrict__ xn_out) {
    const int row = blockIdx.y;
    if (row >= T) {
        if constexpr (UsePdl) { pdl_wait(); pdl_launch_dependents(); }
        return;
    }
    const int tid = threadIdx.x;
    const int n_fblk = K / kFwhtBlock;
    const int nblk = K / kBlockElems;

    __shared__ __align__(16) float s[kFwhtBlock];
    __shared__ float red[8];
    if constexpr (UsePdl) pdl_wait();

    // 4-in-flight uint2 (bf16x4) fixed-order RMS reduction
    const uint2* x_row4 = reinterpret_cast<const uint2*>(x_bf16 + (size_t) row * K);
    const int words = K >> 2;
    float ss = 0.0f;
    for (int first = tid; first < words; first += 4 * 256) {
        uint2 pk[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = first + j * 256;
            pk[j] = w < words ? __ldg(x_row4 + w) : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float f[4];
            unpack_bf16x4(pk[j], f);
            ss += f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += red[i];
    const float inv_rms = rsqrtf(sum / (float) K + eps);

    float* xn_row = xn_out ? (xn_out + (size_t) row * K) : nullptr;
    uint8_t* col_base = pt_act + (size_t) row * (size_t) nblk * 9 * 16;

    const int f_begin = whole_row ? 0 : (int) blockIdx.x;
    const int f_end   = whole_row ? n_fblk : (f_begin + 1);
    for (int fblk = f_begin; fblk < f_end; ++fblk) {
        const int base_k = fblk * kFwhtBlock + 4 * tid;
        float v[4];
        unpack_bf16x4(__ldg(x_row4 + (base_k >> 2)), v);
        const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w + base_k));
        v[0] = v[0] * inv_rms * nw.x;
        v[1] = v[1] * inv_rms * nw.y;
        v[2] = v[2] * inv_rms * nw.z;
        v[3] = v[3] * inv_rms * nw.w;
        if (xn_row) {
            *reinterpret_cast<float4*>(xn_row + base_k) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (signs) {
            const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + base_k));
            v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
        }
        fwht_1024_reg(v, s, tid);
        if constexpr (UsePdl) {
            if (fblk + 1 == f_end) pdl_launch_dependents();
        }
        quantize_s1024_to_pt(s, tid, fblk, nblk, col_base);
        if (whole_row && fblk + 1 < f_end) __syncthreads();
    }
}

// Quantize one rotated 1024-float block in s[0..1023] into per-128-group INT8 [T, K] + FP32 scale [T, K/128].
// Each warp (32 lanes x 4 elems = 128 elems) owns one 128-group -> 100% coalesced uint32 stores!
__device__ __forceinline__ void quantize_s1024_to_g128(const float* __restrict__ s, int tid, int row,
                                                       int fblk, int K,
                                                       uint32_t* __restrict__ qx,
                                                       float* __restrict__ group_scale) {
    const int warp = tid >> 5;   // 0..7 -> 8 groups of 128 inside the 1024-block
    const int lane = tid & 31;   // 0..31 -> 4 contiguous elements per lane
    const float4 fv = *reinterpret_cast<const float4*>(s + warp * 128 + lane * 4);
    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    auto q8 = [&](float v) -> uint32_t {
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        return (uint32_t) q & 0xFFu;
    };
    const uint32_t packed = q8(fv.x) | (q8(fv.y) << 8) | (q8(fv.z) << 16) | (q8(fv.w) << 24);
    const int grp = fblk * 8 + warp;
    const int groups = K >> 7;
    qx[((size_t) row * K + (size_t) grp * 128) / 4 + lane] = packed;
    if (lane == 0) {
        group_scale[(size_t) row * groups + grp] = amax * (1.0f / 127.0f);
    }
}

// Parallel per-128-group FWHT-1024 + INT8 quantize (Plain FP32 input with optional GDN V-perm).
// Grid: (K / 1024, T) -> all 1024-blocks run in parallel across SMs, zero intermediate buffers!
__global__ void __launch_bounds__(256)
k_g128_quant_plain(const float* __restrict__ x, int T, int K,
                   const float* __restrict__ signs, bool gdn_v_perm,
                   int hd, int nk, int rep,
                   uint32_t* __restrict__ qx, float* __restrict__ group_scale) {
    const int row = blockIdx.y;
    const int fblk = blockIdx.x;
    if (row >= T || fblk >= (K / kFwhtBlock)) return;

    __shared__ __align__(16) float s[kFwhtBlock];
    const int tid = threadIdx.x;
    const float* x_row = x + (size_t) row * K;
    const int base_k = fblk * kFwhtBlock + 4 * tid;

    float v[4];
    if (!gdn_v_perm) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + base_k));
        v[0] = xv.x; v[1] = xv.y; v[2] = xv.z; v[3] = xv.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dst_k = base_k + i;
            const int d = dst_k % hd;
            const int r = (dst_k / hd) % rep;
            const int k = dst_k / (hd * rep);
            v[i] = __ldg(x_row + (d + hd * (k + nk * r)));
        }
    }
    if (signs) {
        const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + base_k));
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
    }

    fwht_1024_reg(v, s, tid);
    quantize_s1024_to_g128(s, tid, row, fblk, K, qx, group_scale);
}

// Parallel per-128-group RMSNorm (BF16 residual) + signs + FWHT-1024 + INT8 quantize.
// Grid: (1, T) when T >= 26 (prefill), or (K / 1024, T) when T < 26.
__global__ void __launch_bounds__(256)
k_g128_quant_rmsnorm(const uint16_t* __restrict__ x_bf16,
                     const float* __restrict__ norm_w, float eps,
                     int T, int K,
                     const float* __restrict__ signs,
                     bool whole_row,
                     uint32_t* __restrict__ qx, float* __restrict__ group_scale,
                     float* __restrict__ xn_out) {
    const int row = blockIdx.y;
    if (row >= T) return;
    const int tid = threadIdx.x;
    const int n_fblk = K / kFwhtBlock;

    __shared__ __align__(16) float s[kFwhtBlock];
    __shared__ float red[8];

    const uint2* x_row4 = reinterpret_cast<const uint2*>(x_bf16 + (size_t) row * K);
    const int words = K >> 2;
    float ss = 0.0f;
    for (int first = tid; first < words; first += 4 * 256) {
        uint2 pk[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = first + j * 256;
            pk[j] = w < words ? __ldg(x_row4 + w) : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float f[4];
            unpack_bf16x4(pk[j], f);
            ss += f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += red[i];
    const float inv_rms = rsqrtf(sum / (float) K + eps);

    float* xn_row = xn_out ? (xn_out + (size_t) row * K) : nullptr;
    const int f_begin = whole_row ? 0 : (int) blockIdx.x;
    const int f_end   = whole_row ? n_fblk : (f_begin + 1);
    for (int fblk = f_begin; fblk < f_end; ++fblk) {
        const int base_k = fblk * kFwhtBlock + 4 * tid;
        float v[4];
        unpack_bf16x4(__ldg(x_row4 + (base_k >> 2)), v);
        const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w + base_k));
        v[0] = v[0] * inv_rms * nw.x;
        v[1] = v[1] * inv_rms * nw.y;
        v[2] = v[2] * inv_rms * nw.z;
        v[3] = v[3] * inv_rms * nw.w;
        if (xn_row) {
            *reinterpret_cast<float4*>(xn_row + base_k) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (signs) {
            const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + base_k));
            v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
        }
        fwht_1024_reg(v, s, tid);
        quantize_s1024_to_g128(s, tid, row, fblk, K, qx, group_scale);
        if (whole_row && fblk + 1 < f_end) __syncthreads();
    }
}

// Parallel Fused SwiGLU (silu(gate) * up) + signs + FWHT-1024 + per-128-group INT8 quantize.
// Eliminates both swiglu_scaled kernel and the 35 MB FP32 b.h global round-trip!
__global__ void __launch_bounds__(256)
k_g128_quant_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                    int T, int K, const float* __restrict__ signs,
                    uint32_t* __restrict__ qx, float* __restrict__ group_scale) {
    const int row = blockIdx.y;
    const int fblk = blockIdx.x;
    if (row >= T || fblk >= (K / kFwhtBlock)) return;

    __shared__ __align__(16) float s[kFwhtBlock];
    const int tid = threadIdx.x;
    const size_t off = (size_t) row * K + fblk * kFwhtBlock + 4 * tid;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up + off));

    float v[4] = {
        silu_f(gv.x) * uv.x,
        silu_f(gv.y) * uv.y,
        silu_f(gv.z) * uv.z,
        silu_f(gv.w) * uv.w,
    };
    if (signs) {
        const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + fblk * kFwhtBlock + 4 * tid));
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
    }

    fwht_1024_reg(v, s, tid);
    quantize_s1024_to_g128(s, tid, row, fblk, K, qx, group_scale);
}

// Fused Attention Gate (ao * sigmoid(q_full_gate)) + pre-signs + FWHT-1024 + planar Q8_1 quantize (decode).
// Grid: (K / 1024, T) where K = n_head * HD. Eliminates separate attn_gate launch and b.ag DRAM round-trip.
template <int HD, bool UsePdl = false>
__global__ void __launch_bounds__(256)
k_attn_gate_fwht_quantize_pt(const float* __restrict__ ao, const float* __restrict__ q_full,
                             int T, int n_head, int head_dim_rt, const float* __restrict__ signs,
                             uint8_t* __restrict__ pt_act) {
    const int hd = HD > 0 ? HD : head_dim_rt;
    const int K = n_head * hd;
    const int n_fblk = K / kFwhtBlock;
    const int nblk = K / kBlockElems;
    const int row = blockIdx.y;
    const int fblk = blockIdx.x;
    if (row >= T || fblk >= n_fblk) {
        if constexpr (UsePdl) { pdl_wait(); pdl_launch_dependents(); }
        return;
    }

    __shared__ __align__(16) float s[kFwhtBlock];
    const int tid = threadIdx.x;
    const int base_k = fblk * kFwhtBlock + 4 * tid;
    const int head = HD == 256 ? (base_k >> 8) : (HD == 128 ? (base_k >> 7) : (base_k / hd));
    const int d    = HD == 256 ? (base_k & 255) : (HD == 128 ? (base_k & 127) : (base_k % hd));
    const float4 sv = signs ? __ldg(reinterpret_cast<const float4*>(signs + base_k)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (UsePdl) pdl_wait();

    const float4 a4 = __ldg(reinterpret_cast<const float4*>(ao + (size_t) row * K + base_k));
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(q_full + ((size_t) row * n_head + head) * (2 * hd) + hd + d));
    float v[4] = {
        a4.x / (1.0f + expf(-g4.x)),
        a4.y / (1.0f + expf(-g4.y)),
        a4.z / (1.0f + expf(-g4.z)),
        a4.w / (1.0f + expf(-g4.w)),
    };
    if (signs) {
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
    }

    fwht_1024_reg(v, s, tid);
    if constexpr (UsePdl) pdl_launch_dependents();
    uint8_t* col_base = pt_act + (size_t) row * (size_t) nblk * 9 * 16;
    quantize_s1024_to_pt(s, tid, fblk, nblk, col_base);
}

// Fused Attention Gate + pre-signs + FWHT-1024 + per-128-group INT8 quantize (prefill).
template <int HD>
__global__ void __launch_bounds__(256)
k_g128_quant_attn_gate(const float* __restrict__ ao, const float* __restrict__ q_full,
                       int T, int n_head, int head_dim_rt, const float* __restrict__ signs,
                       uint32_t* __restrict__ qx, float* __restrict__ group_scale) {
    const int hd = HD > 0 ? HD : head_dim_rt;
    const int K = n_head * hd;
    const int row = blockIdx.y;
    const int fblk = blockIdx.x;
    if (row >= T || fblk >= (K / kFwhtBlock)) return;

    __shared__ __align__(16) float s[kFwhtBlock];
    const int tid = threadIdx.x;
    const int base_k = fblk * kFwhtBlock + 4 * tid;
    const int head = HD == 256 ? (base_k >> 8) : (HD == 128 ? (base_k >> 7) : (base_k / hd));
    const int d    = HD == 256 ? (base_k & 255) : (HD == 128 ? (base_k & 127) : (base_k % hd));

    const float4 a4 = __ldg(reinterpret_cast<const float4*>(ao + (size_t) row * K + base_k));
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(q_full + ((size_t) row * n_head + head) * (2 * hd) + hd + d));
    float v[4] = {
        a4.x / (1.0f + expf(-g4.x)),
        a4.y / (1.0f + expf(-g4.y)),
        a4.z / (1.0f + expf(-g4.z)),
        a4.w / (1.0f + expf(-g4.w)),
    };
    if (signs) {
        const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + base_k));
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
    }

    fwht_1024_reg(v, s, tid);
    quantize_s1024_to_g128(s, tid, row, fblk, K, qx, group_scale);
}

// Dequantize one BlockPtq1_0 (128 weights) into out_128[0..127] (float) by a single warp (32 lanes)
__device__ __forceinline__ void dequant_block_warp(const BlockPtq1_0* blk, float* out_128, int lane, float scale = 1.0f) {
    const float d = __half2float(blk->d) * scale;
    if (lane < 16) {
        uint32_t v = blk->qs[lane];
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            const uint32_t w = v * 3u;
            v = w & 0xFFu;
            const int xi = (int) (w >> 8) - 1;
            out_128[n * 16 + lane] = (float) xi * d;
        }
    } else if (lane < 24) {
        const int m = lane - 16;
        uint32_t v = blk->qs[16 + m];
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            const uint32_t w = v * 3u;
            v = w & 0xFFu;
            const int xi = (int) (w >> 8) - 1;
            out_128[80 + n * 8 + m] = (float) xi * d;
        }
    } else if (lane < 26) {
        const int h = lane - 24;
        uint32_t v = blk->qh[h];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t w = v * 3u;
            v = w & 0xFFu;
            const int xi = (int) (w >> 8) - 1;
            out_128[120 + n * 2 + h] = (float) xi * d;
        }
    }
}

// Inverse-Hadamard PTQ1_0 embedding lookup: h = signs * (H_1024 * dequant(embd[tok]))
__global__ void __launch_bounds__(256)
k_ptq1_0_embed_rows(const BlockPtq1_0* __restrict__ embd, const int32_t* __restrict__ tok,
                    int T, int K, const float* __restrict__ signs,
                    float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16) {
    constexpr float kScale = 0.03125f;
    const int n_fblk = K / kFwhtBlock;
    const int nblk = K / kBlockElems;
    const int row = blockIdx.y;
    const int fblk = blockIdx.x;
    if (row >= T || fblk >= n_fblk) return;

    __shared__ __align__(16) float s[kFwhtBlock];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t id = tok[row];
    const BlockPtq1_0* blk = embd + (size_t) id * nblk + fblk * 8 + warp;
    dequant_block_warp(blk, s + warp * 128, lane, kScale);
    __syncthreads();

    fwht_1024_smem(s, tid);

    const int base_k = fblk * kFwhtBlock + 4 * tid;
    float4 fv = *reinterpret_cast<const float4*>(&s[4 * tid]);
    if (signs) {
        const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + base_k));
        fv.x *= sv.x; fv.y *= sv.y; fv.z *= sv.z; fv.w *= sv.w;
    }
    if (out_f32) {
        *reinterpret_cast<float4*>(out_f32 + (size_t) row * K + base_k) = fv;
    }
    if (out_bf16) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(fv.x, fv.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(fv.z, fv.w);
        *reinterpret_cast<uint2*>(out_bf16 + (size_t) row * K + base_k) =
            make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
    }
}

// =================================================================================================
// 1A. 2-ROW ACTIVATION-SHARING DP4A DECODE KERNEL (581 GB/s @ T=1, optimal for T = 1..4)
//     Zero shared memory, zero __syncthreads(), 8-thread warp shuffle reduction (bitwise invariant).
// =================================================================================================
template <int NCOLS>
__device__ __forceinline__ void ptq1_0_block_dot_pair(
    const BlockPtq1_0* __restrict__ bq0,
    const BlockPtq1_0* __restrict__ bq1,
    const uint8_t* __restrict__ pt_base,
    size_t col_stride,
    int kbx, int nblk,
    float (&row_acc0)[NCOLS],
    float (&row_acc1)[NCOLS]) {

    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(bq0);
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(bq1);
    const size_t ds_off = (size_t) (8 * nblk + kbx) * 16;

    int sumi0[NCOLS], sumi1[NCOLS];
    float acc0[NCOLS], acc1[NCOLS];
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        sumi0[j] = 0; sumi1[j] = 0;
        acc0[j] = 0.0f; acc1[j] = 0.0f;
    }

    auto fold = [&](int k) {
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const __half2 ds = __ldg(reinterpret_cast<const __half2*>(pt_base + (size_t) j * col_stride + ds_off) + k);
            const float d8 = __low2float(ds);
            const int isum = __half_as_short(__high2half(ds));
            acc0[j] = __fmaf_rn(d8, (float) (sumi0[j] - isum), acc0[j]);
            acc1[j] = __fmaf_rn(d8, (float) (sumi1[j] - isum), acc1[j]);
            sumi0[j] = 0;
            sumi1[j] = 0;
        }
    };

    auto dp4_pair = [&](int plane, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
        const size_t p_off = (size_t) (plane * nblk + kbx) * 16;
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int4 u = __ldg(reinterpret_cast<const int4*>(pt_base + (size_t) j * col_stride + p_off));
            sumi0[j] = dp4a_us(a0, u.x, sumi0[j]);
            sumi0[j] = dp4a_us(a1, u.y, sumi0[j]);
            sumi0[j] = dp4a_us(a2, u.z, sumi0[j]);
            sumi0[j] = dp4a_us(a3, u.w, sumi0[j]);
            sumi1[j] = dp4a_us(b0, u.x, sumi1[j]);
            sumi1[j] = dp4a_us(b1, u.y, sumi1[j]);
            sumi1[j] = dp4a_us(b2, u.z, sumi1[j]);
            sumi1[j] = dp4a_us(b3, u.w, sumi1[j]);
        }
    };

    uint32_t vlo0[4], vhi0[4], vlo1[4], vhi1[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t p0 = __ldcs(w0 + g);
        vlo0[g] = __byte_perm(p0, 0, 0x4140);
        vhi0[g] = __byte_perm(p0, 0, 0x4342);
        const uint32_t p1 = __ldcs(w1 + g);
        vlo1[g] = __byte_perm(p1, 0, 0x4140);
        vhi1[g] = __byte_perm(p1, 0, 0x4342);
    }
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        dp4_pair(t,
                 trit_step(vlo0[0], vhi0[0]), trit_step(vlo0[1], vhi0[1]),
                 trit_step(vlo0[2], vhi0[2]), trit_step(vlo0[3], vhi0[3]),
                 trit_step(vlo1[0], vhi1[0]), trit_step(vlo1[1], vhi1[1]),
                 trit_step(vlo1[2], vhi1[2]), trit_step(vlo1[3], vhi1[3]));
        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    uint32_t rlo0[2], rhi0[2], rlo1[2], rhi1[2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t p0 = __ldcs(w0 + 4 + g);
        rlo0[g] = __byte_perm(p0, 0, 0x4140);
        rhi0[g] = __byte_perm(p0, 0, 0x4342);
        const uint32_t p1 = __ldcs(w1 + 4 + g);
        rlo1[g] = __byte_perm(p1, 0, 0x4140);
        rhi1[g] = __byte_perm(p1, 0, 0x4342);
    }
    {
        const uint32_t a0 = trit_step(rlo0[0], rhi0[0]), a1 = trit_step(rlo0[1], rhi0[1]);
        const uint32_t a2 = trit_step(rlo0[0], rhi0[0]), a3 = trit_step(rlo0[1], rhi0[1]);
        const uint32_t b0 = trit_step(rlo1[0], rhi1[0]), b1 = trit_step(rlo1[1], rhi1[1]);
        const uint32_t b2 = trit_step(rlo1[0], rhi1[0]), b3 = trit_step(rlo1[1], rhi1[1]);
        dp4_pair(5, a0, a1, a2, a3, b0, b1, b2, b3);
        fold(2);
    }
    {
        const uint32_t a0 = trit_step(rlo0[0], rhi0[0]), a1 = trit_step(rlo0[1], rhi0[1]);
        const uint32_t a2 = trit_step(rlo0[0], rhi0[0]), a3 = trit_step(rlo0[1], rhi0[1]);
        const uint32_t b0 = trit_step(rlo1[0], rhi1[0]), b1 = trit_step(rlo1[1], rhi1[1]);
        const uint32_t b2 = trit_step(rlo1[0], rhi1[0]), b3 = trit_step(rlo1[1], rhi1[1]);
        dp4_pair(6, a0, a1, a2, a3, b0, b1, b2, b3);
    }
    const uint32_t w6_0 = __ldcs(w0 + 6);
    const uint32_t w6_1 = __ldcs(w1 + 6);
    {
        const uint32_t a0 = trit_step(rlo0[0], rhi0[0]), a1 = trit_step(rlo0[1], rhi0[1]);
        const uint32_t b0 = trit_step(rlo1[0], rhi1[0]), b1 = trit_step(rlo1[1], rhi1[1]);
        uint32_t a2, a3, b2, b3;
        auto uqh = [](uint32_t w6, uint32_t& q0, uint32_t& q1) {
            uint32_t v = (w6 & 0xFFu) | ((w6 & 0xFF00u) << 8);
            const uint32_t x0 = v * 3u; v = x0 & 0x00FF00FFu;
            const uint32_t x1 = v * 3u; v = x1 & 0x00FF00FFu;
            q0 = __byte_perm(x0, x1, 0x7531);
            const uint32_t x2 = v * 3u; v = x2 & 0x00FF00FFu;
            const uint32_t x3 = v * 3u;
            q1 = __byte_perm(x2, x3, 0x7531);
        };
        uqh(w6_0, a2, a3);
        uqh(w6_1, b2, b3);
        dp4_pair(7, a0, a1, a2, a3, b0, b1, b2, b3);
        fold(3);
    }

    const float dw0 = __half2float(__ushort_as_half((uint16_t) (w6_0 >> 16)));
    const float dw1 = __half2float(__ushort_as_half((uint16_t) (w6_1 >> 16)));
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        row_acc0[j] = __fmaf_rn(dw0, acc0[j], row_acc0[j]);
        row_acc1[j] = __fmaf_rn(dw1, acc1[j], row_acc1[j]);
    }
}

__device__ __forceinline__ int sw128(int row, int byte) {
    return row * 128 + (byte ^ ((row & 7) << 4));
}

__device__ __forceinline__ void unpack_qh_pair(uint32_t w6, uint32_t& q0, uint32_t& q1) {
    uint32_t v = (w6 & 0xFFu) | ((w6 & 0xFF00u) << 8);
    const uint32_t x0 = v * 3u; v = x0 & 0x00FF00FFu;
    const uint32_t x1 = v * 3u; v = x1 & 0x00FF00FFu;
    q0 = __byte_perm(x0, x1, 0x7531);
    const uint32_t x2 = v * 3u; v = x2 & 0x00FF00FFu;
    const uint32_t x3 = v * 3u;
    q1 = __byte_perm(x2, x3, 0x7531);
}

struct DevMatrix {
    const BlockPtq1_0* w;
    int64_t rows;
    int64_t row_off;
    float* y;
    uint16_t* y16;
    int64_t ld_y;
};

struct DevCall {
    DevMatrix m[kMaxMatrices];
    int n;
    int nblk;
    int64_t total_rows;
};

template <int NCOLS, int EPI, bool UsePdl = false>
__launch_bounds__(128, 4)
__global__ void k_ptq1_0_decode_dp4a(const DevCall dc, const uint8_t* __restrict__ pt_act, int t_off) {
    const int tid = threadIdx.x;
    const int row_in_cta = tid >> 3;
    const int lane_k = tid & 7;
    const int nblk = dc.nblk;
    const size_t col_stride = (size_t) nblk * 9 * 16;
    const uint8_t* pt_base = pt_act + (size_t) t_off * col_stride;

    if constexpr (EPI == (int) Epilogue::SwiGLU) {
        const int64_t g_row = (int64_t) blockIdx.x * 16 + row_in_cta;
        if (g_row >= dc.total_rows) { if constexpr (UsePdl) pdl_wait(); return; }
        const BlockPtq1_0* wg_row = dc.m[0].w + g_row * nblk;
        const BlockPtq1_0* wu_row = dc.m[1].w + g_row * nblk;
        float acc_g[NCOLS], acc_u[NCOLS];
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) { acc_g[j] = 0.0f; acc_u[j] = 0.0f; }
        if constexpr (UsePdl) pdl_wait();

        for (int kb = lane_k; kb < nblk; kb += 8) {
            ptq1_0_block_dot_pair<NCOLS>(wg_row + kb, wu_row + kb, pt_base, col_stride, kb, nblk, acc_g, acc_u);
        }

        if constexpr (UsePdl) pdl_launch_dependents();
        #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                acc_g[j] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[j], off, 8);
                acc_u[j] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[j], off, 8);
            }
            if (lane_k == 0) {
                dc.m[0].y[(size_t) (t_off + j) * dc.m[0].ld_y + g_row] = silu_f(acc_g[j]) * acc_u[j];
            }
        }
        return;
    }

    const int64_t g_row0 = ((int64_t) blockIdx.x * 16 + row_in_cta) * 2;
    if (g_row0 >= dc.total_rows) { if constexpr (UsePdl) pdl_wait(); return; }
    int mi = 0;
    if (dc.n > 1 && g_row0 >= dc.m[1].row_off) mi = 1;
    if (dc.n > 2 && g_row0 >= dc.m[2].row_off) mi = 2;
    const DevMatrix& dm = dc.m[mi];
    const int64_t r0 = g_row0 - dm.row_off;
    if (r0 >= dm.rows) { if constexpr (UsePdl) pdl_wait(); return; }
    const bool has_pair = (r0 + 1 < dm.rows);
    const BlockPtq1_0* w_row0 = dm.w + r0 * nblk;
    const BlockPtq1_0* w_row1 = has_pair ? (w_row0 + nblk) : w_row0;

    float acc0[NCOLS], acc1[NCOLS];
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
    if constexpr (UsePdl) pdl_wait();

    for (int kb = lane_k; kb < nblk; kb += 8) {
        ptq1_0_block_dot_pair<NCOLS>(w_row0 + kb, w_row1 + kb, pt_base, col_stride, kb, nblk, acc0, acc1);
    }

    if constexpr (UsePdl) pdl_launch_dependents();
    #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            acc0[j] += __shfl_xor_sync(0xFFFFFFFFu, acc0[j], off, 8);
            acc1[j] += __shfl_xor_sync(0xFFFFFFFFu, acc1[j], off, 8);
        }
        if (lane_k == 0) {
            if constexpr (EPI == (int) Epilogue::AddBf16) {
                __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(dm.y16) + (size_t) (t_off + j) * dm.ld_y + r0;
                p0[0] = __float2bfloat16(__bfloat162float(p0[0]) + acc0[j]);
                if (has_pair) p0[1] = __float2bfloat16(__bfloat162float(p0[1]) + acc1[j]);
            } else {
                float* p0 = dm.y + (size_t) (t_off + j) * dm.ld_y + r0;
                p0[0] = acc0[j];
                if (has_pair) p0[1] = acc1[j];
            }
        }
    }
}

template <int EPI>
void launch_decode_epi(const DevCall& dc, const uint8_t* pt_act, int T, cudaStream_t s) {
    const int64_t rows_per_cta = (EPI == (int) Epilogue::SwiGLU) ? 16 : 32;
    const dim3 grid((unsigned) ((dc.total_rows + rows_per_cta - 1) / rows_per_cta));
    const dim3 block(128);
    if (T == 1) {
        launch_pdl(k_ptq1_0_decode_dp4a<1, EPI, true>, grid, block, 0, s, dc, pt_act, 0);
        return;
    }
    int t0 = 0;
    while (t0 < T) {
        const int rem = T - t0;
        if (rem >= 8) {
            k_ptq1_0_decode_dp4a<8, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 8;
        } else if (rem == 7) {
            k_ptq1_0_decode_dp4a<7, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 7;
        } else if (rem == 6) {
            k_ptq1_0_decode_dp4a<6, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 6;
        } else if (rem == 5) {
            k_ptq1_0_decode_dp4a<5, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 5;
        } else if (rem == 4) {
            k_ptq1_0_decode_dp4a<4, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 4;
        } else if (rem == 3) {
            k_ptq1_0_decode_dp4a<3, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 3;
        } else if (rem == 2) {
            k_ptq1_0_decode_dp4a<2, EPI><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 2;
        } else {
            k_ptq1_0_decode_dp4a<1, EPI, false><<<grid, block, 0, s>>>(dc, pt_act, t0);
            t0 += 1;
        }
    }
}

// Vectorized FP32 device-to-device copy kernel (keeps CUDA graphs pure Compute-Engine on WDDM)
__global__ void k_copy_f32(float* __restrict__ dst, const float* __restrict__ src, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
    }
}

__global__ void __launch_bounds__(32)
k_finalize_mtp_logprobs(float* __restrict__ lp, int S, int stride,
                        int32_t base_nv, int32_t tail_delta,
                        float* __restrict__ host_id_logp) {
    const int t = threadIdx.x;
    if (t >= S) return;
    float* row = lp + (size_t) t * stride;
    int32_t id = reinterpret_cast<const int32_t*>(row)[2];
    if (tail_delta > 0 && id >= base_nv) {
        id += tail_delta;
        reinterpret_cast<int32_t*>(row)[2] = id;
    }
    if (host_id_logp) {
        float2 pair;
        pair.x = __int_as_float(id);
        pair.y = row[3];
        *reinterpret_cast<float2*>(host_id_logp + (size_t) t * 2) = pair;
    }
}

// =================================================================================================
// 2. PIPELINED ZERO-SCRATCH INT8 TENSOR CORE PREFILL GEMM (NInfer-inspired sm_120 architecture)
//    - Per-128-group INT8 activations + exact ternary {-1,0,+1} weights + exact FP16 block scales
//    - 0x4B400000 magic bias eliminates quarter-rate I2F instructions (bitwise exact FADD!)
//    - Tall kernel (T > 64): 128 rows x (128 or 64 tokens) x 128 K, 8 warps, 66 KiB dynamic SMEM,
//      double-buffered cp.async activations + double-buffered unpacked weights + Ping-Pong warps
//      (warps 0..3 MMA while warps 4..7 unpack/FMA) -> ONLY 1 __syncthreads() per 128-K step!
//    - 26-SM makespan-optimal mixed 128/64-token tile schedule + Multi-output + Fused AddBf16!
// =================================================================================================

__device__ __forceinline__ void cp_async_cg_16(unsigned smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_ca_4(unsigned smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void load_ptq_half_raw(const BlockPtq1_0* __restrict__ blk, int half, uint32_t (&raw)[4]) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(blk);
    if (half == 0) {
        raw[0] = __ldcs(w32 + 0);
        raw[1] = __ldcs(w32 + 1);
        raw[2] = __ldcs(w32 + 2);
        raw[3] = __ldcs(w32 + 3);
    } else {
        raw[0] = __ldcs(w32 + 4);
        raw[1] = __ldcs(w32 + 5);
        raw[2] = __ldcs(w32 + 6);
        raw[3] = 0u;
    }
}

__device__ __forceinline__ void unpack_ptq_half_raw(const uint32_t (&raw)[4], int my_row, int half,
                                                    uint8_t* __restrict__ ws, float* __restrict__ wsc) {
    if (half == 0) {
        uint32_t vlo[4], vhi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vlo[j] = __byte_perm(raw[j], 0, 0x4140);
            vhi[j] = __byte_perm(raw[j], 0, 0x4342);
        }
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            const uint32_t q0 = trits_u8_to_s8(trit_step(vlo[0], vhi[0]));
            const uint32_t q1 = trits_u8_to_s8(trit_step(vlo[1], vhi[1]));
            const uint32_t q2 = trits_u8_to_s8(trit_step(vlo[2], vhi[2]));
            const uint32_t q3 = trits_u8_to_s8(trit_step(vlo[3], vhi[3]));
            *reinterpret_cast<uint4*>(ws + sw128(my_row, n * 16)) = make_uint4(q0, q1, q2, q3);
        }
    } else {
        uint32_t vlo0 = __byte_perm(raw[0], 0, 0x4140), vhi0 = __byte_perm(raw[0], 0, 0x4342);
        uint32_t vlo1 = __byte_perm(raw[1], 0, 0x4140), vhi1 = __byte_perm(raw[1], 0, 0x4342);
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            const uint32_t q0 = trits_u8_to_s8(trit_step(vlo0, vhi0));
            const uint32_t q1 = trits_u8_to_s8(trit_step(vlo1, vhi1));
            *reinterpret_cast<uint2*>(ws + sw128(my_row, 80 + n * 8)) = make_uint2(q0, q1);
        }
        uint32_t qh0, qh1;
        unpack_qh_pair(raw[2], qh0, qh1);
        *reinterpret_cast<uint2*>(ws + sw128(my_row, 120)) = make_uint2(trits_u8_to_s8(qh0), trits_u8_to_s8(qh1));
        wsc[my_row] = __half2float(__ushort_as_half((uint16_t) (raw[2] >> 16)));
    }
}

constexpr int kStageK = 128;

template <int Tokens>
struct PrefillXStage {
    uint8_t x[Tokens * kStageK];   // 16-byte chunks swizzled per token row
    float scale[Tokens];
};

template <int Rows>
struct PrefillWStage {
    uint8_t words[Rows * kStageK]; // 16-byte chunks swizzled per weight row
    float scale[Rows];
};

struct PrefillFragOff {
    unsigned a[4];
    unsigned b[4];
};

__device__ __forceinline__ PrefillFragOff prefill_frag_off(int a_row, int b_tok, int lane) {
    const unsigned l7 = (unsigned) (lane & 7);
    const unsigned ax = ((unsigned) (lane >> 4) ^ l7) << 4;
    const unsigned bx = ((unsigned) ((lane >> 3) & 1) ^ l7) << 4;
    PrefillFragOff f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        f.a[ks] = (unsigned) a_row * 128u + (ax ^ ((unsigned) ks << 5));
        f.b[ks] = (unsigned) b_tok * 128u + (bx ^ ((unsigned) ks << 5));
    }
    return f;
}

template <int Tokens, int Threads>
struct PrefillXStager {
    static constexpr int kChunks = Tokens * (kStageK / 16) / Threads;
    const uint8_t* src[kChunks];
    unsigned dst[kChunks];
    int bytes[kChunks];
    const uint8_t* sc_src;
    unsigned sc_dst;
    int sc_bytes;

    __device__ __forceinline__ PrefillXStager(int tid, const uint8_t* __restrict__ qx,
                                              const float* __restrict__ gscale,
                                              int K, int tok0, int live) {
        #pragma unroll
        for (int i = 0; i < kChunks; ++i) {
            const int item  = tid + i * Threads;
            const int tok   = item >> 3;
            const int chunk = item & 7;
            const int src_t = tok < live ? (tok0 + tok) : tok0;
            src[i]   = qx + (size_t) src_t * K + chunk * 16;
            dst[i]   = (unsigned) (tok * kStageK + ((chunk ^ (tok & 7)) << 4));
            bytes[i] = tok < live ? 16 : 0;
        }
        const int groups = K >> 7;
        const int tok    = tid & (Tokens - 1);
        const int src_t  = tok < live ? (tok0 + tok) : tok0;
        sc_src   = reinterpret_cast<const uint8_t*>(gscale + (size_t) src_t * groups);
        sc_dst   = (unsigned) offsetof(PrefillXStage<Tokens>, scale) + (unsigned) tok * 4u;
        sc_bytes = (tid < Tokens && tok < live) ? 4 : 0;
    }

    __device__ __forceinline__ void issue(int step, PrefillXStage<Tokens>& stage, int tid) const {
        const unsigned base = su(&stage);
        #pragma unroll
        for (int i = 0; i < kChunks; ++i) {
            cp_async_cg_16(base + dst[i], src[i] + (size_t) step * kStageK, bytes[i]);
        }
        if (tid < Tokens) {
            cp_async_ca_4(base + sc_dst, sc_src + (size_t) step * 4, sc_bytes);
        }
    }
};

constexpr int kTallRows    = 128;
constexpr int kTallThreads = 256;
constexpr int kTallStageLd = kTallRows + 4;   // 132 floats -> conflict-free & 16B aligned

constexpr size_t prefill_tall_smem_bytes() {
    const size_t stages = 2 * sizeof(PrefillXStage<128>) + 2 * sizeof(PrefillWStage<kTallRows>);
    const size_t epi    = (size_t) 128 * kTallStageLd * sizeof(float);
    return stages > epi ? stages : epi;
}

template <int Tokens>
struct TallCfg {
    static constexpr int kWarpsN   = Tokens / 32;            // 4 for 128, 2 for 64
    static constexpr int kWarpsM   = 8 / kWarpsN;            // 2 for 128, 4 for 64
    static constexpr int kWarpRows = kTallRows / kWarpsM;    // 64 for 128, 32 for 64
    static constexpr int kMTiles   = kWarpRows / 16;         // 4 for 128, 2 for 64
};

template <int Tokens, int MTiles, int EPI>
__device__ __forceinline__ void store_tall_epilogue(const DevMatrix& dm, int64_t r_base,
                                                    const float (&acc)[MTiles][4][4],
                                                    float* __restrict__ staged,
                                                    int tok0, int live,
                                                    int warp_row, int warp_tok, int tid) {
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = warp_row + mt * 16 + gid + (e >> 1) * 8;
                const int t = warp_tok + nt * 8 + 2 * lid + (e & 1);
                staged[t * kTallStageLd + r] = acc[mt][nt][e];
            }
        }
    }
    __syncthreads();

    if constexpr (EPI == (int) Epilogue::AddBf16) {
        constexpr int kChunks = kTallRows / 8;   // 16 chunks of 8 bf16 (= 16 B) per token
        #pragma unroll
        for (int i = 0; i < Tokens * kChunks / kTallThreads; ++i) {
            const int item  = tid + i * kTallThreads;
            const int tok   = item >> 4;
            const int chunk = item & 15;
            if (tok >= live) continue;
            const float* src = &staged[tok * kTallStageLd + chunk * 8];
            const float4 lo  = *reinterpret_cast<const float4*>(src);
            const float4 hi  = *reinterpret_cast<const float4*>(src + 4);
            float val[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            uint4* dst = reinterpret_cast<uint4*>(dm.y16 + (size_t) (tok0 + tok) * dm.ld_y + r_base + chunk * 8);
            const uint4 old = *dst;
            const unsigned ow[4] = {old.x, old.y, old.z, old.w};
            unsigned pk[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 cur = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[w]));
                const __nv_bfloat162 res = __floats2bfloat162_rn(val[2 * w] + cur.x, val[2 * w + 1] + cur.y);
                pk[w] = *reinterpret_cast<const unsigned*>(&res);
            }
            *dst = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
    } else {
        constexpr int kChunks = kTallRows / 4;   // 32 chunks of 4 floats (= 16 B) per token
        #pragma unroll
        for (int i = 0; i < Tokens * kChunks / kTallThreads; ++i) {
            const int item  = tid + i * kTallThreads;
            const int tok   = item >> 5;
            const int chunk = item & 31;
            if (tok >= live) continue;
            const float4 v = *reinterpret_cast<const float4*>(&staged[tok * kTallStageLd + chunk * 4]);
            *reinterpret_cast<float4*>(dm.y + (size_t) (tok0 + tok) * dm.ld_y + r_base + chunk * 4) = v;
        }
    }
}

template <int Tokens, int EPI>
__device__ __forceinline__ void prefill_tall_tile(const DevCall& dc,
                                                  const uint8_t* __restrict__ qx,
                                                  const float* __restrict__ gscale,
                                                  int K, int T, int row0, int tok0,
                                                  uint8_t* gemm_smem) {
    using Cfg = TallCfg<Tokens>;
    constexpr int MTiles = Cfg::kMTiles;
    using XStage = PrefillXStage<Tokens>;
    using WStage = PrefillWStage<kTallRows>;

    int mi = 0;
    if (dc.n > 1 && row0 >= dc.m[1].row_off) mi = 1;
    if (dc.n > 2 && row0 >= dc.m[2].row_off) mi = 2;
    const DevMatrix& dm = dc.m[mi];
    const int64_t r_base = (int64_t) row0 - dm.row_off;

    XStage* xs = reinterpret_cast<XStage*>(gemm_smem);
    WStage* ws = reinterpret_cast<WStage*>(gemm_smem + 2 * sizeof(PrefillXStage<128>));

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const int wm    = warp % Cfg::kWarpsM;
    const int wn    = warp / Cfg::kWarpsM;
    const bool pong = (warp >= 4);
    const int live  = min(Tokens, T - tok0);
    const int steps = K >> 7;

    const int my_row  = tid >> 1;   // 0..127
    const int my_half = tid & 1;    // 0 or 1
    const BlockPtq1_0* my_blks = dm.w + (r_base + my_row) * steps;

    uint32_t raw[4] = {};
    auto load_w = [&](int step) {
        load_ptq_half_raw(my_blks + step, my_half, raw);
    };
    auto decode_w = [&](WStage& w) {
        unpack_ptq_half_raw(raw, my_row, my_half, w.words, w.scale);
    };

    const PrefillFragOff f = prefill_frag_off(wm * Cfg::kWarpRows + (lane & 7) + (((lane >> 3) & 1) << 3),
                                              wn * 32 + (lane >> 4) * 8 + (lane & 7), lane);

    auto multiply = [&](const XStage& s, const WStage& w, int (&g)[MTiles][4][4]) {
        const unsigned x_base = su(s.x);
        const unsigned w_base = su(w.words);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned b[4][2];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                      x_base + f.b[ks] + (unsigned) (np * 16 * kStageK));
            }
            #pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                unsigned a0, a1, a2, a3;
                ldsm4(a0, a1, a2, a3, w_base + f.a[ks] + (unsigned) (mt * 16 * 128));
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int* d = g[mt][nt];
                    if (ks == 0) {
                        mma_s8_magic(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b[nt][0], b[nt][1]);
                    } else {
                        mma_s8_acc(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b[nt][0], b[nt][1]);
                    }
                }
            }
        }
    };

    float tok_scale[4][2], row_scale[MTiles][2];
    auto load_scales = [&](const XStage& s, const WStage& w) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                tok_scale[nt][j] = s.scale[wn * 32 + nt * 8 + 2 * lid + j];
            }
        }
        #pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            row_scale[mt][0] = w.scale[wm * Cfg::kWarpRows + mt * 16 + gid];
            row_scale[mt][1] = w.scale[wm * Cfg::kWarpRows + mt * 16 + gid + 8];
        }
    };

    float acc[MTiles][4][4];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

    auto update = [&](const int (&g)[MTiles][4][4]) {
        #pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float unit = row_scale[mt][e >> 1] * tok_scale[nt][e & 1];
                    acc[mt][nt][e] = fmaf(unit, __int_as_float(g[mt][nt][e]) - kFloatMagicF, acc[mt][nt][e]);
                }
            }
        }
    };

    const PrefillXStager<Tokens, kTallThreads> stager(tid, qx, gscale, K, tok0, live);
    load_w(0);
    decode_w(ws[0]);
    if (steps > 1) load_w(1);
    stager.issue(0, xs[0], tid);
    cp_commit();

    int g[MTiles][4][4];
    for (int step = 0; step < steps; ++step) {
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < steps) stager.issue(step + 1, xs[(step + 1) & 1], tid);
        cp_commit();
        const XStage& s = xs[step & 1];
        const WStage& w = ws[step & 1];
        auto advance_w = [&]() {
            if (step + 1 < steps) {
                decode_w(ws[(step + 1) & 1]);
                if (step + 2 < steps) load_w(step + 2);
            }
        };
        if (pong) {
            if (step > 0) update(g);
            advance_w();
            multiply(s, w, g);
            load_scales(s, w);
        } else {
            multiply(s, w, g);
            advance_w();
            load_scales(s, w);
            update(g);
        }
    }
    if (pong) update(g);
    cp_wait<0>();
    __syncthreads();
    store_tall_epilogue<Tokens, MTiles, EPI>(dm, r_base, acc, reinterpret_cast<float*>(gemm_smem),
                                             tok0, live, wm * Cfg::kWarpRows, wn * 32, tid);
}

template <int EPI>
__global__ void __launch_bounds__(kTallThreads, 1)
k_ptq1_0_prefill_tall(const DevCall dc, const uint8_t* __restrict__ qx, const float* __restrict__ gscale,
                      int K, int T, int wide, int narrow) {
    extern __shared__ __align__(128) uint8_t gemm_smem[];
    const int row_blocks = (int) gridDim.x / (wide + narrow);
    const int tile = (int) blockIdx.x;
    if (tile < row_blocks * wide) {
        prefill_tall_tile<128, EPI>(dc, qx, gscale, K, T,
                                    (tile / wide) * kTallRows, (tile % wide) * 128, gemm_smem);
    } else {
        const int rest = tile - row_blocks * wide;
        prefill_tall_tile<64, EPI>(dc, qx, gscale, K, T,
                                   (rest / narrow) * kTallRows, wide * 128 + (rest % narrow) * 64, gemm_smem);
    }
}

// 64 x 64 x 128 double-buffered small-T prefill GEMM (T <= 64 or non-128-multiple rows / unaligned outputs)
constexpr size_t prefill_small_smem_bytes() {
    return 2 * sizeof(PrefillXStage<64>) + sizeof(PrefillWStage<64>);
}

template <int EPI>
__global__ void __launch_bounds__(128, 3)
k_ptq1_0_prefill_small(const DevCall dc, const uint8_t* __restrict__ qx, const float* __restrict__ gscale,
                       int K, int T, int tok_tiles) {
    constexpr int kRows = 64, kTokens = 64, kThreads = 128;
    extern __shared__ __align__(128) uint8_t smem[];
    auto* xs = reinterpret_cast<PrefillXStage<kTokens>*>(smem);
    auto* ws = reinterpret_cast<PrefillWStage<kRows>*>(smem + 2 * sizeof(PrefillXStage<kTokens>));

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int wm   = warp & 1;
    const int wn   = warp >> 1;

    const int row0  = ((int) blockIdx.x / tok_tiles) * kRows;
    const int tok0  = ((int) blockIdx.x % tok_tiles) * kTokens;
    const int live  = min(kTokens, T - tok0);
    const int steps = K >> 7;

    // Resolve matrix for row0 (for general multi-matrix fallback, per-row resolution in load & epilogue)
    auto find_mat = [&](int g_row) -> int {
        int m = 0;
        if (dc.n > 1 && g_row >= dc.m[1].row_off) m = 1;
        if (dc.n > 2 && g_row >= dc.m[2].row_off) m = 2;
        return m;
    };

    const int my_row  = tid >> 1;   // 0..63
    const int my_half = tid & 1;
    const int g_my_row = row0 + my_row;
    const bool valid_row = g_my_row < dc.total_rows;
    const int my_mi = valid_row ? find_mat(g_my_row) : 0;
    const BlockPtq1_0* my_blks = valid_row
        ? (dc.m[my_mi].w + ((int64_t) g_my_row - dc.m[my_mi].row_off) * steps)
        : nullptr;

    auto load_w = [&](int step, uint32_t (&raw)[4]) {
        if (valid_row) load_ptq_half_raw(my_blks + step, my_half, raw);
        else { raw[0] = raw[1] = raw[2] = raw[3] = 0u; }
    };
    auto decode_w = [&](const uint32_t (&raw)[4]) {
        if (valid_row) {
            unpack_ptq_half_raw(raw, my_row, my_half, ws->words, ws->scale);
        } else if (my_half == 1) {
            ws->scale[my_row] = 0.0f;
        }
    };

    const PrefillXStager<kTokens, kThreads> stager(tid, qx, gscale, K, tok0, live);
    const PrefillFragOff f = prefill_frag_off(wm * 32 + (lane & 7) + (((lane >> 3) & 1) << 3),
                                              wn * 32 + (lane >> 4) * 8 + (lane & 7), lane);

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

    uint32_t raw[4] = {};
    load_w(0, raw);
    decode_w(raw);
    stager.issue(0, xs[0], tid);
    cp_commit();

    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            stager.issue(step + 1, xs[(step + 1) & 1], tid);
            load_w(step + 1, raw);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        const PrefillXStage<kTokens>& s = xs[step & 1];
        const unsigned x_base = su(s.x);
        const unsigned w_base = su(ws->words);
        int g[2][4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned b[4][2];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                      x_base + f.b[ks] + (unsigned) (np * 16 * kStageK));
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                unsigned a0, a1, a2, a3;
                ldsm4(a0, a1, a2, a3, w_base + f.a[ks] + (unsigned) (mt * 16 * 128));
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int* d = g[mt][nt];
                    if (ks == 0) {
                        mma_s8_magic(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b[nt][0], b[nt][1]);
                    } else {
                        mma_s8_acc(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b[nt][0], b[nt][1]);
                    }
                }
            }
        }
        float tok_sc[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                tok_sc[nt][j] = s.scale[wn * 32 + nt * 8 + 2 * lid + j];

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float top = ws->scale[wm * 32 + mt * 16 + gid];
            const float bot = ws->scale[wm * 32 + mt * 16 + gid + 8];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float unit = (e < 2 ? top : bot) * tok_sc[nt][e & 1];
                    acc[mt][nt][e] = fmaf(unit, __int_as_float(g[mt][nt][e]) - kFloatMagicF, acc[mt][nt][e]);
                }
            }
        }
        __syncthreads();
        if (step + 1 < steps) decode_w(raw);
    }
    cp_wait<0>();

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int g_r = row0 + wm * 32 + mt * 16 + gid + half * 8;
            if (g_r >= dc.total_rows) continue;
            const int mi = find_mat(g_r);
            const DevMatrix& dm = dc.m[mi];
            const int64_t r = (int64_t) g_r - dm.row_off;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int tok = wn * 32 + nt * 8 + 2 * lid + j;
                    if (tok >= live) continue;
                    const float v = acc[mt][nt][2 * half + j];
                    if constexpr (EPI == (int) Epilogue::AddBf16) {
                        __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(dm.y16) + (size_t) (tok0 + tok) * dm.ld_y + r;
                        *p = __float2bfloat16_rn(__bfloat162float(*p) + v);
                    } else {
                        dm.y[(size_t) (tok0 + tok) * dm.ld_y + r] = v;
                    }
                }
            }
        }
    }
}

int gpu_sm_count() {
    static std::atomic<int> sms_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 26;
    }
    const int cached = sms_cache[dev].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    int cnt = 26;
    if (cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || cnt <= 0) {
        (void) cudaGetLastError();
        cnt = 26;
    }
    sms_cache[dev].store(cnt, std::memory_order_release);
    return cnt;
}

template <int EPI>
bool ensure_prefill_tall_smem() {
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int s = state[dev].load(std::memory_order_acquire);
    if (s != 0) return s > 0;
    constexpr size_t kSmem = prefill_tall_smem_bytes();
    int optin = 0;
    const bool ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    (size_t) optin >= kSmem &&
                    cudaFuncSetAttribute(k_ptq1_0_prefill_tall<EPI>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    state[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

struct TallSplit { int wide, narrow; };

double tall_makespan(int64_t wide, int64_t narrow, int sms) {
    constexpr double kWideCost = 1.6;
    const int64_t waves = wide / sms, rest = wide % sms;
    const double early = (double) waves * kWideCost, late = early + kWideCost;
    if (narrow == 0) return rest > 0 ? late : early;
    int64_t i = 1, j = 1;
    for (;;) {
        const double at_early = early + (double) i;
        const double at_late  = rest > 0 ? (late + (double) j) : (at_early + 1.0);
        if (at_early <= at_late) {
            narrow -= sms - rest;
            ++i;
            if (narrow <= 0) return rest > 0 ? std::max(at_early, late) : at_early;
        } else {
            narrow -= rest;
            ++j;
            if (narrow <= 0) return at_late;
        }
    }
}

TallSplit choose_tall_split(int row_blocks, int tokens) {
    const int sms = gpu_sm_count();
    TallSplit best = {(tokens + 127) / 128, 0};
    double shortest = tall_makespan((int64_t) row_blocks * best.wide, 0, sms);
    for (int wide = 0; 128 * wide < tokens; ++wide) {
        const int narrow = (tokens - 128 * wide + 63) / 64;
        const double t = tall_makespan((int64_t) row_blocks * wide, (int64_t) row_blocks * narrow, sms);
        if (t < shortest) {
            shortest = t;
            best = {wide, narrow};
        }
    }
    return best;
}

template <int EPI>
void launch_prefill_epi(const DevCall& dc, const uint8_t* qx, const float* gscale, int K, int T, cudaStream_t s) {
    bool tall_ok = (T > 64) && ((dc.total_rows & 127) == 0);
    for (int i = 0; i < dc.n && tall_ok; ++i) {
        if ((dc.m[i].rows & 127) != 0) tall_ok = false;
        if constexpr (EPI == (int) Epilogue::AddBf16) {
            if ((dc.m[i].ld_y & 7) != 0 || ((uintptr_t) dc.m[i].y16 & 15) != 0) tall_ok = false;
        } else {
            if ((dc.m[i].ld_y & 3) != 0 || ((uintptr_t) dc.m[i].y & 15) != 0) tall_ok = false;
        }
    }
    if (tall_ok && ensure_prefill_tall_smem<EPI>()) {
        constexpr size_t kSmem = prefill_tall_smem_bytes();
        const int row_blocks = (int) (dc.total_rows / kTallRows);
        const TallSplit sp = choose_tall_split(row_blocks, T);
        const unsigned grid = (unsigned) (row_blocks * (sp.wide + sp.narrow));
        k_ptq1_0_prefill_tall<EPI><<<grid, kTallThreads, kSmem, s>>>(dc, qx, gscale, K, T, sp.wide, sp.narrow);
        return;
    }
    constexpr size_t kSmem = prefill_small_smem_bytes();
    const int tok_tiles = (T + 63) / 64;
    const int row_tiles = (int) ((dc.total_rows + 63) / 64);
    k_ptq1_0_prefill_small<EPI><<<(unsigned) (row_tiles * tok_tiles), 128, kSmem, s>>>(
        dc, qx, gscale, K, T, tok_tiles);
}

}  // namespace

void fwht_quantize_pt(const float* x, int T, int64_t K, const float* signs, bool gdn_v_perm,
                      void* pt_act, void* stream, int hd, int nk, int rep) {
    if (T <= 0 || K <= 0) return;
    const dim3 grid((unsigned) (K / kFwhtBlock), (unsigned) T);
    const dim3 block(256);
    const cudaStream_t s = (cudaStream_t) stream;
    if (T == 1) {
        launch_pdl(k_fwht_quantize_pt<true>, grid, block, 0, s, x, T, (int) K, signs, gdn_v_perm, hd, nk, rep, (uint8_t*) pt_act);
    } else {
        k_fwht_quantize_pt<false><<<grid, block, 0, s>>>(x, T, (int) K, signs, gdn_v_perm, hd, nk, rep, (uint8_t*) pt_act);
    }
}

void rms_norm_fwht_quantize_pt(const uint16_t* x_bf16, const float* norm_w, float eps,
                               int T, int64_t K, const float* signs,
                               void* pt_act, float* xn_out, void* stream) {
    if (T <= 0 || K <= 0) return;
    const bool whole_row = (T >= gpu_sm_count());
    const dim3 grid(whole_row ? 1u : (unsigned) (K / kFwhtBlock), (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    if (T == 1) {
        launch_pdl(k_rms_norm_fwht_quantize_pt<true>, grid, dim3(256), 0, s,
                   x_bf16, norm_w, eps, T, (int) K, signs, whole_row, (uint8_t*) pt_act, xn_out);
    } else {
        k_rms_norm_fwht_quantize_pt<false><<<grid, 256, 0, s>>>(
            x_bf16, norm_w, eps, T, (int) K, signs, whole_row, (uint8_t*) pt_act, xn_out);
    }
}

void attn_gate_fwht_quantize_pt(const float* ao, const float* q_full, int T, int n_head,
                                const float* signs, void* pt_act, void* stream, int head_dim) {
    if (T <= 0 || n_head <= 0 || head_dim <= 0) return;
    const int64_t K = (int64_t) n_head * head_dim;
    if ((K % kFwhtBlock) != 0 || (head_dim & 3) != 0) {
        basalt::log::error("basalt", "attn_gate_fwht_quantize_pt: invalid geometry (%d heads x %d)", n_head, head_dim);
        std::exit(1);
    }
    const dim3 grid((unsigned) (K / kFwhtBlock), (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 256) {
        if (T == 1) launch_pdl(k_attn_gate_fwht_quantize_pt<256, true>, grid, dim3(256), 0, s, ao, q_full, T, n_head, head_dim, signs, (uint8_t*) pt_act);
        else k_attn_gate_fwht_quantize_pt<256, false><<<grid, 256, 0, s>>>(ao, q_full, T, n_head, head_dim, signs, (uint8_t*) pt_act);
    } else if (head_dim == 128) {
        if (T == 1) launch_pdl(k_attn_gate_fwht_quantize_pt<128, true>, grid, dim3(256), 0, s, ao, q_full, T, n_head, head_dim, signs, (uint8_t*) pt_act);
        else k_attn_gate_fwht_quantize_pt<128, false><<<grid, 256, 0, s>>>(ao, q_full, T, n_head, head_dim, signs, (uint8_t*) pt_act);
    } else {
        if (T == 1) launch_pdl(k_attn_gate_fwht_quantize_pt<0, true>, grid, dim3(256), 0, s, ao, q_full, T, n_head, head_dim, signs, (uint8_t*) pt_act);
        else k_attn_gate_fwht_quantize_pt<0, false><<<grid, 256, 0, s>>>(ao, q_full, T, n_head, head_dim, signs, (uint8_t*) pt_act);
    }
}

void attn_gate_fwht_to_int8(const float* ao, const float* q_full, int T, int n_head,
                            const float* signs, void* int8_act, void* stream, int head_dim) {
    if (T <= 0 || n_head <= 0 || head_dim <= 0) return;
    const int64_t K = (int64_t) n_head * head_dim;
    if ((K % kFwhtBlock) != 0 || (head_dim & 3) != 0) {
        basalt::log::error("basalt", "attn_gate_fwht_to_int8: invalid geometry (%d heads x %d)", n_head, head_dim);
        std::exit(1);
    }
    uint32_t* qx = (uint32_t*) int8_act;
    float* gscale = reinterpret_cast<float*>((uint8_t*) int8_act + int8_scale_off(T, K));
    const dim3 grid((unsigned) (K / kFwhtBlock), (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 256) {
        k_g128_quant_attn_gate<256><<<grid, 256, 0, s>>>(ao, q_full, T, n_head, head_dim, signs, qx, gscale);
    } else if (head_dim == 128) {
        k_g128_quant_attn_gate<128><<<grid, 256, 0, s>>>(ao, q_full, T, n_head, head_dim, signs, qx, gscale);
    } else {
        k_g128_quant_attn_gate<0><<<grid, 256, 0, s>>>(ao, q_full, T, n_head, head_dim, signs, qx, gscale);
    }
}

void fwht_to_int8(const float* x, int T, int64_t K, const float* signs, bool gdn_v_perm,
                  void* int8_act, void* stream, int hd, int nk, int rep) {
    if (T <= 0 || K <= 0) return;
    uint32_t* qx = (uint32_t*) int8_act;
    float* gscale = reinterpret_cast<float*>((uint8_t*) int8_act + int8_scale_off(T, K));
    const dim3 grid((unsigned) (K / kFwhtBlock), (unsigned) T);
    k_g128_quant_plain<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, T, (int) K, signs, gdn_v_perm, hd, nk, rep, qx, gscale);
}

void rms_norm_fwht_to_int8(const uint16_t* x_bf16, const float* norm_w, float eps,
                           int T, int64_t K, const float* signs,
                           void* int8_act, float* xn_out, void* stream) {
    if (T <= 0 || K <= 0) return;
    uint32_t* qx = (uint32_t*) int8_act;
    float* gscale = reinterpret_cast<float*>((uint8_t*) int8_act + int8_scale_off(T, K));
    const bool whole_row = (T >= gpu_sm_count());
    const dim3 grid(whole_row ? 1u : (unsigned) (K / kFwhtBlock), (unsigned) T);
    k_g128_quant_rmsnorm<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x_bf16, norm_w, eps, T, (int) K, signs, whole_row, qx, gscale, xn_out);
}

void swiglu_fwht_to_int8(const float* gate, const float* up, int T, int64_t K,
                         const float* signs, void* int8_act, void* stream) {
    if (T <= 0 || K <= 0) return;
    uint32_t* qx = (uint32_t*) int8_act;
    float* gscale = reinterpret_cast<float*>((uint8_t*) int8_act + int8_scale_off(T, K));
    const dim3 grid((unsigned) (K / kFwhtBlock), (unsigned) T);
    k_g128_quant_swiglu<<<grid, 256, 0, (cudaStream_t) stream>>>(
        gate, up, T, (int) K, signs, qx, gscale);
}

void embed_rows(const void* embd_ptq1_0, const int32_t* tok, int T, int64_t K,
                const float* signs, float* out_f32, uint16_t* out_bf16, void* stream) {
    if (T <= 0 || K <= 0) return;
    const dim3 grid((unsigned) (K / kFwhtBlock), (unsigned) T);
    const dim3 block(256);
    k_ptq1_0_embed_rows<<<grid, block, 0, (cudaStream_t) stream>>>(
        (const BlockPtq1_0*) embd_ptq1_0, tok, T, (int) K, signs, out_f32, out_bf16);
}

void decode_gemm(const Call& c, const void* pt_act, int T, void* stream) {
    if (T <= 0 || c.n <= 0 || c.K <= 0) return;
    DevCall dc{};
    dc.n = c.n;
    dc.nblk = (int) (c.K / kBlockElems);
    if (c.epi == Epilogue::SwiGLU) {
        dc.total_rows = c.m[0].rows;
        for (int i = 0; i < 2; ++i) {
            dc.m[i] = {(const BlockPtq1_0*) c.m[i].w, c.m[i].rows, 0, c.m[i].y, c.m[i].y16, c.m[i].ld_y};
        }
        launch_decode_epi<(int) Epilogue::SwiGLU>(dc, (const uint8_t*) pt_act, T, (cudaStream_t) stream);
        return;
    }
    int64_t off = 0;
    for (int i = 0; i < c.n; ++i) {
        dc.m[i] = {(const BlockPtq1_0*) c.m[i].w, c.m[i].rows, off, c.m[i].y, c.m[i].y16, c.m[i].ld_y};
        // Align non-final matrix row slots to multiples of 2 so 2-row dp4a pairs never straddle matrices
        off += (i + 1 < c.n) ? ((c.m[i].rows + 1) & ~int64_t{1}) : c.m[i].rows;
    }
    dc.total_rows = off;
    if (c.epi == Epilogue::AddBf16) {
        launch_decode_epi<(int) Epilogue::AddBf16>(dc, (const uint8_t*) pt_act, T, (cudaStream_t) stream);
    } else {
        launch_decode_epi<(int) Epilogue::Store>(dc, (const uint8_t*) pt_act, T, (cudaStream_t) stream);
    }
}

void prefill_gemm_call(const Call& c, const void* x_rot_int8, int T, void* stream) {
    if (T <= 0 || c.n <= 0 || c.K <= 0) return;
    if (c.epi == Epilogue::SwiGLU) {
        basalt::log::error("basalt", "prefill_gemm_call: SwiGLU epilogue is not supported (use Store + swiglu_fwht_to_int8)");
        std::exit(1);
    }
    DevCall dc{};
    dc.n = c.n;
    dc.nblk = (int) (c.K / kBlockElems);
    int64_t off = 0;
    for (int i = 0; i < c.n; ++i) {
        dc.m[i] = {(const BlockPtq1_0*) c.m[i].w, c.m[i].rows, off, c.m[i].y, c.m[i].y16, c.m[i].ld_y};
        off += c.m[i].rows;
    }
    dc.total_rows = off;
    const uint8_t* qx = (const uint8_t*) x_rot_int8;
    const float* gscale = reinterpret_cast<const float*>(qx + int8_scale_off(T, c.K));
    if (c.epi == Epilogue::AddBf16) {
        launch_prefill_epi<(int) Epilogue::AddBf16>(dc, qx, gscale, (int) c.K, T, (cudaStream_t) stream);
    } else {
        launch_prefill_epi<(int) Epilogue::Store>(dc, qx, gscale, (int) c.K, T, (cudaStream_t) stream);
    }
}

void prefill_gemm_int8(const void* w_ptq1_0, int64_t rows, int64_t K,
                       const void* x_rot_int8, int T, float* y_f32, int64_t ld_y, void* stream) {
    Call c{};
    c.K = K;
    c.n = 1;
    c.epi = Epilogue::Store;
    c.m[0] = {w_ptq1_0, rows, y_f32, nullptr, ld_y};
    prefill_gemm_call(c, x_rot_int8, T, stream);
}

void copy_f32(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && ((uintptr_t) dst & 15) == 0 && ((uintptr_t) src & 15) == 0) {
        const int64_t n4 = n >> 2;
        const unsigned grid = (unsigned) ((n4 + 255) / 256);
        k_copy_f32<<<grid, 256, 0, (cudaStream_t) stream>>>(dst, src, n4);
        return;
    }
    cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
}

void finalize_mtp_logprobs(float* lp, int S, int stride, int32_t base_nv, int32_t tail_delta,
                           float* host_id_logp, void* stream) {
    if (S <= 0) return;
    const unsigned blocks = (unsigned) ((S + 31) / 32);
    k_finalize_mtp_logprobs<<<blocks, 32, 0, (cudaStream_t) stream>>>(
        lp, S, stride, base_nv, tail_delta, host_id_logp);
}

void warmup() {
    (void) gpu_sm_count();
    (void) ensure_prefill_tall_smem<(int) Epilogue::Store>();
    (void) ensure_prefill_tall_smem<(int) Epilogue::AddBf16>();
}
void shutdown() {}

}  // namespace basalt::kernels::ptq1_0
