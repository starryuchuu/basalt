// include/basalt/kernels/ptq1_0.hpp - PrismML PTQ1_0 ternary (1.75 bpw, g128) and signed Walsh-Hadamard (FWHT-1024)
// CUDA kernels for Blackwell (sm_120):
// - Fused RMSNorm / AttnGate / SwiGLU + sign + FWHT-1024 + Q8_1 (decode) / INT8 (prefill)
// - Decode GEMV/window-GEMM: 2-row activation-sharing coalesced dp4a (bitwise invariant across T)
// - Prefill GEMM: zero-scratch pipelined PTQ1_0 -> INT8 Tensor Core m16n8k32 MMA (exact ternary {-1,0,+1} & FP16 block scale)
// - Hadamard-latent PTQ1_0 embedding lookup
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::ptq1_0 {

constexpr int kTypeId = 143;          // GGML_TYPE_PTQ1_0
constexpr int kBlockElems = 128;      // QK_PTQ1_0
constexpr int kBlockBytes = 28;       // sizeof(block_ptq1_0): 24 qs + 2 qh + 2 fp16 d
constexpr int kFwhtBlock = 1024;      // prism.hadamard.block_size
constexpr int kMaxMatrices = 3;       // q+k+v or qkv+z in one launch
constexpr int kMaxDecodeRows = 16;    // max rows per decode call (looped for larger batches)

/// Bytes of a PTQ1_0 weight matrix [rows, cols] (cols % 128 == 0).
inline std::size_t weight_bytes(int64_t rows, int64_t cols) {
    return (std::size_t) rows * (std::size_t) (cols / kBlockElems) * kBlockBytes;
}

/// Bytes of planar-transposed Q8_1 activations for T rows of width K (K % 128 == 0).
/// Layout per row: 9 planes of (K / 128) * 16 bytes = K * 9 / 8 bytes.
inline std::size_t pt_act_bytes(int T, int64_t K) {
    return (std::size_t) T * (std::size_t) (K / kBlockElems) * 9 * 16;
}

/// Byte offset of per-128-group FP32 scales inside an INT8 prefill activation buffer [T, K].
inline std::size_t int8_scale_off(int T, int64_t K) {
    return ((std::size_t) T * (std::size_t) K + 255u) & ~(std::size_t) 255u;
}

/// Total bytes of a per-128-group INT8 prefill activation buffer for T rows of width K.
inline std::size_t int8_act_bytes(int T, int64_t K) {
    const std::size_t groups = (std::size_t) (K / kBlockElems);
    const std::size_t sc_bytes = ((std::size_t) T * groups * sizeof(float) + 255u) & ~(std::size_t) 255u;
    return int8_scale_off(T, K) + sc_bytes;
}

enum class Epilogue {
    Store,    // y[t * ld_y + r] = sum
    AddBf16,  // y16[t * ld_y + r] = bf16(float(y16[t * ld_y + r]) + sum)
    SwiGLU,   // 2 matrices (gate, up): m[0].y[t * ld_y + r] = silu(g) * u
};

struct Matrix {
    const void* w = nullptr;   // PTQ1_0 weights [rows, K]
    int64_t rows = 0;
    float* y = nullptr;        // Store / SwiGLU output [T, ld_y]
    uint16_t* y16 = nullptr;   // AddBf16 residual [T, ld_y]
    int64_t ld_y = 0;
};

struct Call {
    int64_t K = 0;
    Matrix m[kMaxMatrices];
    int n = 1;
    Epilogue epi = Epilogue::Store;
};

/// Forward signed FWHT-1024 + quantize to planar-transposed Q8_1 in one fused kernel (decode).
void fwht_quantize_pt(const float* x, int T, int64_t K, const float* signs, bool gdn_v_perm,
                      void* pt_act, void* stream, int hd = 128, int nk = 16, int rep = 3);

/// Fused RMSNorm (from BF16 residual) + pre-signs + FWHT-1024 + planar Q8_1 quantize (decode).
/// Optionally writes the FP32 RMSNorm'd rows to `xn_out` if non-null (needed by GDN gates / MTP hidden).
void rms_norm_fwht_quantize_pt(const uint16_t* x_bf16, const float* norm_w, float eps,
                               int T, int64_t K, const float* signs,
                               void* pt_act, float* xn_out, void* stream);

/// Forward signed FWHT-1024 + dynamic per-128-group INT8 quantization into `int8_act` (prefill).
void fwht_to_int8(const float* x, int T, int64_t K, const float* signs, bool gdn_v_perm,
                  void* int8_act, void* stream, int hd = 128, int nk = 16, int rep = 3);

/// Fused RMSNorm (from BF16 residual) + pre-signs + FWHT-1024 + per-128-group INT8 quantize (prefill).
/// Optionally writes the FP32 RMSNorm'd rows to `xn_out` if non-null.
void rms_norm_fwht_to_int8(const uint16_t* x_bf16, const float* norm_w, float eps,
                           int T, int64_t K, const float* signs,
                           void* int8_act, float* xn_out, void* stream);

/// Fused Attention Gate (ao * sigmoid(q_full_gate)) + pre-signs + FWHT-1024 + planar Q8_1 quantize (decode).
void attn_gate_fwht_quantize_pt(const float* ao, const float* q_full, int T, int n_head,
                                const float* signs, void* pt_act, void* stream, int head_dim = 256);

/// Fused Attention Gate (ao * sigmoid(q_full_gate)) + pre-signs + FWHT-1024 + per-128-group INT8 quantize (prefill).
void attn_gate_fwht_to_int8(const float* ao, const float* q_full, int T, int n_head,
                            const float* signs, void* int8_act, void* stream, int head_dim = 256);

/// Fused SwiGLU (silu(gate) * up) + pre-signs + FWHT-1024 + per-128-group INT8 quantize (prefill).
void swiglu_fwht_to_int8(const float* gate, const float* up, int T, int64_t K,
                         const float* signs, void* int8_act, void* stream);

/// Inverse-Hadamard PTQ1_0 embedding lookup: h = signs * H_1024(dequant(embd[tok])).
void embed_rows(const void* embd_ptq1_0, const int32_t* tok, int T, int64_t K,
                const float* signs, float* out_f32, uint16_t* out_bf16, void* stream);

/// Decode window GEMV / multi-row GEMM (T >= 1).
void decode_gemm(const Call& c, const void* pt_act, int T, void* stream);

/// Pipelined zero-scratch Prefill GEMM supporting 1..3 matrices and Store / AddBf16 epilogues.
void prefill_gemm_call(const Call& c, const void* x_rot_int8, int T, void* stream);

/// Single-matrix Store convenience wrapper over prefill_gemm_call.
void prefill_gemm_int8(const void* w_ptq1_0, int64_t rows, int64_t K,
                       const void* x_rot_int8, int T, float* y_f32, int64_t ld_y, void* stream);

/// Fast device-to-device FP32 copy kernel (avoids Copy-Engine bubbles inside CUDA graphs on WDDM).
void copy_f32(float* dst, const float* src, int64_t n, void* stream);

/// Remap tail special-token indices in row_logprobs output (`id >= base_nv -> id + tail_delta`)
/// and optionally write `(id, logp)` pairs to mapped host memory `host_id_logp` (`[S * 2]` floats).
void finalize_mtp_logprobs(float* lp, int S, int stride, int32_t base_nv, int32_t tail_delta,
                           float* host_id_logp, void* stream);

void warmup();
void shutdown();

}  // namespace basalt::kernels::ptq1_0
