// tests/kernels/ptq1_0_parity.cpp - GPU parity & microbenchmark for PTQ1_0 ternary + signed FWHT-1024 kernels.
#include "basalt/kernels/ptq1_0.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ptq = basalt::kernels::ptq1_0;

namespace {

struct BlockPtq1_0Host {
    uint8_t qs[24];
    uint8_t qh[2];
    uint16_t d;
};

float fp16_to_f32(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return __half2float(hh);
}

uint16_t f32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &hh, 2);
    return u;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

// Reference encoder matching ggml-quants.c quantize_row_ptq1_0_ref
void ref_pack_ptq1_0(const int8_t* trits, const float* scales, int64_t rows, int64_t K,
                     std::vector<BlockPtq1_0Host>& out) {
    const int64_t nblk = K / 128;
    out.resize((size_t) rows * nblk);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nblk; ++b) {
            BlockPtq1_0Host& blk = out[(size_t) r * nblk + b];
            const int8_t* src = trits + (r * K + b * 128);
            blk.d = f32_to_fp16(scales[r * nblk + b]);
            // Stage c=16: qs[0..15], 5 trits -> elems 0..79
            for (int m = 0; m < 16; ++m) {
                uint8_t q = 0;
                for (int n = 4; n >= 0; --n) {
                    q = (uint8_t) (q * 3 + (src[m + n * 16] + 1));
                }
                // Wait: match ggml-quants.c pow3 packing!
                // In ggml-quants.c: q = sum_{n=0}^{4} xi_n * 3^(4-n)? Let's pack via exact inverse of dequant!
                // dequant does: xi_n = ((uint16_t)(uint8_t)(byte * 3^n) * 3) >> 8.
                // Actually: ceil(q * 256 / 243) = ((uint16_t)q * 256 + 242) / 243 (exact ggml formula!)
                uint16_t acc = 0;
                for (int n = 0; n < 5; ++n) {
                    acc = (uint16_t) (acc * 3 + (src[m + n * 16] + 1));
                }
                blk.qs[m] = (uint8_t) (((uint32_t) acc * 256u + 242u) / 243u);
            }
            // Stage c=8: qs[16..23], 5 trits -> elems 80..119
            for (int m = 0; m < 8; ++m) {
                uint16_t acc = 0;
                for (int n = 0; n < 5; ++n) {
                    acc = (uint16_t) (acc * 3 + (src[80 + m + n * 8] + 1));
                }
                blk.qs[16 + m] = (uint8_t) (((uint32_t) acc * 256u + 242u) / 243u);
            }
            // qh[0..1]: 4 trits -> elems 120..127
            for (int h = 0; h < 2; ++h) {
                uint16_t acc = 0;
                for (int n = 0; n < 4; ++n) {
                    acc = (uint16_t) (acc * 3 + (src[120 + h + n * 2] + 1));
                }
                blk.qh[h] = (uint8_t) (((uint32_t) acc * 256u + 80u) / 81u);
            }
        }
    }
}

void ref_dequant_row(const BlockPtq1_0Host* row, int64_t K, float* out) {
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const int64_t nb = K / 128;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(row[b].d);
        float* y = out + b * 128;
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 16; ++m) {
                uint8_t q = (uint8_t) (row[b].qs[m] * pow3[n]);
                int xi = ((int) q * 3) >> 8;
                *y++ = (float) (xi - 1) * d;
            }
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 8; ++m) {
                uint8_t q = (uint8_t) (row[b].qs[16 + m] * pow3[n]);
                int xi = ((int) q * 3) >> 8;
                *y++ = (float) (xi - 1) * d;
            }
        for (int n = 0; n < 4; ++n)
            for (int h = 0; h < 2; ++h) {
                uint8_t q = (uint8_t) (row[b].qh[h] * pow3[n]);
                int xi = ((int) q * 3) >> 8;
                *y++ = (float) (xi - 1) * d;
            }
    }
}

void ref_fwht_1024(float* x, int K) {
    const float scale = 1.0f / 32.0f;
    for (int b = 0; b < K; b += 1024) {
        for (int i = 0; i < 1024; ++i) x[b + i] *= scale;
        for (int h = 1; h < 1024; h <<= 1) {
            for (int i = 0; i < 1024; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    float u = x[b + i + j];
                    float v = x[b + i + j + h];
                    x[b + i + j] = u + v;
                    x[b + i + j + h] = u - v;
                }
            }
        }
    }
}

void ref_gdn_v_perm(const float* src, float* dst, int hd, int nk, int rep) {
    for (int k = 0; k < nk; ++k)
        for (int r = 0; r < rep; ++r)
            for (int d = 0; d < hd; ++d)
                dst[d + hd * (r + rep * k)] = src[d + hd * (k + nk * r)];
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-18);
}

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        fprintf(stderr, "No CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    ptq::warmup();

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> trit_dist(-1, 1);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.01f, 0.2f);

    // 1. Test PTQ1_0 encode/dequant + FWHT + GDN perm + Decode GEMV (T=1, 4, 5, 16) + SwiGLU + AddBf16 + Prefill + Embed
    const int64_t K = 6144;
    const int64_t N = 512;
    const int T = 13;

    std::vector<int8_t> trits((size_t) N * K), trits2((size_t) N * K);
    std::vector<float> scales((size_t) N * (K / 128)), scales2((size_t) N * (K / 128));
    for (auto& v : trits) v = (int8_t) trit_dist(rng);
    for (auto& v : trits2) v = (int8_t) trit_dist(rng);
    for (auto& v : scales) v = scale_dist(rng);
    for (auto& v : scales2) v = scale_dist(rng);

    std::vector<BlockPtq1_0Host> w1, w2;
    ref_pack_ptq1_0(trits.data(), scales.data(), N, K, w1);
    ref_pack_ptq1_0(trits2.data(), scales2.data(), N, K, w2);

    // Verify our packer matches dequantize_row_ptq1_0 exactly
    std::vector<float> w1_f32((size_t) N * K), w2_f32((size_t) N * K);
    for (int64_t r = 0; r < N; ++r) {
        ref_dequant_row(w1.data() + r * (K / 128), K, w1_f32.data() + r * K);
        ref_dequant_row(w2.data() + r * (K / 128), K, w2_f32.data() + r * K);
    }
    for (int64_t i = 0; i < N * K; ++i) {
        float expected = (float) trits[i] * fp16_to_f32(f32_to_fp16(scales[i / 128]));
        if (std::fabs(w1_f32[i] - expected) > 1e-6f) {
            fprintf(stderr, "FAIL: packer mismatch at %lld: got %f expected %f\n", (long long) i, w1_f32[i], expected);
            return 1;
        }
    }
    printf("[PASS] PTQ1_0 packer/dequantizer exact match\n");

    std::vector<float> signs(K);
    for (int64_t i = 0; i < K; ++i) signs[i] = sign_dist(rng) ? 1.0f : -1.0f;

    std::vector<float> x((size_t) T * K);
    for (auto& v : x) v = norm_dist(rng);

    // Reference forward: GDN V-perm -> signs -> FWHT -> matmul
    std::vector<float> x_rot((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        ref_gdn_v_perm(x.data() + t * K, x_rot.data() + t * K, 128, 16, 3);
        for (int64_t k = 0; k < K; ++k) x_rot[t * K + k] *= signs[k];
        ref_fwht_1024(x_rot.data() + t * K, (int) K);
    }
    std::vector<float> y1_ref((size_t) T * N, 0.0f), y2_ref((size_t) T * N, 0.0f), swiglu_ref((size_t) T * N, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int64_t r = 0; r < N; ++r) {
            double s1 = 0, s2 = 0;
            for (int64_t k = 0; k < K; ++k) {
                s1 += (double) w1_f32[r * K + k] * x_rot[t * K + k];
                s2 += (double) w2_f32[r * K + k] * x_rot[t * K + k];
            }
            y1_ref[t * N + r] = (float) s1;
            y2_ref[t * N + r] = (float) s2;
            float g = (float) s1;
            swiglu_ref[t * N + r] = (g / (1.0f + std::exp(-g))) * (float) s2;
        }
    }

    // Upload to GPU
    void *d_w1 = nullptr, *d_w2 = nullptr, *d_pt = nullptr, *d_xint8 = nullptr;
    float *d_x = nullptr, *d_signs = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    uint16_t *d_res16 = nullptr;
    CK(cudaMalloc(&d_w1, ptq::weight_bytes(N, K)));
    CK(cudaMalloc(&d_w2, ptq::weight_bytes(N, K)));
    CK(cudaMalloc(&d_x, x.size() * 4));
    CK(cudaMalloc(&d_signs, signs.size() * 4));
    CK(cudaMalloc(&d_pt, ptq::pt_act_bytes(T, K)));
    CK(cudaMalloc(&d_xint8, ptq::int8_act_bytes(T, K)));
    CK(cudaMalloc(&d_y1, y1_ref.size() * 4));
    CK(cudaMalloc(&d_y2, y2_ref.size() * 4));
    CK(cudaMalloc(&d_res16, y1_ref.size() * 2));

    CK(cudaMemcpy(d_w1, w1.data(), ptq::weight_bytes(N, K), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w2, w2.data(), ptq::weight_bytes(N, K), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_signs, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice));

    // Test fwht_to_int8 + pipelined Prefill MMA (T=13 -> small 64x64, plus T=130 -> tall 128x128/64 + AddBf16 + Multi-output)
    ptq::fwht_to_int8(d_x, T, K, d_signs, true, d_xint8, nullptr);
    ptq::prefill_gemm_int8(d_w1, N, K, d_xint8, T, d_y1, N, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y1_pre(y1_ref.size());
    CK(cudaMemcpy(y1_pre.data(), d_y1, y1_pre.size() * 4, cudaMemcpyDeviceToHost));
    double cos_pre = cosine_sim(y1_ref, y1_pre);
    printf("[CHECK] Prefill small (T=%d, g128 INT8 MMA) cosine_sim = %.7f\n", T, cos_pre);
    if (cos_pre < 0.999) return 1;

    // Test tall prefill (T=130, 2-matrix Store + AddBf16 residual)
    {
        const int TT = 130;
        std::vector<float> xt((size_t) TT * K);
        for (int t = 0; t < TT; ++t)
            std::memcpy(xt.data() + (size_t) t * K, x.data() + (size_t) (t % T) * K, K * 4);
        float *d_xt = nullptr, *d_yt1 = nullptr, *d_yt2 = nullptr;
        void* d_xt8 = nullptr;
        uint16_t* d_rt16 = nullptr;
        CK(cudaMalloc(&d_xt, xt.size() * 4));
        CK(cudaMalloc(&d_xt8, ptq::int8_act_bytes(TT, K)));
        CK(cudaMalloc(&d_yt1, (size_t) TT * N * 4));
        CK(cudaMalloc(&d_yt2, (size_t) TT * N * 4));
        CK(cudaMalloc(&d_rt16, (size_t) TT * N * 2));
        CK(cudaMemcpy(d_xt, xt.data(), xt.size() * 4, cudaMemcpyHostToDevice));

        ptq::fwht_to_int8(d_xt, TT, K, d_signs, true, d_xt8, nullptr);
        ptq::Call cp{};
        cp.K = K; cp.n = 2; cp.epi = ptq::Epilogue::Store;
        cp.m[0] = {d_w1, N, d_yt1, nullptr, N};
        cp.m[1] = {d_w2, N, d_yt2, nullptr, N};
        ptq::prefill_gemm_call(cp, d_xt8, TT, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> yt1((size_t) TT * N), yt2((size_t) TT * N);
        CK(cudaMemcpy(yt1.data(), d_yt1, yt1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yt2.data(), d_yt2, yt2.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> r1((size_t) TT * N), r2((size_t) TT * N);
        for (int t = 0; t < TT; ++t) {
            std::memcpy(r1.data() + (size_t) t * N, y1_ref.data() + (size_t) (t % T) * N, N * 4);
            std::memcpy(r2.data() + (size_t) t * N, y2_ref.data() + (size_t) (t % T) * N, N * 4);
        }
        double c1 = cosine_sim(r1, yt1), c2 = cosine_sim(r2, yt2);
        printf("[CHECK] Prefill TALL (T=%d, 2-matrix Store) cosine_sim = %.7f, %.7f\n", TT, c1, c2);
        if (c1 < 0.999 || c2 < 0.999) return 1;

        std::vector<uint16_t> res0((size_t) TT * N);
        std::vector<float> res_exp((size_t) TT * N);
        for (size_t i = 0; i < res0.size(); ++i) {
            res0[i] = f32_to_bf16((float) ((int) (i % 17) - 8) * 0.25f);
            res_exp[i] = bf16_to_f32(res0[i]) + r1[i];
        }
        CK(cudaMemcpy(d_rt16, res0.data(), res0.size() * 2, cudaMemcpyHostToDevice));
        ptq::Call ca{};
        ca.K = K; ca.n = 1; ca.epi = ptq::Epilogue::AddBf16;
        ca.m[0] = {d_w1, N, nullptr, d_rt16, N};
        ptq::prefill_gemm_call(ca, d_xt8, TT, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> res_out16((size_t) TT * N);
        CK(cudaMemcpy(res_out16.data(), d_rt16, res_out16.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> res_out((size_t) TT * N);
        for (size_t i = 0; i < res_out.size(); ++i) res_out[i] = bf16_to_f32(res_out16[i]);
        double ca_sim = cosine_sim(res_exp, res_out);
        printf("[CHECK] Prefill TALL (T=%d, AddBf16 residual) cosine_sim = %.7f\n", TT, ca_sim);
        if (ca_sim < 0.999) return 1;

        cudaFree(d_xt); cudaFree(d_xt8); cudaFree(d_yt1); cudaFree(d_yt2); cudaFree(d_rt16);
    }

    // Test Decode fused multi-matrix (2 matrices) Store
    ptq::fwht_quantize_pt(d_x, T, K, d_signs, true, d_pt, nullptr);
    ptq::Call c{};
    c.K = K;
    c.n = 2;
    c.epi = ptq::Epilogue::Store;
    c.m[0] = {d_w1, N, d_y1, nullptr, N};
    c.m[1] = {d_w2, N, d_y2, nullptr, N};
    ptq::decode_gemm(c, d_pt, T, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y1_dec(y1_ref.size()), y2_dec(y2_ref.size());
    CK(cudaMemcpy(y1_dec.data(), d_y1, y1_dec.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y2_dec.data(), d_y2, y2_dec.size() * 4, cudaMemcpyDeviceToHost));
    double cos_d1 = cosine_sim(y1_ref, y1_dec), cos_d2 = cosine_sim(y2_ref, y2_dec);
    printf("[CHECK] Decode GEMM (T=%d, 2-matrix Store) cosine_sim = %.7f, %.7f\n", T, cos_d1, cos_d2);
    if (cos_d1 < 0.999 || cos_d2 < 0.999) return 1;

    // Check batch invariance: T=1 == T=4 == T=13 bitwise (tiled dp4a for all T)
    std::vector<float> y1_t1(N), y1_t4((size_t) 4 * N);
    ptq::Call c1 = c;
    c1.n = 1;
    ptq::decode_gemm(c1, d_pt, 1, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y1_t1.data(), d_y1, N * 4, cudaMemcpyDeviceToHost));
    ptq::decode_gemm(c1, d_pt, 4, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y1_t4.data(), d_y1, 4 * N * 4, cudaMemcpyDeviceToHost));
    for (int64_t r = 0; r < N; ++r) {
        if (y1_t1[r] != y1_t4[r] || y1_t1[r] != y1_dec[r]) {
            fprintf(stderr, "FAIL: dp4a batch invariance broken at row %lld: T=1 %.8f vs T=4 %.8f vs T=%d %.8f\n",
                    (long long) r, y1_t1[r], y1_t4[r], T, y1_dec[r]);
            return 1;
        }
    }
    printf("[PASS] Decode batch invariance (T=1 == T=4 == T=%d bitwise)\n", T);

    // Check multi-matrix odd-row decode_gemm alignment (rows = 19, 23)
    {
        const int64_t r0 = 19, r1 = 23;
        ptq::Call co{};
        co.K = K;
        co.n = 2;
        co.epi = ptq::Epilogue::Store;
        co.m[0] = {d_w1, r0, d_y1, nullptr, r0};
        co.m[1] = {d_w2, r1, d_y2, nullptr, r1};
        ptq::decode_gemm(co, d_pt, 4, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> o1((size_t) 4 * r0), o2((size_t) 4 * r1);
        CK(cudaMemcpy(o1.data(), d_y1, o1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o2.data(), d_y2, o2.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < 4; ++t) {
            for (int64_t r = 0; r < r0; ++r) {
                if (o1[(size_t) t * r0 + r] != y1_dec[(size_t) t * N + r]) {
                    fprintf(stderr, "FAIL: odd-row multi-matrix m[0] mismatch at t=%d r=%lld\n", t, (long long) r);
                    return 1;
                }
            }
            for (int64_t r = 0; r < r1; ++r) {
                if (o2[(size_t) t * r1 + r] != y2_dec[(size_t) t * N + r]) {
                    fprintf(stderr, "FAIL: odd-row multi-matrix m[1] mismatch at t=%d r=%lld\n", t, (long long) r);
                    return 1;
                }
            }
        }
        printf("[PASS] Multi-matrix odd-row decode_gemm (19 + 23 rows exact match)\n");
    }

    // Test SwiGLU epilogue
    ptq::Call cs{};
    cs.K = K;
    cs.n = 2;
    cs.epi = ptq::Epilogue::SwiGLU;
    cs.m[0] = {d_w1, N, d_y1, nullptr, N};
    cs.m[1] = {d_w2, N, nullptr, nullptr, N};
    ptq::decode_gemm(cs, d_pt, T, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> sw_got(swiglu_ref.size());
    CK(cudaMemcpy(sw_got.data(), d_y1, sw_got.size() * 4, cudaMemcpyDeviceToHost));
    double cos_sw = cosine_sim(swiglu_ref, sw_got);
    printf("[CHECK] Decode SwiGLU epilogue cosine_sim = %.7f\n", cos_sw);
    if (cos_sw < 0.999) return 1;

    // Test AddBf16 epilogue
    std::vector<uint16_t> res_init(y1_ref.size());
    std::vector<float> res_ref(y1_ref.size());
    for (size_t i = 0; i < y1_ref.size(); ++i) {
        float base = norm_dist(rng);
        res_init[i] = f32_to_bf16(base);
        res_ref[i] = bf16_to_f32(res_init[i]) + y1_ref[i];
    }
    CK(cudaMemcpy(d_res16, res_init.data(), res_init.size() * 2, cudaMemcpyHostToDevice));
    ptq::Call ca{};
    ca.K = K;
    ca.n = 1;
    ca.epi = ptq::Epilogue::AddBf16;
    ca.m[0] = {d_w1, N, nullptr, d_res16, N};
    ptq::decode_gemm(ca, d_pt, T, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> res_got16(y1_ref.size());
    CK(cudaMemcpy(res_got16.data(), d_res16, res_got16.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> res_got(y1_ref.size());
    for (size_t i = 0; i < res_got.size(); ++i) res_got[i] = bf16_to_f32(res_got16[i]);
    double cos_add = cosine_sim(res_ref, res_got);
    printf("[CHECK] Decode AddBf16 epilogue cosine_sim = %.7f\n", cos_add);
    if (cos_add < 0.999) return 1;

    // Test Inverse-Hadamard PTQ1_0 embedding lookup (both FP32 and coalesced BF16 outputs)
    std::vector<int32_t> toks = {0, 17, 511, 3};
    int32_t* d_tok = nullptr;
    float* d_emb_out = nullptr;
    uint16_t* d_emb_bf16 = nullptr;
    CK(cudaMalloc(&d_tok, toks.size() * 4));
    CK(cudaMalloc(&d_emb_out, toks.size() * K * 4));
    CK(cudaMalloc(&d_emb_bf16, toks.size() * K * 2));
    CK(cudaMemcpy(d_tok, toks.data(), toks.size() * 4, cudaMemcpyHostToDevice));
    ptq::embed_rows(d_w1, d_tok, (int) toks.size(), K, d_signs, d_emb_out, d_emb_bf16, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> emb_got(toks.size() * K);
    std::vector<uint16_t> emb_bf16_got(toks.size() * K);
    CK(cudaMemcpy(emb_got.data(), d_emb_out, emb_got.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(emb_bf16_got.data(), d_emb_bf16, emb_bf16_got.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> emb_ref(toks.size() * K);
    for (size_t t = 0; t < toks.size(); ++t) {
        std::memcpy(emb_ref.data() + t * K, w1_f32.data() + toks[t] * K, K * 4);
        ref_fwht_1024(emb_ref.data() + t * K, (int) K);
        for (int64_t k = 0; k < K; ++k) emb_ref[t * K + k] *= signs[k];
    }
    double cos_emb = cosine_sim(emb_ref, emb_got);
    for (size_t i = 0; i < emb_got.size(); ++i) {
        if (emb_bf16_got[i] != f32_to_bf16(emb_got[i])) {
            fprintf(stderr, "FAIL: embed_rows BF16 output mismatch at %zu\n", i);
            return 1;
        }
    }
    printf("[PASS] Embed inverse-FWHT F32+BF16 cosine_sim = %.7f\n", cos_emb);
    if (cos_emb < 0.99999) return 1;
    cudaFree(d_tok); cudaFree(d_emb_out); cudaFree(d_emb_bf16);

    // Test fused RMSNorm + FWHT (decode pt_act & prefill int8_act)
    {
        const int TN = 4;
        const float eps = 1e-6f;
        std::vector<uint16_t> x16((size_t) TN * K);
        std::vector<float> nw(K), xn_ref((size_t) TN * K);
        for (auto& v : x16) v = f32_to_bf16(norm_dist(rng));
        for (auto& v : nw) v = 0.5f + scale_dist(rng) * 5.0f;
        for (int t = 0; t < TN; ++t) {
            double ss = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                float xf = bf16_to_f32(x16[(size_t) t * K + k]);
                ss += (double) xf * xf;
            }
            float inv = 1.0f / std::sqrt((float) (ss / (double) K) + eps);
            for (int64_t k = 0; k < K; ++k)
                xn_ref[(size_t) t * K + k] = bf16_to_f32(x16[(size_t) t * K + k]) * inv * nw[k];
        }
        uint16_t* d_x16 = nullptr;
        float *d_nw = nullptr, *d_xn_got = nullptr, *d_xn_ref = nullptr;
        void *d_pt_ref = nullptr, *d_i8_ref = nullptr;
        CK(cudaMalloc(&d_x16, x16.size() * 2));
        CK(cudaMalloc(&d_nw, nw.size() * 4));
        CK(cudaMalloc(&d_xn_got, xn_ref.size() * 4));
        CK(cudaMalloc(&d_xn_ref, xn_ref.size() * 4));
        CK(cudaMalloc(&d_pt_ref, ptq::pt_act_bytes(TN, K)));
        CK(cudaMalloc(&d_i8_ref, ptq::int8_act_bytes(TN, K)));
        CK(cudaMemcpy(d_x16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xn_ref, xn_ref.data(), xn_ref.size() * 4, cudaMemcpyHostToDevice));

        // Decode fused RMSNorm+FWHT (also exercises T=1 PDL path)
        ptq::rms_norm_fwht_quantize_pt(d_x16, d_nw, eps, 1, K, d_signs, d_pt, d_xn_got, nullptr);
        ptq::rms_norm_fwht_quantize_pt(d_x16, d_nw, eps, TN, K, d_signs, d_pt, d_xn_got, nullptr);
        ptq::fwht_quantize_pt(d_xn_ref, TN, K, d_signs, false, d_pt_ref, nullptr);
        ptq::Call cr{}; cr.K = K; cr.n = 1; cr.epi = ptq::Epilogue::Store;
        cr.m[0] = {d_w1, N, d_y1, nullptr, N};
        ptq::decode_gemm(cr, d_pt, TN, nullptr);
        cr.m[0] = {d_w1, N, d_y2, nullptr, N};
        ptq::decode_gemm(cr, d_pt_ref, TN, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> xn_got(xn_ref.size()), yg1((size_t) TN * N), yg2((size_t) TN * N);
        CK(cudaMemcpy(xn_got.data(), d_xn_got, xn_got.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yg1.data(), d_y1, yg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yg2.data(), d_y2, yg2.size() * 4, cudaMemcpyDeviceToHost));
        double c_xn = cosine_sim(xn_ref, xn_got), c_pt = cosine_sim(yg2, yg1);
        if (c_xn < 0.999999 || c_pt < 0.9999) {
            fprintf(stderr, "FAIL: rms_norm_fwht_quantize_pt mismatch: xn=%.7f gemm=%.7f\n", c_xn, c_pt);
            return 1;
        }

        // Prefill fused RMSNorm+FWHT
        ptq::rms_norm_fwht_to_int8(d_x16, d_nw, eps, TN, K, d_signs, d_xint8, d_xn_got, nullptr);
        ptq::fwht_to_int8(d_xn_ref, TN, K, d_signs, false, d_i8_ref, nullptr);
        ptq::prefill_gemm_int8(d_w1, N, K, d_xint8, TN, d_y1, N, nullptr);
        ptq::prefill_gemm_int8(d_w1, N, K, d_i8_ref, TN, d_y2, N, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(yg1.data(), d_y1, yg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yg2.data(), d_y2, yg2.size() * 4, cudaMemcpyDeviceToHost));
        double c_i8 = cosine_sim(yg2, yg1);
        if (c_i8 < 0.9999) {
            fprintf(stderr, "FAIL: rms_norm_fwht_to_int8 mismatch: gemm=%.7f\n", c_i8);
            return 1;
        }
        printf("[PASS] Fused RMSNorm+FWHT (decode=%.7f, prefill=%.7f, xn=%.7f)\n", c_pt, c_i8, c_xn);
        cudaFree(d_x16); cudaFree(d_nw); cudaFree(d_xn_got); cudaFree(d_xn_ref); cudaFree(d_pt_ref); cudaFree(d_i8_ref);
    }

    // Test fused SwiGLU + FWHT-to-INT8 (prefill)
    {
        const int TS = 4;
        std::vector<float> hg((size_t) TS * K), hu((size_t) TS * K), href((size_t) TS * K);
        for (size_t i = 0; i < hg.size(); ++i) {
            hg[i] = norm_dist(rng);
            hu[i] = norm_dist(rng);
            href[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
        }
        float *d_hg = nullptr, *d_hu = nullptr, *d_href = nullptr;
        void* d_i8_ref = nullptr;
        CK(cudaMalloc(&d_hg, hg.size() * 4));
        CK(cudaMalloc(&d_hu, hu.size() * 4));
        CK(cudaMalloc(&d_href, href.size() * 4));
        CK(cudaMalloc(&d_i8_ref, ptq::int8_act_bytes(TS, K)));
        CK(cudaMemcpy(d_hg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hu, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_href, href.data(), href.size() * 4, cudaMemcpyHostToDevice));
        ptq::swiglu_fwht_to_int8(d_hg, d_hu, TS, K, d_signs, d_xint8, nullptr);
        ptq::fwht_to_int8(d_href, TS, K, d_signs, false, d_i8_ref, nullptr);
        ptq::prefill_gemm_int8(d_w1, N, K, d_xint8, TS, d_y1, N, nullptr);
        ptq::prefill_gemm_int8(d_w1, N, K, d_i8_ref, TS, d_y2, N, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg1((size_t) TS * N), yg2((size_t) TS * N);
        CK(cudaMemcpy(yg1.data(), d_y1, yg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yg2.data(), d_y2, yg2.size() * 4, cudaMemcpyDeviceToHost));
        double c_sg = cosine_sim(yg2, yg1);
        if (c_sg < 0.99999) {
            fprintf(stderr, "FAIL: swiglu_fwht_to_int8 mismatch: %.7f\n", c_sg);
            return 1;
        }
        printf("[PASS] Fused SwiGLU+FWHT-to-INT8 cosine_sim = %.7f\n", c_sg);
        cudaFree(d_hg); cudaFree(d_hu); cudaFree(d_href); cudaFree(d_i8_ref);
    }

    // Test fused AttnGate + FWHT (decode & prefill) across head_dim = 256, 128, and runtime 64
    for (int hd : {256, 128, 64}) {
        const int TA = 4;
        const int n_head = (int) (K / hd);
        std::vector<float> ao((size_t) TA * K), qfull((size_t) TA * 2 * K), ag_ref((size_t) TA * K);
        for (auto& v : ao) v = norm_dist(rng);
        for (auto& v : qfull) v = norm_dist(rng);
        for (int t = 0; t < TA; ++t) {
            for (int h = 0; h < n_head; ++h) {
                for (int d = 0; d < hd; ++d) {
                    float a = ao[(size_t) t * K + h * hd + d];
                    float g = qfull[(size_t) t * 2 * K + (2 * h + 1) * hd + d];
                    ag_ref[(size_t) t * K + h * hd + d] = a / (1.0f + std::exp(-g));
                }
            }
        }
        float *d_ao = nullptr, *d_qf = nullptr, *d_ag = nullptr;
        void *d_pt_ref = nullptr, *d_i8_ref = nullptr;
        CK(cudaMalloc(&d_ao, ao.size() * 4));
        CK(cudaMalloc(&d_qf, qfull.size() * 4));
        CK(cudaMalloc(&d_ag, ag_ref.size() * 4));
        CK(cudaMalloc(&d_pt_ref, ptq::pt_act_bytes(TA, K)));
        CK(cudaMalloc(&d_i8_ref, ptq::int8_act_bytes(TA, K)));
        CK(cudaMemcpy(d_ao, ao.data(), ao.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qf, qfull.data(), qfull.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ag, ag_ref.data(), ag_ref.size() * 4, cudaMemcpyHostToDevice));

        ptq::attn_gate_fwht_quantize_pt(d_ao, d_qf, 1, n_head, d_signs, d_pt, nullptr, hd);
        ptq::attn_gate_fwht_quantize_pt(d_ao, d_qf, TA, n_head, d_signs, d_pt, nullptr, hd);
        ptq::fwht_quantize_pt(d_ag, TA, K, d_signs, false, d_pt_ref, nullptr);
        ptq::Call ca_g{}; ca_g.K = K; ca_g.n = 1; ca_g.epi = ptq::Epilogue::Store;
        ca_g.m[0] = {d_w1, N, d_y1, nullptr, N};
        ptq::decode_gemm(ca_g, d_pt, TA, nullptr);
        ca_g.m[0] = {d_w1, N, d_y2, nullptr, N};
        ptq::decode_gemm(ca_g, d_pt_ref, TA, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg1((size_t) TA * N), yg2((size_t) TA * N);
        CK(cudaMemcpy(yg1.data(), d_y1, yg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yg2.data(), d_y2, yg2.size() * 4, cudaMemcpyDeviceToHost));
        double c_dec = cosine_sim(yg2, yg1);

        ptq::attn_gate_fwht_to_int8(d_ao, d_qf, TA, n_head, d_signs, d_xint8, nullptr, hd);
        ptq::fwht_to_int8(d_ag, TA, K, d_signs, false, d_i8_ref, nullptr);
        ptq::prefill_gemm_int8(d_w1, N, K, d_xint8, TA, d_y1, N, nullptr);
        ptq::prefill_gemm_int8(d_w1, N, K, d_i8_ref, TA, d_y2, N, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(yg1.data(), d_y1, yg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yg2.data(), d_y2, yg2.size() * 4, cudaMemcpyDeviceToHost));
        double c_pre = cosine_sim(yg2, yg1);
        if (c_dec < 0.99999 || c_pre < 0.99999) {
            fprintf(stderr, "FAIL: attn_gate_fwht (hd=%d) mismatch: dec=%.7f pre=%.7f\n", hd, c_dec, c_pre);
            return 1;
        }
        printf("[PASS] Fused AttnGate+FWHT (head_dim=%d: decode=%.7f, prefill=%.7f)\n", hd, c_dec, c_pre);
        cudaFree(d_ao); cudaFree(d_qf); cudaFree(d_ag); cudaFree(d_pt_ref); cudaFree(d_i8_ref);
    }

    // Test finalize_mtp_logprobs (tail special-token ID remap + zero-DMA mapped host mirror)
    {
        constexpr int S = 3, stride = 12;
        constexpr int32_t base_nv = 65536, tail_delta = 247808 - 65536;
        std::vector<float> h_in(S * stride, 0.0f);
        const int32_t in_ids[S] = {42, 65536 + 238, 65535};
        const int32_t exp_ids[S] = {42, 248046, 65535};
        const float exp_lps[S] = {-0.05f, -0.12f, -0.88f};
        for (int s = 0; s < S; ++s) {
            std::memcpy(&h_in[s * stride + 2], &in_ids[s], sizeof(int32_t));
            h_in[s * stride + 3] = exp_lps[s];
        }
        float* d_lp = nullptr;
        float* h_mapped = nullptr;
        float* d_mapped = nullptr;
        CK(cudaMalloc(&d_lp, h_in.size() * 4));
        CK(cudaHostAlloc(&h_mapped, S * 2 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));
        CK(cudaMemcpy(d_lp, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
        ptq::finalize_mtp_logprobs(d_lp, S, stride, base_nv, tail_delta, d_mapped, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> h_out(S * stride);
        CK(cudaMemcpy(h_out.data(), d_lp, h_out.size() * 4, cudaMemcpyDeviceToHost));
        for (int s = 0; s < S; ++s) {
            int32_t d_id = 0, m_id = 0;
            std::memcpy(&d_id, &h_out[s * stride + 2], sizeof(int32_t));
            std::memcpy(&m_id, &h_mapped[2 * s], sizeof(int32_t));
            if (d_id != exp_ids[s] || m_id != exp_ids[s] || h_mapped[2 * s + 1] != exp_lps[s]) {
                fprintf(stderr, "FAIL: finalize_mtp_logprobs row %d: dev_id=%d mapped_id=%d exp=%d lp=%.4f\n",
                        s, d_id, m_id, exp_ids[s], h_mapped[2 * s + 1]);
                return 1;
            }
        }
        printf("[PASS] finalize_mtp_logprobs (tail ID remap + mapped host mirror)\n");
        cudaFree(d_lp); cudaFreeHost(h_mapped);
    }

    // 2. Microbenchmark real Qwen3.8-27B FFN Down shape (5120 x 17408) on RTX 5060 Laptop!
    const int64_t BM_N = 5120, BM_K = 17408;
    void *d_bw = nullptr, *d_bpt = nullptr, *d_bxint8 = nullptr;
    float *d_bx = nullptr, *d_by = nullptr;
    CK(cudaMalloc(&d_bw, ptq::weight_bytes(BM_N, BM_K)));
    CK(cudaMemset(d_bw, 0x55, ptq::weight_bytes(BM_N, BM_K)));
    CK(cudaMalloc(&d_bpt, ptq::pt_act_bytes(16, BM_K)));
    CK(cudaMemset(d_bpt, 0, ptq::pt_act_bytes(16, BM_K)));
    CK(cudaMalloc(&d_bx, (size_t) 512 * BM_K * 4));
    CK(cudaMemset(d_bx, 0, (size_t) 512 * BM_K * 4));
    CK(cudaMalloc(&d_by, (size_t) 512 * BM_N * 4));
    CK(cudaMalloc(&d_bxint8, ptq::int8_act_bytes(512, BM_K)));
    CK(cudaMemset(d_bxint8, 0, ptq::int8_act_bytes(512, BM_K)));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    // Decode T=1, 4, 5, 6, 8, 12, 16 bandwidth & scaling (2-row tiled dp4a for all T)
    ptq::Call bc{};
    bc.K = BM_K; bc.n = 1; bc.epi = ptq::Epilogue::Store;
    bc.m[0] = {d_bw, BM_N, d_by, nullptr, BM_N};
    float ms_d1 = 0;
    for (int bt : {1, 4, 5, 6, 8, 12, 16}) {
        for (int i = 0; i < 10; ++i) ptq::decode_gemm(bc, d_bpt, bt, nullptr);
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < 100; ++i) ptq::decode_gemm(bc, d_bpt, bt, nullptr);
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (bt == 1) {
            ms_d1 = ms;
            double gbps = (double) ptq::weight_bytes(BM_N, BM_K) * 100.0 / (ms * 1e6);
            printf("[BENCH] Decode T=1 (5120x17408, 19.5MB): %.3f ms -> %.1f GB/s\n", ms / 100.0, gbps);
        } else {
            printf("[BENCH] Decode T=%d (5120x17408): %.3f ms (%.2fx of T=1)\n", bt, ms / 100.0, ms / ms_d1);
        }
    }

    // Compare prefill_small (g128 INT8 Tensor Core) at wide verify widths T=8, 12, 16 vs dp4a
    for (int bt : {8, 12, 16}) {
        for (int i = 0; i < 10; ++i) ptq::prefill_gemm_int8(d_bw, BM_N, BM_K, d_bxint8, bt, d_by, BM_N, nullptr);
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < 100; ++i) ptq::prefill_gemm_int8(d_bw, BM_N, BM_K, d_bxint8, bt, d_by, BM_N, nullptr);
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        printf("[BENCH] Prefill-Small g128 MMA T=%d (5120x17408): %.3f ms (%.2fx of T=1)\n", bt, ms / 100.0, ms / ms_d1);
    }

    // Prefill T=512 zero-scratch fused INT8 Tensor Core TFLOPS
    for (int i = 0; i < 3; ++i) {
        ptq::fwht_to_int8(d_bx, 512, BM_K, nullptr, false, d_bxint8, nullptr);
        ptq::prefill_gemm_int8(d_bw, BM_N, BM_K, d_bxint8, 512, d_by, BM_N, nullptr);
    }
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < 20; ++i) {
        ptq::prefill_gemm_int8(d_bw, BM_N, BM_K, d_bxint8, 512, d_by, BM_N, nullptr);
    }
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms_p = 0;
    CK(cudaEventElapsedTime(&ms_p, ev0, ev1));
    double tflops = (2.0 * 512.0 * BM_N * BM_K * 20.0) / (ms_p * 1e9);
    printf("[BENCH] Prefill INT8 MMA T=512 (5120x17408): %.3f ms -> %.1f effective TFLOPS\n", ms_p / 20.0, tflops);

    CK(cudaEventRecord(ev0));
    for (int i = 0; i < 20; ++i) {
        ptq::fwht_to_int8(d_bx, 512, BM_K, nullptr, false, d_bxint8, nullptr);
    }
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms_fwht = 0;
    CK(cudaEventElapsedTime(&ms_fwht, ev0, ev1));
    printf("[BENCH] FWHT-to-INT8 T=512 (K=17408): %.3f ms\n", ms_fwht / 20.0);

    ptq::shutdown();
    printf("ALL PTQ1_0 PARITY CHECKS PASSED!\n");
    return 0;
}
