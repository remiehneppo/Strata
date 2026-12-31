// engine/bench/gfx906_mi50_bench.cu - Microbenchmark & FP64 parity suite for MI50 (gfx906) Strata optimizations.
// Safe to run with ~1.0 GiB free VRAM (does not allocate full model weights).

#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/mi50_w4s8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/gemm.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if defined(STRATA_ROCBLAS_AVAILABLE)
#include <rocblas/rocblas.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

namespace {

void hck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t(h & 0x8000u) << 16);
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) { float f; std::memcpy(&f, &s, 4); return f; }
        e = 1;
        while ((m & 0x400u) == 0) { m <<= 1; --e; }
        m &= 0x3FFu;
    } else if (e == 31) {
        const uint32_t bits = s | 0x7F800000u | (m << 13);
        float f; std::memcpy(&f, &bits, 4); return f;
    }
    const uint32_t bits = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
};

ErrStats compare_vecs(const std::vector<float>& got, const std::vector<double>& ref) {
    double max_abs = 0.0, num = 0.0, den = 0.0, dot = 0.0, ng = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = double(got[i]), r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) return {INFINITY, INFINITY, 0.0};
        const double d = std::abs(g - r);
        if (d > max_abs) max_abs = d;
        num += d * d;
        den += r * r;
        dot += g * r;
        ng += g * g;
    }
    ErrStats st;
    st.max_abs = max_abs;
    st.rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    st.cosine = (den > 0.0 && ng > 0.0) ? (dot / (std::sqrt(den) * std::sqrt(ng))) : 1.0;
    return st;
}

template <typename Fn>
float time_ms(Fn&& fn, int warmup, int iters, hipStream_t stream = nullptr) {
    for (int i = 0; i < warmup; ++i) fn();
    hck(hipDeviceSynchronize(), "warmup sync");
    hipEvent_t e0{}, e1{};
    hck(hipEventCreate(&e0), "e0");
    hck(hipEventCreate(&e1), "e1");
    hck(hipEventRecord(e0, stream), "rec0");
    for (int i = 0; i < iters; ++i) fn();
    hck(hipEventRecord(e1, stream), "rec1");
    hck(hipEventSynchronize(e1), "sync1");
    float ms = 0.0f;
    hck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    hck(hipEventDestroy(e0), "d0");
    hck(hipEventDestroy(e1), "d1");
    return ms / float(iters);
}

void get_scale_min_k4_host(int j, const uint8_t* q, int& sc, int& mn) {
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_q4k_host(const std::vector<block_q4_K>& w, int n_out, int n_in, std::vector<double>& out) {
    const int n_sb = n_in / 256;
    out.assign(size_t(n_out) * n_in, 0.0);
    for (int r = 0; r < n_out; ++r) {
        for (int sb = 0; sb < n_sb; ++sb) {
            const block_q4_K& b = w[size_t(r) * n_sb + sb];
            const double d = f16_bits_to_f32(b.data.data.d);
            const double dmin = f16_bits_to_f32(b.data.data.dmin);
            for (int ib = 0; ib < 8; ++ib) {
                int sc = 0, mn = 0;
                get_scale_min_k4_host(ib, b.scales, sc, mn);
                const uint8_t* qs = b.qs + (ib >> 1) * 32;
                const bool hi = (ib & 1) != 0;
                for (int k = 0; k < 32; ++k) {
                    const int q = hi ? (qs[k] >> 4) : (qs[k] & 0x0F);
                    out[size_t(r) * n_in + sb * 256 + ib * 32 + k] = d * sc * q - dmin * mn;
                }
            }
        }
    }
}

void dequant_iq3s_host(const std::vector<block_iq3_s>& w, int n_out, int n_in, std::vector<double>& out) {
    const int n_sb = n_in / 256;
    out.assign(size_t(n_out) * n_in, 0.0);
    for (int r = 0; r < n_out; ++r) {
        for (int sb = 0; sb < n_sb; ++sb) {
            const block_iq3_s& b = w[size_t(r) * n_sb + sb];
            const double d = f16_bits_to_f32(b.d);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (b.scales[ib >> 1] >> ((ib & 1) ? 4 : 0)) & 0x0F;
                const double ds = d * double(1 + 2 * ls);
                const int qh = b.qh[ib];
                for (int l = 0; l < 8; ++l) {
                    const uint32_t gw = iq3s_grid[b.qs[ib * 8 + l] | (((qh >> l) & 1) << 8)];
                    const int sg = b.signs[ib * 4 + (l >> 1)];
                    for (int j = 0; j < 4; ++j) {
                        const int mag = int((gw >> (8 * j)) & 0xFFu);
                        const int neg = (sg >> ((l & 1) * 4 + j)) & 1;
                        const int q = neg ? -mag : mag;
                        out[size_t(r) * n_in + sb * 256 + ib * 32 + l * 4 + j] = ds * double(q);
                    }
                }
            }
        }
    }
}

void dequant_q4_0_host(const std::vector<block_q4_0>& w, int n_out, int n_in, std::vector<double>& out) {
    const int nb = n_in / 32;
    out.assign(size_t(n_out) * n_in, 0.0);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            const block_q4_0& blk = w[size_t(r) * nb + b];
            const double d = f16_bits_to_f32(blk.d);
            for (int k = 0; k < 16; ++k) {
                out[size_t(r) * n_in + b * 32 + k] = d * double(int(blk.qs[k] & 0x0F) - 8);
                out[size_t(r) * n_in + b * 32 + 16 + k] = d * double(int(blk.qs[k] >> 4) - 8);
            }
        }
    }
}

void dequant_q4_1_host(const std::vector<block_q4_1>& w, int n_out, int n_in, std::vector<double>& out) {
    const int nb = n_in / 32;
    out.assign(size_t(n_out) * n_in, 0.0);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            const block_q4_1& blk = w[size_t(r) * nb + b];
            const double d = f16_bits_to_f32(blk.data.data.d);
            const double m = f16_bits_to_f32(blk.data.data.m);
            for (int k = 0; k < 16; ++k) {
                out[size_t(r) * n_in + b * 32 + k] = d * double(blk.qs[k] & 0x0F) + m;
                out[size_t(r) * n_in + b * 32 + 16 + k] = d * double(blk.qs[k] >> 4) + m;
            }
        }
    }
}

static int g_failures = 0;
#define CHECK_BENCH(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

void check_gemm(hipblasStatus_t status, const char* name) {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "hipblasGemmEx %s failed (status %d)\n", name, int(status));
        std::exit(1);
    }
}

int bench_hc_bf16() {
    setenv("STRATA_MI50_HC_BF16", "1", 1);
    strata::prefill::Gemm gemm;
    std::string error;
    if (!gemm.init(nullptr, 0, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    hipblasHandle_t h;
    check_gemm(hipblasCreate(&h), "create");
    std::mt19937 rng(906);
    for (int n : {320, 10240}) {
        const int k = n == 320 ? 10240 : 320;
        uint16_t *w, *x;
        float *y, *ref;
        auto fill = [&](uint16_t** p, size_t count) {
            std::vector<uint16_t> data(count);
            for (auto& v : data) {
                // Finite BF16 with a wide exponent range, including values beyond FP16.
                v = (rng() & 0x807f) | ((111 + rng() % 37) << 7);
            }
            hck(hipMalloc(p, count * 2), "hc input");
            hck(hipMemcpy(*p, data.data(), count * 2, hipMemcpyHostToDevice), "hc upload");
        };
        fill(&w, n * k);
        fill(&x, 4096 * k);
        const size_t capacity = size_t(4096) * n + 64;
        hck(hipMalloc(&ref, capacity * 4), "hc ref");
        hck(hipMalloc(&y, capacity * 4), "hc output");
        for (int t : {511, 512, 1024, 1535, 1536, 2044, 2047, 2048, 4093, 4096}) {
            const size_t size = size_t(t) * n + 64;
            hck(hipMemset(ref, 0x5a, size * 4), "hc sentinel");
            hck(hipMemset(y, 0x5a, size * 4), "hc sentinel");
            const float one = 1, zero = 0;
            const float base = time_ms([&] {
                check_gemm(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, t, k, &one, w, HIP_R_16BF, k,
                                        x, HIP_R_16BF, k, &zero, ref, HIP_R_32F, n, HIPBLAS_COMPUTE_32F,
                                        HIPBLAS_GEMM_DEFAULT), "hc reference");
            }, 2, 10);
            const float test = time_ms([&] { gemm.bf16(x, w, y, t, n, k); }, 2, 10);
            hck(hipGetLastError(), "hc launch");
            std::vector<float> a(size), b(size);
            hck(hipMemcpy(a.data(), ref, size * 4, hipMemcpyDeviceToHost), "hc reference");
            hck(hipMemcpy(b.data(), y, size * 4, hipMemcpyDeviceToHost), "hc result");
            const bool same = !std::memcmp(a.data(), b.data(), size * 4) &&
                              std::all_of(b.begin(), b.end(), [](float v) { return std::isfinite(v); });
            CHECK_BENCH(same, "hc BF16 t=%d n=%d k=%d", t, n, k);
            std::printf("T=%d N=%d K=%d rocBLAS=%.4f engine=%.4f ms %s\n", t, n, k, base, test,
                        same ? "bitwise" : "DIFFERS");
        }
        hck(hipFree(w), "hc W"); hck(hipFree(x), "hc X");
        hck(hipFree(y), "hc Y"); hck(hipFree(ref), "hc ref");
    }
    check_gemm(hipblasDestroy(h), "destroy");
    return g_failures ? 1 : 0;
}

void bench_rocblas_matrix(hipblasHandle_t h) {
    std::printf("\n=== [1] rocBLAS GEMM Precision Matrix (flash_next dense: T=512, N=6144, K=2560) ===\n");
    const int T = 512, N = 6144, K = 2560;
    const double flops = 2.0 * double(T) * double(N) * double(K);
    const float alpha = 1.0f, beta = 0.0f;
    const int32_t ialpha = 1, ibeta = 0;
    const __half halpha = __float2half(1.0f), hbeta = __float2half(0.0f);

    uint16_t *d_w16 = nullptr, *d_x16 = nullptr, *d_y16 = nullptr;
    int8_t *d_wi8 = nullptr, *d_xi8 = nullptr;
    float* d_yf32 = nullptr;
    int32_t* d_yi32 = nullptr;
    hck(hipMalloc(&d_w16, size_t(N) * K * 2), "w16");
    hck(hipMalloc(&d_x16, size_t(T) * K * 2), "x16");
    hck(hipMalloc(&d_y16, size_t(T) * N * 2), "y16");
    hck(hipMalloc(&d_wi8, size_t(N) * K), "wi8");
    hck(hipMalloc(&d_xi8, size_t(T) * K), "xi8");
    hck(hipMalloc(&d_yf32, size_t(T) * N * 4), "yf32");
    hck(hipMalloc(&d_yi32, size_t(T) * N * 4), "yi32");
    hck(hipMemset(d_w16, 0x3C, size_t(N) * K * 2), "mw16");
    hck(hipMemset(d_x16, 0x3C, size_t(T) * K * 2), "mx16");
    hck(hipMemset(d_wi8, 1, size_t(N) * K), "mwi8");
    hck(hipMemset(d_xi8, 1, size_t(T) * K), "mxi8");

    float ms_bf16 = time_ms([&] {
        check_gemm(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha,
                             d_w16, HIP_R_16BF, K, d_x16, HIP_R_16BF, K, &beta,
                             d_yf32, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "BF16/FP32");
    }, 3, 10);
    std::printf("  BF16->FP32 (Type_BB/BS fallback): %7.3f ms  (%5.2f TFLOPS)\n", ms_bf16, flops / (ms_bf16 * 1e9));

    float ms_hs = time_ms([&] {
        check_gemm(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha,
                             d_w16, HIP_R_16F, K, d_x16, HIP_R_16F, K, &beta,
                             d_yf32, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "FP16/FP32");
    }, 3, 10);
    std::printf("  FP16->FP32 (Type_HS_HPA .co):     %7.3f ms  (%5.2f TFLOPS)  [%.2fx vs BF16]\n",
                ms_hs, flops / (ms_hs * 1e9), ms_bf16 / ms_hs);

    float ms_hh = time_ms([&] {
        check_gemm(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha,
                             d_w16, HIP_R_16F, K, d_x16, HIP_R_16F, K, &beta,
                             d_y16, HIP_R_16F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "FP16/FP16 (FP32 accumulate)");
    }, 3, 10);
    std::printf("  FP16->FP16 (Type_HH_HPA .co):     %7.3f ms  (%5.2f TFLOPS)  [%.2fx vs BF16]\n",
                ms_hh, flops / (ms_hh * 1e9), ms_bf16 / ms_hh);

    float ms_hh16 = time_ms([&] {
        check_gemm(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &halpha,
                             d_w16, HIP_R_16F, K, d_x16, HIP_R_16F, K, &hbeta,
                             d_y16, HIP_R_16F, N, HIPBLAS_COMPUTE_16F, HIPBLAS_GEMM_DEFAULT), "FP16/FP16");
    }, 3, 10);
    std::printf("  FP16->FP16 (Type_HH .co):         %7.3f ms  (%5.2f TFLOPS)  [%.2fx vs BF16]\n",
                ms_hh16, flops / (ms_hh16 * 1e9), ms_bf16 / ms_hh16);

    float ms_i8 = time_ms([&] {
        check_gemm(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &ialpha,
                             d_wi8, HIP_R_8I, K, d_xi8, HIP_R_8I, K, &ibeta,
                             d_yi32, HIP_R_32I, N, HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT), "INT8/INT32");
    }, 3, 10);
    std::printf("  INT8->INT32 (Type_4xi8I_HPA .co): %7.3f ms  (%5.2f TOPS)    [%.2fx vs BF16]\n",
                ms_i8, flops / (ms_i8 * 1e9), ms_bf16 / ms_i8);

    hck(hipFree(d_w16), "fw16"); hck(hipFree(d_x16), "fx16"); hck(hipFree(d_y16), "fy16");
    hck(hipFree(d_wi8), "fwi8"); hck(hipFree(d_xi8), "fxi8");
    hck(hipFree(d_yf32), "fyf32"); hck(hipFree(d_yi32), "fyi32");
}

void bench_q8_0_dense(hipStream_t st) {
    std::printf("\n=== [2] Dense Q8_0 Decode GEMV (GGUF vs in-place planar) ===\n");
    // The 6144-wide projection needs the in-place registry contract.
    if (!std::getenv("STRATA_Q8_INPLACE")) setenv("STRATA_Q8_INPLACE", "1", 0);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const struct { int n_out, n_in; } shapes[] = { {6144, 2560}, {2560, 6144}, {10240, 2560} };

    for (auto sh : shapes) {
        const int n_out = sh.n_out, n_in = sh.n_in, nb = n_in / 32;
        if (!strata::kernels::native_q8_0_packed_eligible(n_in, n_out)) {
            std::printf("  SKIP %dx%d: ineligible packed shape (check STRATA_Q8_INPLACE)\n", n_out, n_in);
            continue;
        }
        std::vector<block_q8_0> hw(size_t(n_out) * nb);
        for (size_t i = 0; i < hw.size(); ++i) {
            hw[i].d = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
            for (int k = 0; k < 32; ++k) hw[i].qs[k] = int8_t(std::clamp(int(std::lrint(dist(rng) * 100.0f)), -127, 127));
        }
        constexpr int cols = STRATA_VERIFY_MAX_T;
        std::vector<float> hx(cols * n_in);
        for (auto& v : hx) v = dist(rng);

        void *d_gguf = nullptr, *d_plan = nullptr, *d_xq8 = nullptr;
        float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        const size_t wbytes = hw.size() * sizeof(block_q8_0);
        hck(hipMalloc(&d_gguf, wbytes), "q8_g");
        hck(hipMalloc(&d_plan, wbytes), "q8_p");
        hck(hipMalloc(&d_x, hx.size() * 4), "q8_x");
        hck(hipMalloc(&d_xq8, size_t(cols) * nb * 36), "q8_xq");
        hck(hipMalloc(&d_y0, size_t(cols) * n_out * 4), "q8_y0");
        hck(hipMalloc(&d_y1, size_t(cols) * n_out * 4), "q8_y1");
        hck(hipMemcpy(d_gguf, hw.data(), wbytes, hipMemcpyHostToDevice), "cp_g");
        hck(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "cp_x");

        std::vector<uint8_t> hplan(wbytes);
        strata::kernels::native_q8_0_pack_host(hw.data(), hplan.data(), n_in, n_out);
        hck(hipMemcpy(d_plan, hplan.data(), wbytes, hipMemcpyHostToDevice), "cp_p");
        strata::kernels::native_q8_0_packed_register(d_plan, d_plan, n_in, n_out);

        for (int nc = 1; nc <= cols; ++nc) {
            strata::kernels::native_quantize_q8_1(d_x, d_xq8, n_in, nc, st);
            float ms_gguf = time_ms([&] { strata::kernels::native_q8_0_mmvq(d_gguf, d_xq8, d_y0, n_in, n_out, nc, st); }, 5, 40, st);
            float ms_plan = time_ms([&] { strata::kernels::native_q8_0_mmvq(d_plan, d_xq8, d_y1, n_in, n_out, nc, st); }, 5, 40, st);

            std::vector<float> y0(size_t(nc) * n_out), y1(size_t(nc) * n_out);
            hck(hipMemcpy(y0.data(), d_y0, y0.size() * 4, hipMemcpyDeviceToHost), "y0");
            hck(hipMemcpy(y1.data(), d_y1, y1.size() * 4, hipMemcpyDeviceToHost), "y1");
            // Packing and grouping verify columns must both preserve greedy bits.
            const ErrStats err = compare_vecs(y1, std::vector<double>(y0.begin(), y0.end()));
            const double max_diff = err.max_abs;
            CHECK_BENCH(std::isfinite(max_diff) && std::memcmp(y0.data(), y1.data(), y1.size() * sizeof(float)) == 0,
                        "Q8 GGUF/packed mismatch %dx%d nc=%d max_diff=%.3e", n_out, n_in, nc, max_diff);
            for (int j = 0; j < nc; ++j) {
                strata::kernels::native_q8_0_mmvq(d_plan, static_cast<uint8_t*>(d_xq8) + size_t(j) * nb * 36,
                                                  d_y0 + size_t(j) * n_out, n_in, n_out, 1, st);
            }
            hck(hipStreamSynchronize(st), "Q8 greedy");
            hck(hipMemcpy(y0.data(), d_y0, y0.size() * 4, hipMemcpyDeviceToHost), "Q8 greedy read");
            CHECK_BENCH(std::memcmp(y0.data(), y1.data(), y1.size() * sizeof(float)) == 0,
                        "Q8 packed greedy/verify mismatch %dx%d nc=%d", n_out, n_in, nc);
            const double bw_g = double(wbytes) / (ms_gguf * 1e6);
            const double bw_p = double(wbytes) / (ms_plan * 1e6);
            std::printf("  %5dx%-4d nc=%d: GGUF %.3f ms (%.0f GB/s) -> Planar %.3f ms (%.0f GB/s) [%.2fx, max_diff=%.2e]\n",
                        n_out, n_in, nc, ms_gguf, bw_g, ms_plan, bw_p, ms_gguf / ms_plan, max_diff);
        }
        strata::kernels::native_q8_0_packed_unregister(d_plan);
        hck(hipFree(d_gguf), "fg"); hck(hipFree(d_plan), "fp");
        hck(hipFree(d_x), "fx"); hck(hipFree(d_xq8), "fxq");
        hck(hipFree(d_y0), "fy0"); hck(hipFree(d_y1), "fy1");
    }
}

void bench_w4s8_moe() {
    std::printf("\n=== [3] MI50 W4S8 (v_dot8_i32_i4) vs Gemm::native (flash_next 2560x640) ===\n");
    using namespace strata::kernels::mi50_w4s8;
    const int N = 640, K = 2560, nb = K / 32, n_sb = K / 256;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Prepare random Q4_K weights
    std::vector<block_q4_K> hq4k(size_t(N) * n_sb);
    for (auto& b : hq4k) {
        b.data.data.d = f32_to_f16_bits(0.02f + 0.01f * std::abs(dist(rng)));
        b.data.data.dmin = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
        for (int i = 0; i < 12; ++i) b.scales[i] = uint8_t(rng() & 0x3F);
        for (int i = 0; i < 128; ++i) b.qs[i] = uint8_t(rng() & 0xFF);
    }
    std::vector<double> w_q4k_ref;
    dequant_q4k_host(hq4k, N, K, w_q4k_ref);

    const char* mode = std::getenv("STRATA_MI50_W4S8");
    if (mode && std::strcmp(mode, "auto") == 0) {
        CHECK_BENCH(use_shape(12, 256, N, K, 0.0f) &&
                    !use_shape(12, 64, N, K, 0.0f) && !use_shape(12, 1024, N, K, 0.0f) &&
                    !use_shape(21, 256, N, K, 0.0f) && !use_shape(12, 256, N, K, 1.0f) &&
                    !use_shape(12, 256, 6144, K, 0.0f), "W4S8 automatic dispatch");
    }

    // Prepare random IQ3_S weights
    std::vector<block_iq3_s> hiq3s(size_t(N) * n_sb);
    for (auto& b : hiq3s) {
        b.d = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
        for (int i = 0; i < 64; ++i) b.qs[i] = uint8_t(rng() & 0xFF);
        for (int i = 0; i < 8; ++i) b.qh[i] = uint8_t(rng() & 0xFF);
        for (int i = 0; i < 32; ++i) b.signs[i] = uint8_t(rng() & 0xFF);
        for (int i = 0; i < 4; ++i) b.scales[i] = uint8_t(rng() & 0xFF);
    }
    std::vector<double> w_iq3s_ref;
    dequant_iq3s_host(hiq3s, N, K, w_iq3s_ref);

    const int max_T = 1024;
    std::vector<float> hx(size_t(max_T) * K);
    std::vector<uint16_t> hx16(size_t(max_T) * K);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = dist(rng);
        hx16[i] = f32_to_f16_bits(hx[i]);
    }

    // Device buffers
    void *d_q4k = nullptr, *d_iq3s = nullptr, *d_q4_0 = nullptr, *d_q4_1 = nullptr;
    uint32_t *d_qs_q4k = nullptr, *d_qs_iq3s = nullptr, *d_qs_q4_0 = nullptr, *d_qs_q4_1 = nullptr;
    float *d_meta_q4k = nullptr, *d_meta_iq3s = nullptr, *d_meta_q4_0 = nullptr, *d_meta_q4_1 = nullptr;
    uint16_t* d_x16 = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    Q4x2Block* d_xq = nullptr;
    void* d_scr = nullptr;
    const int64_t scr_elems = 16ll << 20;

    // Prepare random Q4_0 and Q4_1 weights (including small-scale d = 2e-5f sub-blocks to test float2 meta precision)
    std::vector<block_q4_0> hq4_0(size_t(N) * nb);
    std::vector<block_q4_1> hq4_1(size_t(N) * nb);
    for (size_t i = 0; i < hq4_0.size(); ++i) {
        const float d0 = (i % 64 == 0) ? 2.0e-5f : (0.02f + 0.01f * std::abs(dist(rng)));
        const uint16_t d0_bits = (i % 64 == 0) ? __half_as_ushort(__float2half_rn(d0)) : f32_to_f16_bits(d0);
        hq4_0[i].d = d0_bits;
        hq4_1[i].data.data.d = d0_bits;
        hq4_1[i].data.data.m = f32_to_f16_bits(-0.005f * std::abs(dist(rng)));
        for (int k = 0; k < 16; ++k) {
            hq4_0[i].qs[k] = uint8_t(rng() & 0xFF);
            hq4_1[i].qs[k] = uint8_t(rng() & 0xFF);
        }
    }
    std::vector<double> w_q4_0_ref, w_q4_1_ref;
    dequant_q4_0_host(hq4_0, N, K, w_q4_0_ref);
    dequant_q4_1_host(hq4_1, N, K, w_q4_1_ref);

    hck(hipMalloc(&d_q4k, hq4k.size() * sizeof(block_q4_K)), "q4k");
    hck(hipMalloc(&d_iq3s, hiq3s.size() * sizeof(block_iq3_s)), "iq3s");
    hck(hipMalloc(&d_q4_0, hq4_0.size() * sizeof(block_q4_0)), "q4_0");
    hck(hipMalloc(&d_q4_1, hq4_1.size() * sizeof(block_q4_1)), "q4_1");
    hck(hipMalloc(&d_qs_q4k, size_t(N) * nb * 16), "qs_q4k");
    hck(hipMalloc(&d_meta_q4k, size_t(N) * nb * sizeof(float2)), "meta_q4k");
    hck(hipMalloc(&d_qs_iq3s, size_t(N) * nb * 16), "qs_iq3s");
    hck(hipMalloc(&d_meta_iq3s, size_t(N) * nb * sizeof(float2)), "meta_iq3s");
    hck(hipMalloc(&d_qs_q4_0, size_t(N) * nb * 16), "qs_q4_0");
    hck(hipMalloc(&d_meta_q4_0, size_t(N) * nb * sizeof(float2)), "meta_q4_0");
    hck(hipMalloc(&d_qs_q4_1, size_t(N) * nb * 16), "qs_q4_1");
    hck(hipMalloc(&d_meta_q4_1, size_t(N) * nb * sizeof(float2)), "meta_q4_1");
    hck(hipMalloc(&d_x, hx.size() * 4), "wx");
    hck(hipMalloc(&d_x16, hx16.size() * 2), "wx16");
    hck(hipMalloc(&d_xq, size_t(max_T) * nb * sizeof(Q4x2Block)), "wxq");
    hck(hipMalloc(&d_y, size_t(max_T) * N * 4), "wy");
    hck(hipMalloc(&d_scr, size_t(scr_elems) * 2), "wscr");

    hck(hipMemcpy(d_q4k, hq4k.data(), hq4k.size() * sizeof(block_q4_K), hipMemcpyHostToDevice), "cpq4k");
    hck(hipMemcpy(d_iq3s, hiq3s.data(), hiq3s.size() * sizeof(block_iq3_s), hipMemcpyHostToDevice), "cpiq3s");
    hck(hipMemcpy(d_q4_0, hq4_0.data(), hq4_0.size() * sizeof(block_q4_0), hipMemcpyHostToDevice), "cpq4_0");
    hck(hipMemcpy(d_q4_1, hq4_1.data(), hq4_1.size() * sizeof(block_q4_1), hipMemcpyHostToDevice), "cpq4_1");
    hck(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "cpx");
    hck(hipMemcpy(d_x16, hx16.data(), hx16.size() * 2, hipMemcpyHostToDevice), "cpx16");

    repack_q4k_to_w4s8(d_q4k, N, K, d_qs_q4k, d_meta_q4k, 0);
    repack_iq3s_to_w4s8(d_iq3s, N, K, d_qs_iq3s, d_meta_iq3s, 0);
    repack_q4_0_to_w4s8(d_q4_0, N, K, d_qs_q4_0, d_meta_q4_0, 0);
    repack_q4_1_to_w4s8(d_q4_1, N, K, d_qs_q4_1, d_meta_q4_1, 0);
    quantize_f32_to_q4x2(d_x, max_T, K, d_xq, 0);
    hck(hipDeviceSynchronize(), "repack sync");

    // FP64 parity check on T=64 for Q4_K, IQ3_S, Q4_0, Q4_1
    auto check_parity = [&](const char* name, const std::vector<double>& wref, uint32_t* d_qs, float* d_meta) {
        const int Tchk = 64;
        std::vector<double> ref(size_t(Tchk) * N, 0.0);
        for (int t = 0; t < Tchk; ++t) {
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += double(hx[size_t(t) * K + k]) * wref[size_t(n) * K + k];
                ref[size_t(t) * N + n] = s;
            }
        }
        std::vector<float> got_v(size_t(Tchk) * N), got_m(size_t(Tchk) * N);
        gemv(d_qs, d_meta, d_xq, d_y, K, N, Tchk, 2, 0);
        hck(hipMemcpy(got_v.data(), d_y, got_v.size() * 4, hipMemcpyDeviceToHost), "gyv");
        gemm(d_qs, d_meta, d_xq, d_y, Tchk, N, K, N, 0.0f, 0);
        hck(hipMemcpy(got_m.data(), d_y, got_m.size() * 4, hipMemcpyDeviceToHost), "gym");
        ErrStats ev = compare_vecs(got_v, ref);
        ErrStats em = compare_vecs(got_m, ref);
        std::printf("  Parity %-5s T=64: GEMV rel_L2=%.5f cos=%.6f max=%.3e | GEMM rel_L2=%.5f cos=%.6f max=%.3e\n",
                    name, ev.rel_l2, ev.cosine, ev.max_abs, em.rel_l2, em.cosine, em.max_abs);
        CHECK_BENCH(ev.rel_l2 < 1e-2 && ev.cosine > 0.9999, "W4S8 GEMV parity %s rel_L2=%.5f cos=%.6f", name, ev.rel_l2, ev.cosine);
        CHECK_BENCH(em.rel_l2 < 1e-2 && em.cosine > 0.9999, "W4S8 GEMM parity %s rel_L2=%.5f cos=%.6f", name, em.rel_l2, em.cosine);
    };
    check_parity("Q4_K", w_q4k_ref, d_qs_q4k, d_meta_q4k);
    check_parity("IQ3_S", w_iq3s_ref, d_qs_iq3s, d_meta_iq3s);
    check_parity("Q4_0", w_q4_0_ref, d_qs_q4_0, d_meta_q4_0);
    check_parity("Q4_1", w_q4_1_ref, d_qs_q4_1, d_meta_q4_1);

    // Small-scale float2 meta precision check (d=2e-5f at block 0 of Q4_0)
    {
        std::vector<float> meta0(2, 0.0f);
        hck(hipMemcpy(meta0.data(), d_meta_q4_0, 2 * sizeof(float), hipMemcpyDeviceToHost), "meta0");
        const float expected_d = f16_bits_to_f32(hq4_0[0].d);
        const float rel_err = (expected_d > 0.0f) ? (std::abs(meta0[0] - expected_d) / expected_d) : 1.0f;
        std::printf("  Small-scale Q4_0 meta float2: expected=%.6e got=%.6e rel_err=%.2e\n", expected_d, meta0[0], rel_err);
        CHECK_BENCH(expected_d > 0.0f && rel_err < 1e-6f, "Q4_0 small-scale meta lost precision: expected=%.6e rel_err=%.2e", expected_d, rel_err);
    }

    // NaN / Inf safety check on quantize_f32_to_q4x2
    {
        std::vector<float> hnf(64, 0.25f);
        hnf[7] = std::numeric_limits<float>::quiet_NaN();
        hnf[32 + 13] = std::numeric_limits<float>::infinity();
        float* d_nf = nullptr;
        Q4x2Block* d_qnf = nullptr;
        hck(hipMalloc(&d_nf, hnf.size() * 4), "dnf");
        hck(hipMalloc(&d_qnf, 2 * sizeof(Q4x2Block)), "dqnf");
        hck(hipMemcpy(d_nf, hnf.data(), hnf.size() * 4, hipMemcpyHostToDevice), "cpnf");
        quantize_f32_to_q4x2(d_nf, 2, 32, d_qnf, 0);
        std::vector<Q4x2Block> hqnf(2);
        hck(hipMemcpy(hqnf.data(), d_qnf, 2 * sizeof(Q4x2Block), hipMemcpyDeviceToHost), "cpqnf");
        for (int b = 0; b < 2; ++b) {
            const bool zeroed = (hqnf[b].a_lo[0] | hqnf[b].a_lo[1] | hqnf[b].a_lo[2] | hqnf[b].a_lo[3] |
                                 hqnf[b].a_hi[0] | hqnf[b].a_hi[1] | hqnf[b].a_hi[2] | hqnf[b].a_hi[3]) == 0u;
            CHECK_BENCH(std::isnan(hqnf[b].d_x) && std::isnan(hqnf[b].sum_x) && zeroed,
                        "Q4x2 NaN/Inf block %d failed: d_x=%g sum_x=%g zeroed=%d",
                        b, hqnf[b].d_x, hqnf[b].sum_x, int(zeroed));
        }
        std::printf("  NaN/Inf Q4x2 safety: PASS (both NaN & +Inf blocks propagated NaN scale and zeroed codes)\n");
        hck(hipFree(d_nf), "fnf");
        hck(hipFree(d_qnf), "fqnf");
    }

    // Gemm::native includes quantization and repacking when W4S8 is enabled.
    strata::prefill::Gemm gemm_obj;
    std::string gerr;
    if (!gemm_obj.init_external(0, static_cast<uint16_t*>(d_scr), scr_elems, nullptr, 0, gerr)) {
        std::fprintf(stderr, "Gemm::init_external failed: %s\n", gerr.c_str());
        std::exit(1);
    }
    const size_t w4s8_bytes = size_t(N) * nb * 24;
    for (int nc : {1, 4}) {
        float ms_q4k_r1 = time_ms([&] { gemv(d_qs_q4k, d_meta_q4k, d_xq, d_y, K, N, nc, 1, 0); }, 5, 50);
        float ms_q4k_r2 = time_ms([&] { gemv(d_qs_q4k, d_meta_q4k, d_xq, d_y, K, N, nc, 2, 0); }, 5, 50);
        std::printf("  W4S8 GEMV nc=%d: R=1 %.4f ms (%.0f GB/s) | R=2 %.4f ms (%.0f GB/s)\n",
                    nc, ms_q4k_r1, double(w4s8_bytes) / (ms_q4k_r1 * 1e6),
                    ms_q4k_r2, double(w4s8_bytes) / (ms_q4k_r2 * 1e6));
    }

    for (int T : {64, 256, 1024}) {
        const double ops = 2.0 * double(T) * double(N) * double(K);
        float ms_w4s8 = time_ms([&] { gemm(d_qs_q4k, d_meta_q4k, d_xq, d_y, T, N, K, N, 0.0f, 0); }, 3, 20);
        float ms_native = time_ms([&] { gemm_obj.native(d_x16, 12, d_q4k, d_y, T, N, K, N, 0.0f); }, 3, 15);
        std::printf("  Prefill T=%4d Q4_K: W4S8 kernel %.3f ms (%5.2f TOPS) | Gemm::native (%s) %.3f ms\n",
                    T, ms_w4s8, ops / (ms_w4s8 * 1e9), use_shape(12, T, N, K, 0.0f) ? "W4S8 enabled" : "W4S8 off", ms_native);
    }

    hck(hipFree(d_q4k), "fq4k"); hck(hipFree(d_iq3s), "fiq3s");
    hck(hipFree(d_q4_0), "fq4_0"); hck(hipFree(d_q4_1), "fq4_1");
    hck(hipFree(d_qs_q4k), "fqsq"); hck(hipFree(d_meta_q4k), "fmq");
    hck(hipFree(d_qs_iq3s), "fqsi"); hck(hipFree(d_meta_iq3s), "fmi");
    hck(hipFree(d_qs_q4_0), "fqs0"); hck(hipFree(d_meta_q4_0), "fm0");
    hck(hipFree(d_qs_q4_1), "fqs1"); hck(hipFree(d_meta_q4_1), "fm1");
    hck(hipFree(d_x), "fx"); hck(hipFree(d_x16), "fx16");
    hck(hipFree(d_xq), "fxq"); hck(hipFree(d_y), "fy"); hck(hipFree(d_scr), "fscr");
}

void bench_w4s8_e2e() {
    std::printf("\n=== [3b] W4S8 End-to-End Gemm::native() (quant + repack + gemm, STRATA_MI50_W4S8=%s) ===\n",
                std::getenv("STRATA_MI50_W4S8") ? std::getenv("STRATA_MI50_W4S8") : "(unset)");
    if (!strata::kernels::mi50_w4s8::use_shape(12, 64, 640, 2560, 0.0f)) {
        std::fprintf(stderr, "Run with STRATA_MI50_W4S8=1 --w4s8-e2e to benchmark try_prefill_gemm end-to-end.\n");
        ++g_failures;
        return;
    }
    const int N = 640, K = 2560, n_sb = K / 256, max_T = 1024;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<block_q4_K> hq4k(size_t(N) * n_sb);
    for (auto& b : hq4k) {
        b.data.data.d = f32_to_f16_bits(0.02f + 0.01f * std::abs(dist(rng)));
        b.data.data.dmin = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
        for (int i = 0; i < 12; ++i) b.scales[i] = uint8_t(rng() & 0x3F);
        for (int i = 0; i < 128; ++i) b.qs[i] = uint8_t(rng() & 0xFF);
    }
    std::vector<double> w_q4k_ref;
    dequant_q4k_host(hq4k, N, K, w_q4k_ref);

    std::vector<uint16_t> hx16(size_t(max_T) * K);
    for (auto& v : hx16) v = f32_to_f16_bits(dist(rng));

    void *d_q4k = nullptr, *d_scr = nullptr;
    uint16_t* d_x16 = nullptr;
    float* d_y = nullptr;
    const int64_t scr_elems = 16ll << 20;
    hck(hipMalloc(&d_q4k, hq4k.size() * sizeof(block_q4_K)), "e2e_q4k");
    hck(hipMalloc(&d_x16, hx16.size() * 2), "e2e_x16");
    hck(hipMalloc(&d_y, size_t(max_T) * N * 4), "e2e_y");
    hck(hipMalloc(&d_scr, size_t(scr_elems) * 2), "e2e_scr");
    hck(hipMemcpy(d_q4k, hq4k.data(), hq4k.size() * sizeof(block_q4_K), hipMemcpyHostToDevice), "e2e_cpq");
    hck(hipMemcpy(d_x16, hx16.data(), hx16.size() * 2, hipMemcpyHostToDevice), "e2e_cpx");

    strata::prefill::Gemm gemm_obj;
    std::string gerr;
    if (!gemm_obj.init_external(0, static_cast<uint16_t*>(d_scr), scr_elems, nullptr, 0, gerr)) {
        std::fprintf(stderr, "Gemm::init_external failed: %s\n", gerr.c_str());
        std::exit(1);
    }

    for (int T : {64, 256, 1024}) {
        const double ops = 2.0 * double(T) * double(N) * double(K);
        float ms_e2e = time_ms([&] { gemm_obj.native(d_x16, 12, d_q4k, d_y, T, N, K, N, 0.0f); }, 3, 15);
        std::printf("  E2E Gemm::native Q4_K T=%4d (quant+repack+gemm): %.3f ms (%5.2f TOPS)\n",
                    T, ms_e2e, ops / (ms_e2e * 1e9));
    }

    // Parity for beta=0 and beta=1
    const int Tchk = 64;
    std::vector<double> ref(size_t(Tchk) * N, 0.0);
    for (int t = 0; t < Tchk; ++t)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += double(f16_bits_to_f32(hx16[size_t(t) * K + k])) * w_q4k_ref[size_t(n) * K + k];
            ref[size_t(t) * N + n] = s;
        }
    gemm_obj.native(d_x16, 12, d_q4k, d_y, Tchk, N, K, N, 0.0f);
    std::vector<float> got0(size_t(Tchk) * N);
    hck(hipMemcpy(got0.data(), d_y, got0.size() * 4, hipMemcpyDeviceToHost), "e2e_g0");
    ErrStats e0 = compare_vecs(got0, ref);
    std::printf("  E2E Parity beta=0: rel_L2=%.5f cos=%.6f max=%.3e\n", e0.rel_l2, e0.cosine, e0.max_abs);
    CHECK_BENCH(e0.rel_l2 < 1e-2 && e0.cosine > 0.9999, "E2E beta=0 parity failed");

    gemm_obj.native(d_x16, 12, d_q4k, d_y, Tchk, N, K, N, 1.0f);
    std::vector<float> got1(size_t(Tchk) * N);
    hck(hipMemcpy(got1.data(), d_y, got1.size() * 4, hipMemcpyDeviceToHost), "e2e_g1");
    std::vector<double> ref2(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) ref2[i] = 2.0 * ref[i];
    ErrStats e1 = compare_vecs(got1, ref2);
    std::printf("  E2E Parity beta=1: rel_L2=%.5f cos=%.6f max=%.3e\n", e1.rel_l2, e1.cosine, e1.max_abs);
    CHECK_BENCH(e1.rel_l2 < 1e-2 && e1.cosine > 0.9999, "E2E beta=1 parity failed");

    hck(hipFree(d_q4k), "fe2e_q"); hck(hipFree(d_x16), "fe2e_x");
    hck(hipFree(d_y), "fe2e_y"); hck(hipFree(d_scr), "fe2e_s");
}

void bench_qsa_long_context() {
    std::printf("\n=== [4] Long-Context QSA (>128K & 256K): Scorer, Top-K & fdot2 Prompt Attn ===\n");
    using namespace strata::kernels;
    QsaShapes s{};
    s.n_head = 24;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 4;
    s.idx_n_head = 4;
    s.idx_dim = 128;
    s.idx_block = 4;
    s.idx_top_k = 2048;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int64_t n_kv : {131072ll, 135168ll, 262144ll}) {
        const int64_t n_bid = n_kv / s.idx_block;
        const int64_t max_blocks = n_bid + 1;   // scores include the tail at index n_bid
        const int64_t cap = qsa_selection_width(n_kv, s);
        const int nq = 1;
        std::vector<float> h_pooled(size_t(max_blocks) * s.idx_dim);
        std::vector<float> h_dead(size_t(s.idx_block) * s.idx_dim, 0.0f);
        std::vector<float> h_qidx(size_t(nq) * s.idx_n_head * s.idx_dim);
        for (auto& v : h_pooled) v = dist(rng);
        for (auto& v : h_qidx) v = dist(rng);
        int32_t h_step[kStepCount] = {int32_t(n_kv - 1), int32_t(n_kv), int32_t(n_bid), int32_t(cap)};

        float *d_pooled = nullptr, *d_dead = nullptr, *d_qidx = nullptr, *d_scores = nullptr;
        int32_t *d_steps = nullptr, *d_ids0 = nullptr, *d_ids1 = nullptr, *d_mscr = nullptr;
        hck(hipMalloc(&d_pooled, h_pooled.size() * 4), "pl");
        hck(hipMalloc(&d_dead, h_dead.size() * 4), "dl");
        hck(hipMalloc(&d_qidx, h_qidx.size() * 4), "qi");
        hck(hipMalloc(&d_scores, size_t(nq) * max_blocks * 4), "sc");
        hck(hipMalloc(&d_steps, 4 * 4), "st");
        hck(hipMalloc(&d_ids0, size_t(nq) * cap * 4), "i0");
        hck(hipMalloc(&d_ids1, size_t(nq) * cap * 4), "i1");
        const int64_t mscr_ints = qsa_topk_multi_scratch_ints(nq);
        if (mscr_ints > 0) hck(hipMalloc(&d_mscr, size_t(mscr_ints) * 4), "ms");
        hck(hipMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, hipMemcpyHostToDevice), "cp_pl");
        hck(hipMemcpy(d_dead, h_dead.data(), h_dead.size() * 4, hipMemcpyHostToDevice), "cp_dl");
        hck(hipMemcpy(d_qidx, h_qidx.data(), h_qidx.size() * 4, hipMemcpyHostToDevice), "cp_qi");
        hck(hipMemcpy(d_steps, h_step, sizeof(h_step), hipMemcpyHostToDevice), "cp_st");

        float ms_sc0 = time_ms([&] { qsa_block_scores(d_pooled, d_dead, d_qidx, d_steps, nq, max_blocks, s, d_scores, 0, max_blocks); }, 3, 20);
        // gfx906 uses the standard scorer for both routes. Check that top-k
        // actually uses its scratch and that the selected cells are identical.
        if (d_mscr) hck(hipMemset(d_mscr, 0xff, size_t(mscr_ints) * 4), "topk scratch");
        float ms_tk0 = time_ms([&] { qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids0, 0, max_blocks); }, 3, 20);
        float ms_tk_m = time_ms([&] { qsa_block_topk_long(d_scores, d_steps, nq, max_blocks, cap, s, d_ids1, 0, 0, d_mscr); }, 3, 20);

        std::vector<int32_t> i0(cap), i1(cap);
        hck(hipMemcpy(i0.data(), d_ids0, cap * 4, hipMemcpyDeviceToHost), "c0");
        hck(hipMemcpy(i1.data(), d_ids1, cap * 4, hipMemcpyDeviceToHost), "c1");
        int diff_ids = 0;
        for (int64_t i = 0; i < cap; ++i) if (i0[i] != i1[i]) ++diff_ids;

        std::vector<int32_t> scratch(mscr_ints);
        if (d_mscr) hck(hipMemcpy(scratch.data(), d_mscr, scratch.size() * 4, hipMemcpyDeviceToHost), "topk scratch read");
        const bool multi = std::any_of(scratch.begin(), scratch.end(), [](int v) { return v != -1; });
        CHECK_BENCH(multi && diff_ids == 0, "topk multi=%d different ids=%d", int(multi), diff_ids);
        std::printf("  n_kv=%6lld (%5lld blk): score %.3f ms | topk base %.3f ms vs multi %.3f ms (%.2fx, diff=%d)\n",
                    (long long) n_kv, (long long) n_bid, ms_sc0,
                    ms_tk0, ms_tk_m, ms_tk0 / ms_tk_m, diff_ids);

        hck(hipFree(d_pooled), "fpl"); hck(hipFree(d_dead), "fdl"); hck(hipFree(d_qidx), "fqi");
        hck(hipFree(d_scores), "fsc"); hck(hipFree(d_steps), "fst");
        hck(hipFree(d_ids0), "fi0"); hck(hipFree(d_ids1), "fi1");
        if (d_mscr) hck(hipFree(d_mscr), "fms");
    }

    // QSA prompt attention: int8 KV, cap=2048, n_q=64, 256
    const int n_pages = 512;
    const int cap = 2048;
    const int max_nq = 256;
    const int kv_rows = n_pages * s.n_head_kv * s.page_size;
    std::vector<int8_t> hkq(size_t(kv_rows) * s.head_dim), hvq(size_t(kv_rows) * s.head_dim);
    std::vector<uint16_t> hks(size_t(kv_rows) * 4), hvs(size_t(kv_rows) * 4);
    std::vector<int32_t> hpt(n_pages);
    for (int i = 0; i < n_pages; ++i) hpt[i] = i;
    for (auto& v : hkq) v = int8_t((int(rng() % 200)) - 100);
    for (auto& v : hvq) v = int8_t((int(rng() % 200)) - 100);
    for (auto& v : hks) v = f32_to_f16_bits(0.01f);
    for (auto& v : hvs) v = f32_to_f16_bits(0.01f);

    std::vector<float> hq(size_t(max_nq) * s.n_head * s.head_dim);
    for (auto& v : hq) v = dist(rng) * 0.5f;
    std::vector<int32_t> hids(size_t(max_nq) * cap);
    std::vector<int32_t> hst(size_t(max_nq) * 4);
    for (int qi = 0; qi < max_nq; ++qi) {
        hst[qi * 4 + 0] = 0; hst[qi * 4 + 1] = cap; hst[qi * 4 + 2] = 512; hst[qi * 4 + 3] = cap;
        for (int c = 0; c < cap; ++c) hids[size_t(qi) * cap + c] = c;
    }

    int8_t *d_kq = nullptr, *d_vq = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;
    float *d_q = nullptr, *d_out0 = nullptr, *d_out1 = nullptr, *d_dscr = nullptr;
    const size_t scr_bytes = size_t(qsa_decode_attn_scratch_floats(cap, s)) * sizeof(float);

    hck(hipMalloc(&d_kq, hkq.size()), "kq"); hck(hipMalloc(&d_vq, hvq.size()), "vq");
    hck(hipMalloc(&d_ks, hks.size() * 2), "ks"); hck(hipMalloc(&d_vs, hvs.size() * 2), "vs");
    hck(hipMalloc(&d_pt, hpt.size() * 4), "pt");
    hck(hipMalloc(&d_ids, hids.size() * 4), "ids");
    hck(hipMalloc(&d_steps, hst.size() * 4), "steps");
    hck(hipMalloc(&d_q, hq.size() * 4), "q");
    hck(hipMalloc(&d_out0, hq.size() * 4), "o0");
    hck(hipMalloc(&d_out1, hq.size() * 4), "o1");
    hck(hipMalloc(&d_dscr, 32 * scr_bytes), "dscr");

    hck(hipMemcpy(d_kq, hkq.data(), hkq.size(), hipMemcpyHostToDevice), "cpkq");
    hck(hipMemcpy(d_vq, hvq.data(), hvq.size(), hipMemcpyHostToDevice), "cpvq");
    hck(hipMemcpy(d_ks, hks.data(), hks.size() * 2, hipMemcpyHostToDevice), "cpks");
    hck(hipMemcpy(d_vs, hvs.data(), hvs.size() * 2, hipMemcpyHostToDevice), "cpvs");
    hck(hipMemcpy(d_pt, hpt.data(), hpt.size() * 4, hipMemcpyHostToDevice), "cppt");
    hck(hipMemcpy(d_ids, hids.data(), hids.size() * 4, hipMemcpyHostToDevice), "cpids");
    hck(hipMemcpy(d_steps, hst.data(), hst.size() * 4, hipMemcpyHostToDevice), "cpst");
    hck(hipMemcpy(d_q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice), "cpq");

    QsaAttnPools pools{};
    pools.k_q = d_kq; pools.v_q = d_vq; pools.k_scale = d_ks; pools.v_scale = d_vs; pools.page_table = d_pt;
    setenv("STRATA_GFX906_PATTN_FDOT2", "1", 1);

    for (int n_q : {64, 256}) {
        float ms_base = time_ms([&] {
            for (int qi = 0; qi < n_q; qi += 32) {
                qsa_decode_attn_batch(d_q + size_t(qi) * s.n_head * s.head_dim, pools,
                                     d_ids + size_t(qi) * cap, d_steps + qi * 4, cap, s, d_dscr,
                                     d_out0 + size_t(qi) * s.n_head * s.head_dim, std::min(32, n_q - qi), 0);
            }
        }, 1, 5);
        float ms_fdot2 = time_ms([&] {
            if (!qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_out1, n_q, 0)) {
                std::fprintf(stderr, "fdot2 attention launch failed\n");
                std::exit(1);
            }
        }, 2, 10);

        std::vector<float> o0(size_t(n_q) * s.n_head * s.head_dim), o1(o0.size());
        hck(hipMemcpy(o0.data(), d_out0, o0.size() * 4, hipMemcpyDeviceToHost), "co0");
        hck(hipMemcpy(o1.data(), d_out1, o1.size() * 4, hipMemcpyDeviceToHost), "co1");
        std::vector<double> o0d(o0.begin(), o0.end());
        ErrStats ea = compare_vecs(o1, o0d);
        std::printf("  Prompt Attn int8 n_q=%3d cap=%d: batch32 %.3f ms vs fdot2 %.3f ms (%.2fx) | rel_L2=%.5f cos=%.6f max=%.3e\n",
                    n_q, cap, ms_base, ms_fdot2, ms_base / ms_fdot2, ea.rel_l2, ea.cosine, ea.max_abs);
        CHECK_BENCH(ea.rel_l2 < 1e-2 && ea.cosine > 0.9999, "QSA int8 fdot2 parity n_q=%d rel_L2=%.5f", n_q, ea.rel_l2);
    }

    // QSA prompt attention k8v4 (KV_MODE == 3): int8 K, q4_0 V
    {
        const int v_bytes_per_row = (int(s.head_dim) / 32) * 18;
        std::vector<uint8_t> hvq4(size_t(kv_rows) * v_bytes_per_row);
        for (int r = 0; r < kv_rows; ++r) {
            for (int b = 0; b < int(s.head_dim) / 32; ++b) {
                uint8_t* bp = hvq4.data() + size_t(r) * v_bytes_per_row + b * 18;
                const uint16_t d = f32_to_f16_bits(0.05f + 0.02f * std::abs(dist(rng)));
                std::memcpy(bp, &d, 2);
                for (int j = 0; j < 16; ++j) bp[2 + j] = uint8_t(rng() & 0xFF);
            }
        }
        uint8_t* d_vq4 = nullptr;
        hck(hipMalloc(&d_vq4, hvq4.size()), "vq4");
        hck(hipMemcpy(d_vq4, hvq4.data(), hvq4.size(), hipMemcpyHostToDevice), "cpvq4");

        QsaAttnPools pools_k8v4{};
        pools_k8v4.k_q = d_kq;
        pools_k8v4.k_scale = d_ks;
        pools_k8v4.v_q4 = d_vq4;
        pools_k8v4.page_table = d_pt;

        const int n_q = 64;
        float ms_base = time_ms([&] {
            for (int qi = 0; qi < n_q; qi += 32) {
                qsa_decode_attn_batch(d_q + size_t(qi) * s.n_head * s.head_dim, pools_k8v4,
                                     d_ids + size_t(qi) * cap, d_steps + qi * 4, cap, s, d_dscr,
                                     d_out0 + size_t(qi) * s.n_head * s.head_dim, std::min(32, n_q - qi), 0);
            }
        }, 1, 5);
        float ms_fdot2 = time_ms([&] {
            if (!qsa_prompt_attn_batch(d_q, pools_k8v4, d_ids, d_steps, cap, s, d_out1, n_q, 0)) {
                std::fprintf(stderr, "fdot2 attention launch failed\n");
                std::exit(1);
            }
        }, 2, 10);
        std::vector<float> o0(size_t(n_q) * s.n_head * s.head_dim), o1(o0.size());
        hck(hipMemcpy(o0.data(), d_out0, o0.size() * 4, hipMemcpyDeviceToHost), "co0k8v4");
        hck(hipMemcpy(o1.data(), d_out1, o1.size() * 4, hipMemcpyDeviceToHost), "co1k8v4");
        std::vector<double> o0d(o0.begin(), o0.end());
        ErrStats ea = compare_vecs(o1, o0d);
        std::printf("  Prompt Attn k8v4 n_q=%3d cap=%d: batch32 %.3f ms vs fdot2 %.3f ms (%.2fx) | rel_L2=%.5f cos=%.6f max=%.3e\n",
                    n_q, cap, ms_base, ms_fdot2, ms_base / ms_fdot2, ea.rel_l2, ea.cosine, ea.max_abs);
        CHECK_BENCH(ea.rel_l2 < 1e-2 && ea.cosine > 0.9999, "QSA k8v4 fdot2 parity rel_L2=%.5f cos=%.6f", ea.rel_l2, ea.cosine);
        hck(hipFree(d_vq4), "fvq4");
    }

    // Uneven selections exercise empty waves and the last partial batch.
    {
        constexpr int rows = 7;
        const int widths[rows] = {1, 2, 3, 4, 5, 257, cap - 1};
        for (int i = 0; i < rows; ++i) hst[4 * i + kStepWidth] = widths[i];
        hck(hipMemcpy(d_steps, hst.data(), rows * 4 * sizeof(int32_t), hipMemcpyHostToDevice), "ragged steps");
        qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_dscr, d_out0, rows, 0);
        CHECK_BENCH(qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_out1, rows, 0),
                    "ragged fdot2 launch failed");
        std::vector<float> ref(size_t(rows) * s.n_head * s.head_dim), got(ref.size());
        hck(hipMemcpy(ref.data(), d_out0, ref.size() * sizeof(float), hipMemcpyDeviceToHost), "ragged reference");
        hck(hipMemcpy(got.data(), d_out1, got.size() * sizeof(float), hipMemcpyDeviceToHost), "ragged candidate");
        const auto stats = compare_vecs(got, std::vector<double>(ref.begin(), ref.end()));
        CHECK_BENCH(stats.rel_l2 < 1e-2 && stats.cosine > 0.9999, "ragged attention rel_L2=%.6f", stats.rel_l2);
        for (int i = 0; i < rows; ++i) hst[4 * i + kStepWidth] = cap;
        hck(hipMemcpy(d_steps, hst.data(), rows * 4 * sizeof(int32_t), hipMemcpyHostToDevice), "restore steps");
    }

    // QSA fdot2 outlier +-1e5 safety test (no Inf/NaN poisoning from FP16 cast)
    {
        const int n_q = 4;
        std::vector<float> hq_out(size_t(n_q) * s.n_head * s.head_dim);
        std::copy(hq.begin(), hq.begin() + ptrdiff_t(hq_out.size()), hq_out.begin());
        hq_out[0] = 1.0e5f;
        hq_out[1] = -1.0e5f;
        hq_out[256 + 17] = 1.0e5f;
        hck(hipMemcpy(d_q, hq_out.data(), hq_out.size() * 4, hipMemcpyHostToDevice), "cpq_out");
        const bool ok = qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_out1, n_q, 0);
        hck(hipDeviceSynchronize(), "qsa outlier sync");
        std::vector<float> o_out(hq_out.size());
        hck(hipMemcpy(o_out.data(), d_out1, o_out.size() * 4, hipMemcpyDeviceToHost), "co_out");
        int bad = 0;
        for (float v : o_out) if (!std::isfinite(v)) ++bad;
        std::printf("  Prompt Attn fdot2 outlier +/-1e5 safety: launched=%d nonfinite=%d\n", int(ok), bad);
        CHECK_BENCH(ok && bad == 0, "QSA fdot2 outlier test produced %d non-finite values", bad);
    }

    hck(hipFree(d_kq), "fkq"); hck(hipFree(d_vq), "fvq"); hck(hipFree(d_ks), "fks"); hck(hipFree(d_vs), "fvs");
    hck(hipFree(d_pt), "fpt"); hck(hipFree(d_ids), "fids"); hck(hipFree(d_steps), "fst");
    hck(hipFree(d_q), "fq"); hck(hipFree(d_out0), "fo0"); hck(hipFree(d_out1), "fo1"); hck(hipFree(d_dscr), "fdscr");
}

void bench_gdn_chunk() {
    std::printf("\n=== [5] GDN Chunked Prefill (STRATA_GDN_CHUNK=2, 64 KiB Swizzled KKT / 42.5 KiB FWD) ===\n");
    setenv("STRATA_GDN_CHUNK", "2", 1);
    if (!strata::prefill::gdn_chunk_available()) {
        CHECK_BENCH(false, "gdn_chunk_available() returned false");
        return;
    }
    const int S = 128, HK = 16, HV = 48, C = 2 * S * HK + S * HV;
    const int Tmax = 4096;
    float *d_state = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_oc = nullptr;
    hck(hipMalloc(&d_state, size_t(S) * HV * S * 4), "gs");
    hck(hipMalloc(&d_h, size_t(Tmax) * C * 4), "gh");
    hck(hipMalloc(&d_gate, size_t(Tmax) * HV * 4), "gg");
    hck(hipMalloc(&d_beta, size_t(Tmax) * HV * 4), "gb");
    hck(hipMalloc(&d_oc, size_t(Tmax) * HV * S * 4), "go");
    hck(hipMemset(d_state, 0, size_t(S) * HV * S * 4), "ms");
    hck(hipMemset(d_h, 0, size_t(Tmax) * C * 4), "mh");
    hck(hipMemset(d_gate, 0, size_t(Tmax) * HV * 4), "mg");
    hck(hipMemset(d_beta, 0, size_t(Tmax) * HV * 4), "mb");
    for (int T : {512, 2048, 4096}) {
        float ms = time_ms([&] { strata::prefill::gdn_recurrence_state_only(d_state, d_h, d_gate, d_beta, d_oc, T, 0); }, 1, 5);
        std::printf("  gdn_chunk T=%4d: %.3f ms (%.0f tok/s)\n", T, ms, double(T) / (ms * 1e-3));
    }

    // Real random-input parity test vs FP64 CPU token-by-token reference (two chunks plus a three-token tail)
    {
        const int Tp = 131;
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::uniform_real_distribution<float> gdist(-0.5f, -0.01f);
        std::uniform_real_distribution<float> bdist(0.05f, 0.95f);

        std::vector<float> h_st0(size_t(S) * HV * S), h_in(size_t(Tp) * C);
        std::vector<float> h_gate(size_t(Tp) * HV), h_beta(size_t(Tp) * HV);
        for (auto& v : h_st0) v = dist(rng) * 0.1f;
        for (auto& v : h_in) v = dist(rng);
        for (auto& v : h_gate) v = gdist(rng);
        for (auto& v : h_beta) v = bdist(rng);

        // Normalize k and q per head per token to keep recurrence well-conditioned like real GDN
        for (int t = 0; t < Tp; ++t) {
            for (int qh = 0; qh < HK; ++qh) {
                double nq = 0.0, nk = 0.0;
                for (int i = 0; i < S; ++i) {
                    const double qv = h_in[size_t(t) * C + qh * S + i];
                    const double kv = h_in[size_t(t) * C + HK * S + qh * S + i];
                    nq += qv * qv;
                    nk += kv * kv;
                }
                const float invq = nq > 0.0 ? float(1.0 / std::sqrt(nq)) : 1.0f;
                const float invk = nk > 0.0 ? float(1.0 / std::sqrt(nk)) : 1.0f;
                for (int i = 0; i < S; ++i) {
                    h_in[size_t(t) * C + qh * S + i] *= invq;
                    h_in[size_t(t) * C + HK * S + qh * S + i] *= invk;
                }
            }
        }

        hck(hipMemcpy(d_state, h_st0.data(), h_st0.size() * 4, hipMemcpyHostToDevice), "gc_st0");
        hck(hipMemcpy(d_h, h_in.data(), h_in.size() * 4, hipMemcpyHostToDevice), "gc_h");
        hck(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice), "gc_g");
        hck(hipMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, hipMemcpyHostToDevice), "gc_b");
        strata::prefill::gdn_recurrence_state_only(d_state, d_h, d_gate, d_beta, d_oc, Tp, 0);
        hck(hipDeviceSynchronize(), "gc_sync");

        std::vector<float> got_oc(size_t(Tp) * HV * S), got_st(h_st0.size());
        hck(hipMemcpy(got_oc.data(), d_oc, got_oc.size() * 4, hipMemcpyDeviceToHost), "gc_goc");
        hck(hipMemcpy(got_st.data(), d_state, got_st.size() * 4, hipMemcpyDeviceToHost), "gc_gst");

        // FP64 CPU reference (check all HV heads & S cols)
        std::vector<double> ref_st(h_st0.begin(), h_st0.end());
        std::vector<double> ref_oc(got_oc.size(), 0.0);
        const double rsqrt_s = 1.0 / std::sqrt(double(S));
        std::vector<double> u(S, 0.0), delta(S, 0.0), qW(S, 0.0);
        for (int t = 0; t < Tp; ++t) {
            for (int hh = 0; hh < HV; ++hh) {
                const int qh = STRATA_GDN_QH(hh, HK, HV);
                const double a = std::exp(double(h_gate[size_t(t) * HV + hh]));
                const double b = double(h_beta[size_t(t) * HV + hh]);
                const float* qt = h_in.data() + size_t(t) * C + qh * S;
                const float* kt = h_in.data() + size_t(t) * C + HK * S + qh * S;
                const float* vt = h_in.data() + size_t(t) * C + 2 * HK * S + hh * S;
                std::fill(u.begin(), u.end(), 0.0);
                for (int i = 0; i < S; ++i) {
                    const double ki = double(kt[i]);
                    const size_t row = (size_t(i) * HV + hh) * S;
                    for (int j = 0; j < S; ++j) u[j] += ki * ref_st[row + j];
                }
                for (int j = 0; j < S; ++j) delta[j] = b * (double(vt[j]) - a * u[j]);
                std::fill(qW.begin(), qW.end(), 0.0);
                for (int i = 0; i < S; ++i) {
                    const double ki = double(kt[i]);
                    const double qi = double(qt[i]);
                    const size_t row = (size_t(i) * HV + hh) * S;
                    for (int j = 0; j < S; ++j) {
                        const double nw = a * ref_st[row + j] + ki * delta[j];
                        ref_st[row + j] = nw;
                        qW[j] += qi * nw;
                    }
                }
                const size_t obase = (size_t(t) * HV + hh) * S;
                for (int j = 0; j < S; ++j) ref_oc[obase + j] = qW[j] * rsqrt_s;
            }
        }
        ErrStats eo = compare_vecs(got_oc, ref_oc);
        ErrStats es = compare_vecs(got_st, ref_st);
        std::printf("  gdn_chunk parity T=%d: oc rel_L2=%.3e cos=%.8f max=%.3e | state rel_L2=%.3e cos=%.8f max=%.3e\n",
                    Tp, eo.rel_l2, eo.cosine, eo.max_abs, es.rel_l2, es.cosine, es.max_abs);
        CHECK_BENCH(eo.rel_l2 < 1e-4 && eo.cosine > 0.999999, "gdn_chunk oc parity failed: rel_L2=%.3e", eo.rel_l2);
        CHECK_BENCH(es.rel_l2 < 1e-4 && es.cosine > 0.999999, "gdn_chunk state parity failed: rel_L2=%.3e", es.rel_l2);
    }

    hck(hipFree(d_state), "fgs"); hck(hipFree(d_h), "fgh"); hck(hipFree(d_gate), "fgg");
    hck(hipFree(d_beta), "fgb"); hck(hipFree(d_oc), "fgo");
}

void bench_moe_q3km_mi50() {
    std::printf("\n=== [6] MI50 MoE Q3_K + Q5_0/Q5_1 (2560x640): Mode 2 vs Mode 7 Decode & i8_expert Prefill ===\n");
    using namespace strata::kernels;
    constexpr int64_t N_EMBD = 2560, N_FF = 640;
    constexpr int N_EXP = 16;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (int d_type : {6, 7}) {   // 6 = Q5_0 (45 layers of Q3_K_M), 7 = Q5_1 (3 layers of Q3_K_M)
        const char* dname = (d_type == 6) ? "Q5_0" : "Q5_1";
        const NativeExpertLayout L = native_expert_layout(11, d_type, N_EMBD, N_FF);
        const bool i8_ok = native_expert_i8_supported(L);
        std::printf("  Pair Q3_K + %s (%lldx%lld, blob=%zu B): native_expert_i8_supported=%d\n",
                    dname, (long long) N_EMBD, (long long) N_FF, L.bytes, int(i8_ok));
        CHECK_BENCH(i8_ok, "native_expert_i8_supported(Q3_K + %s, 2560x640) must be true on gfx906", dname);

        // Build N_EXP valid random expert blobs [gate Q3_K | up Q3_K | down Q5_0/Q5_1]
        std::vector<uint8_t> h_blobs(size_t(N_EXP) * L.bytes, 0);
        for (int e = 0; e < N_EXP; ++e) {
            uint8_t* bp = h_blobs.data() + size_t(e) * L.bytes;
            // Gate & Up Q3_K blocks
            for (int role = 0; role < 2; ++role) {
                auto* blk = reinterpret_cast<block_q3_K*>(bp + (role == 0 ? 0 : L.up_off));
                const int n_sb = int(N_FF * (N_EMBD / 256));
                for (int i = 0; i < n_sb; ++i) {
                    blk[i].d = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
                    for (int k = 0; k < 32; ++k) blk[i].hmask[k] = uint8_t(rng() & 0xFF);
                    for (int k = 0; k < 64; ++k) blk[i].qs[k] = uint8_t(rng() & 0xFF);
                    for (int k = 0; k < 12; ++k) blk[i].scales[k] = uint8_t(rng() & 0xFF);
                }
            }
            // Down Q5_0 or Q5_1 blocks
            const int n_db = int(N_EMBD * (N_FF / 32));
            if (d_type == 6) {
                auto* blk = reinterpret_cast<block_q5_0*>(bp + L.down_off);
                for (int i = 0; i < n_db; ++i) {
                    blk[i].d = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
                    for (int k = 0; k < 4; ++k) blk[i].qh[k] = uint8_t(rng() & 0xFF);
                    for (int k = 0; k < 16; ++k) blk[i].qs[k] = uint8_t(rng() & 0xFF);
                }
            } else {
                auto* blk = reinterpret_cast<block_q5_1*>(bp + L.down_off);
                for (int i = 0; i < n_db; ++i) {
                    blk[i].data.data.d = f32_to_f16_bits(0.01f + 0.005f * std::abs(dist(rng)));
                    blk[i].data.data.m = f32_to_f16_bits(-0.003f * std::abs(dist(rng)));
                    for (int k = 0; k < 4; ++k) blk[i].qh[k] = uint8_t(rng() & 0xFF);
                    for (int k = 0; k < 16; ++k) blk[i].qs[k] = uint8_t(rng() & 0xFF);
                }
            }
        }

        uint8_t* d_blobs = nullptr;
        hck(hipMalloc(&d_blobs, h_blobs.size()), "moe_blobs");
        hck(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice), "cp_moe_blobs");

        std::vector<unsigned long long> h_ptrs(N_EXP);
        for (int e = 0; e < N_EXP; ++e) h_ptrs[e] = reinterpret_cast<unsigned long long>(d_blobs + size_t(e) * L.bytes);
        unsigned long long* d_ptrs = nullptr;
        hck(hipMalloc(&d_ptrs, h_ptrs.size() * sizeof(unsigned long long)), "moe_ptrs");
        hck(hipMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(unsigned long long), hipMemcpyHostToDevice), "cp_moe_ptrs");

        // --- Part A: Decode Mode 2 (non-LDS down) vs Mode 7 (LDS down) ---
        for (int tok_per_exp : {1, 4}) {
            const int n_tok = tok_per_exp;
            const int n_ent = N_EXP * tok_per_exp;
            std::vector<float> hx(size_t(n_tok) * N_EMBD);
            for (auto& v : hx) v = dist(rng);
            std::vector<int32_t> h_start(N_EXP + 1), h_dst(n_ent), h_tok(n_ent);
            for (int g = 0; g <= N_EXP; ++g) h_start[g] = g * tok_per_exp;
            for (int e = 0; e < n_ent; ++e) { h_dst[e] = e; h_tok[e] = e % n_tok; }
            const int32_t h_ng = N_EXP;

            float *d_x = nullptr, *d_out7 = nullptr, *d_out2 = nullptr;
            void *d_xq = nullptr, *d_scr = nullptr;
            int32_t *d_start = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_ng = nullptr;
            const size_t xq_bytes = size_t(n_tok) * size_t(N_EMBD / 32) * 36;
            const size_t scr_bytes = native_expert_scratch_bytes(n_ent, N_FF);
            hck(hipMalloc(&d_x, hx.size() * 4), "mx");
            hck(hipMalloc(&d_xq, xq_bytes), "mxq");
            hck(hipMalloc(&d_scr, scr_bytes), "mscr");
            hck(hipMalloc(&d_out7, size_t(n_ent) * N_EMBD * 4), "mo7");
            hck(hipMalloc(&d_out2, size_t(n_ent) * N_EMBD * 4), "mo2");
            hck(hipMalloc(&d_start, h_start.size() * 4), "mst");
            hck(hipMalloc(&d_dst, h_dst.size() * 4), "mdst");
            hck(hipMalloc(&d_tok, h_tok.size() * 4), "mtok");
            hck(hipMalloc(&d_ng, 4), "mng");
            hck(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "cpmx");
            hck(hipMemcpy(d_start, h_start.data(), h_start.size() * 4, hipMemcpyHostToDevice), "cpmst");
            hck(hipMemcpy(d_dst, h_dst.data(), h_dst.size() * 4, hipMemcpyHostToDevice), "cpmdst");
            hck(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, hipMemcpyHostToDevice), "cpmtok");
            hck(hipMemcpy(d_ng, &h_ng, 4, hipMemcpyHostToDevice), "cpmng");
            quantize_q8_1_rows(d_x, n_tok, N_EMBD, d_xq, 0);

            native_expert_set_mode(7, 0);
            float ms7 = time_ms([&] {
                native_expert_grouped(L, d_ptrs, d_start, d_ng, d_dst, d_tok, N_EXP, n_ent, d_xq, d_scr, d_out7, 0);
            }, 3, 20);
            native_expert_set_mode(2, 0);
            float ms2 = time_ms([&] {
                native_expert_grouped(L, d_ptrs, d_start, d_ng, d_dst, d_tok, N_EXP, n_ent, d_xq, d_scr, d_out2, 0);
            }, 3, 20);
            native_expert_set_mode(-1, 0);

            std::vector<float> o7(size_t(n_ent) * N_EMBD), o2(o7.size());
            hck(hipMemcpy(o7.data(), d_out7, o7.size() * 4, hipMemcpyDeviceToHost), "go7");
            hck(hipMemcpy(o2.data(), d_out2, o2.size() * 4, hipMemcpyDeviceToHost), "go2");
            std::vector<double> o2d(o2.begin(), o2.end());
            ErrStats ed = compare_vecs(o7, o2d);
            std::printf("    Decode Q3_K+%s 16exp x %dtok: mode2 %.3f ms -> mode7 %.3f ms (%.2fx) | rel_L2=%.2e cos=%.7f max=%.2e\n",
                        dname, tok_per_exp, ms2, ms7, ms2 / ms7, ed.rel_l2, ed.cosine, ed.max_abs);
            CHECK_BENCH(ed.rel_l2 < 1e-4 && ed.cosine > 0.999999,
                        "Decode mode7 vs mode2 parity Q3_K+%s tok=%d failed: rel_L2=%.3e", dname, tok_per_exp, ed.rel_l2);

            hck(hipFree(d_x), "fmx"); hck(hipFree(d_xq), "fmxq"); hck(hipFree(d_scr), "fmscr");
            hck(hipFree(d_out7), "fmo7"); hck(hipFree(d_out2), "fmo2");
            hck(hipFree(d_start), "fmst"); hck(hipFree(d_dst), "fmdst"); hck(hipFree(d_tok), "fmtok"); hck(hipFree(d_ng), "fmng");
        }

        // --- Part B: Prefill native_expert_i8 (v_dot4_i32_i8) vs native_expert_grouped (16 exp x 32 tok = 512 entries) ---
        {
            const int tok_per_exp = 32;
            const int n_tok = 64;
            const int n_ent = N_EXP * tok_per_exp;   // 512 entries (avg 32/exp, exercises i8 tile-2/3)
            std::vector<float> hx(size_t(n_tok) * N_EMBD);
            for (auto& v : hx) v = dist(rng);
            std::vector<int32_t> h_start(N_EXP + 1), h_dst(n_ent), h_tok(n_ent);
            for (int g = 0; g <= N_EXP; ++g) h_start[g] = g * tok_per_exp;
            for (int e = 0; e < n_ent; ++e) { h_dst[e] = e; h_tok[e] = e % n_tok; }
            const int32_t h_ng = N_EXP;

            float *d_x = nullptr, *d_out_ref = nullptr, *d_out_i8 = nullptr;
            void *d_xq_grp = nullptr, *d_xq_i8 = nullptr, *d_scr_grp = nullptr, *d_scr_i8 = nullptr;
            int32_t *d_start = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_ng = nullptr;
            const size_t xq_bytes = size_t(n_tok) * size_t(N_EMBD / 32) * 36;
            hck(hipMalloc(&d_x, hx.size() * 4), "ix");
            hck(hipMalloc(&d_xq_grp, xq_bytes), "ixqg");
            hck(hipMalloc(&d_xq_i8, xq_bytes), "ixqi");
            hck(hipMalloc(&d_scr_grp, native_expert_scratch_bytes(n_ent, N_FF)), "iscrg");
            hck(hipMalloc(&d_scr_i8, native_expert_i8_scratch_bytes(n_ent, N_EXP, N_FF)), "iscri");
            hck(hipMalloc(&d_out_ref, size_t(n_ent) * N_EMBD * 4), "ior");
            hck(hipMalloc(&d_out_i8, size_t(n_ent) * N_EMBD * 4), "ioi");
            hck(hipMalloc(&d_start, h_start.size() * 4), "ist");
            hck(hipMalloc(&d_dst, h_dst.size() * 4), "idst");
            hck(hipMalloc(&d_tok, h_tok.size() * 4), "itok");
            hck(hipMalloc(&d_ng, 4), "ing");
            hck(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "cpix");
            hck(hipMemcpy(d_start, h_start.data(), h_start.size() * 4, hipMemcpyHostToDevice), "cpist");
            hck(hipMemcpy(d_dst, h_dst.data(), h_dst.size() * 4, hipMemcpyHostToDevice), "cpidst");
            hck(hipMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, hipMemcpyHostToDevice), "cpitok");
            hck(hipMemcpy(d_ng, &h_ng, 4, hipMemcpyHostToDevice), "cping");

            quantize_q8_1_rows(d_x, n_tok, N_EMBD, d_xq_grp, 0);
            native_expert_i8_quantize(d_x, n_tok, N_EMBD, d_xq_i8, 0);

            native_expert_set_mode(7, 0);
            float ms_grp = time_ms([&] {
                native_expert_grouped(L, d_ptrs, d_start, d_ng, d_dst, d_tok, N_EXP, n_ent, d_xq_grp, d_scr_grp, d_out_ref, 0);
            }, 2, 10);
            native_expert_set_mode(-1, 0);
            float ms_i8 = time_ms([&] {
                native_expert_i8(L, d_ptrs, d_start, d_ng, d_dst, d_tok, N_EXP, n_ent, d_xq_i8, d_scr_i8, d_out_i8, 0);
            }, 2, 10);

            std::vector<float> o_ref(size_t(n_ent) * N_EMBD), o_i8(o_ref.size());
            hck(hipMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 4, hipMemcpyDeviceToHost), "gior");
            hck(hipMemcpy(o_i8.data(), d_out_i8, o_i8.size() * 4, hipMemcpyDeviceToHost), "gioi");
            std::vector<double> o_refd(o_ref.begin(), o_ref.end());
            ErrStats ei = compare_vecs(o_i8, o_refd);
            const auto last = native_expert_i8_last_launch();
            std::printf("    Prefill Q3_K+%s 16exp x 32tok (512 ent, tile=%d): grouped7 %.3f ms vs i8 %.3f ms (%.2fx) | rel_L2=%.4f cos=%.6f max=%.3e\n",
                        dname, last.tile, ms_grp, ms_i8, ms_grp / ms_i8, ei.rel_l2, ei.cosine, ei.max_abs);
            CHECK_BENCH(ei.rel_l2 < 1.5e-2 && ei.cosine > 0.9999 && last.gu_err == 0 && last.down_err == 0,
                        "Prefill i8 parity Q3_K+%s failed: rel_L2=%.4f cos=%.6f gu_err=%d dn_err=%d",
                        dname, ei.rel_l2, ei.cosine, last.gu_err, last.down_err);

            hck(hipFree(d_x), "fix"); hck(hipFree(d_xq_grp), "fixqg"); hck(hipFree(d_xq_i8), "fixqi");
            hck(hipFree(d_scr_grp), "fiscrg"); hck(hipFree(d_scr_i8), "fiscri");
            hck(hipFree(d_out_ref), "fior"); hck(hipFree(d_out_i8), "fioi");
            hck(hipFree(d_start), "fist"); hck(hipFree(d_dst), "fidst"); hck(hipFree(d_tok), "fitok"); hck(hipFree(d_ng), "fing");
        }

        hck(hipFree(d_blobs), "fmblobs");
        hck(hipFree(d_ptrs), "fmptrs");
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool w4s8_e2e = false;
    bool moe_q3km = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--w4s8-e2e") == 0) w4s8_e2e = true;
        if (std::strcmp(argv[i], "--moe-q3km") == 0) moe_q3km = true;
        if (std::strcmp(argv[i], "--hc-bf16") == 0) return bench_hc_bf16();
    }
    hipDeviceProp_t prop{};
    hck(hipGetDeviceProperties(&prop, 0), "props");
    size_t free_b = 0, total_b = 0;
    hck(hipMemGetInfo(&free_b, &total_b), "meminfo");
    std::printf("Device 0: %s (%s), %d CUs, wave=%d, LDS=%zu B, free=%.2f / %.2f GiB\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize,
                prop.sharedMemPerBlock, double(free_b) / (1ull << 30), double(total_b) / (1ull << 30));

    if (w4s8_e2e) {
        bench_w4s8_e2e();
        if (g_failures > 0) {
            std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
            return 1;
        }
        return 0;
    }
    if (moe_q3km) {
        bench_moe_q3km_mi50();
        if (g_failures > 0) {
            std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
            return 1;
        }
        return 0;
    }

    hipblasHandle_t h{};
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "hipblasCreate failed\n");
        return 1;
    }
    hipStream_t st{};
    hck(hipStreamCreate(&st), "stream");
    bench_rocblas_matrix(h);
    bench_q8_0_dense(st);
    bench_w4s8_moe();
    bench_qsa_long_context();
    bench_gdn_chunk();
    bench_moe_q3km_mi50();
    hck(hipStreamDestroy(st), "dstream");
    (void) hipblasDestroy(h);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
