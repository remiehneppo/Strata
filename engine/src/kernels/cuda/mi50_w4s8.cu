// src/kernels/cuda/mi50_w4s8.cu - MI50 (gfx906) native v_dot8_i32_i4 W4S8 & v_dot2_f32_f16 QSA kernels.
//
// Compiled only when STRATA_HIP_GFX906 is enabled. Opt-in via STRATA_MI50_W4S8=1 / STRATA_GFX906_PATTN_FDOT2=1.
#include "strata/kernels/mi50_w4s8.hpp"

#if defined(STRATA_HIP_GFX906)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::mi50_w4s8 {
namespace {

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef __fp16 fp16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int sdot8(uint32_t a, uint32_t b, int c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_sdot8((int) a, (int) b, c, false);
#else
    int acc = c;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int va = ((int) (a << (28 - 4 * k))) >> 28;
        const int vb = ((int) (b << (28 - 4 * k))) >> 28;
        acc += va * vb;
    }
    return acc;
#endif
}

__device__ __forceinline__ float fdot2(fp16x2 a, fp16x2 b, float c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return c + float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]);
#endif
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ uint32_t pack_s4x8(const int v[8]) {
    uint32_t w = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        w |= (uint32_t(v[k]) & 0xFu) << (4 * k);
    }
    return w;
}

__device__ __forceinline__ void encode_q4x2_subblock(float v, int lane32, Q4x2Block* dst) {
    int nonfinite = isfinite(v) ? 0 : 1;
    float amax = nonfinite ? 0.0f : fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        nonfinite |= __shfl_xor(nonfinite, o, 32);
        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    }
    const float d_x = nonfinite ? NAN : (amax / 119.0f);
    const float inv = (!nonfinite && amax > 0.0f) ? (119.0f / amax) : 0.0f;
    int q = (!nonfinite && amax > 0.0f) ? __float2int_rn(v * inv) : 0;
    q = max(-120, min(119, q));

    // Exact signed 4-bit split: q = 16 * q_hi + q_lo, with q_hi in [-7, 7], q_lo in [-8, 7].
    const int q_hi = (q + 8) >> 4;
    const int q_lo = q - 16 * q_hi;

    // Pack 8 lanes per uint32_t using logical 32-lane shuffles.
    int q_sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q_sum += __shfl_xor(q_sum, o, 32);

    const uint32_t nib_lo = uint32_t(q_lo) & 0xFu;
    const uint32_t nib_hi = uint32_t(q_hi) & 0xFu;
    const int word = lane32 >> 3;
    const int pos = lane32 & 7;
    uint32_t w_lo = nib_lo << (4 * pos);
    uint32_t w_hi = nib_hi << (4 * pos);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        w_lo |= __shfl_xor(w_lo, o, 32);
        w_hi |= __shfl_xor(w_hi, o, 32);
    }
    if (pos == 0) {
        dst->a_lo[word] = w_lo;
        dst->a_hi[word] = w_hi;
    }
    if (lane32 == 0) {
        dst->d_x = d_x;
        dst->sum_x = nonfinite ? NAN : (d_x * float(q_sum));
    }
}

__global__ __launch_bounds__(256)
void quantize_f32_to_q4x2_kernel(const float* __restrict__ x, Q4x2Block* __restrict__ out, int64_t n_blocks) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 5;
    if (blk >= n_blocks) return;
    const int lane32 = int(threadIdx.x) & 31;
    encode_q4x2_subblock(x[blk * 32 + lane32], lane32, out + blk);
}

__global__ __launch_bounds__(256)
void quantize_f16_to_q4x2_kernel(const __half* __restrict__ x, Q4x2Block* __restrict__ out, int64_t n_blocks) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 5;
    if (blk >= n_blocks) return;
    const int lane32 = int(threadIdx.x) & 31;
    encode_q4x2_subblock(__half2float(x[blk * 32 + lane32]), lane32, out + blk);
}

// Each thread repacks one 32-weight sub-block of Q4_K (type 12) -> 4 uint32 + float2{a_scale, b_bias}.
__global__ __launch_bounds__(256)
void repack_q4k_to_w4s8_kernel(const block_q4_K* __restrict__ src,
                               uint32_t* __restrict__ qs_plane,
                               float2* __restrict__ meta_plane,
                               int n_out, int n_in) {
    const int nb = n_in / 32;
    const int n_sb = n_in / 256;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) n_out * nb;
    if (idx >= total) return;
    const int row = int(idx / nb);
    const int sub = int(idx - (int64_t) row * nb);
    const int sb = sub >> 3;
    const int ib = sub & 7;
    const block_q4_K* b = src + (int64_t) row * n_sb + sb;

    const float2 dm = __half22float2(b->dm);
    const float d = dm.x;
    const float dmin = dm.y;
    int sc = 0, mn = 0;
    get_scale_min_k4(ib, b->scales, sc, mn);
    const float a_scale = d * float(sc);
    const float b_bias = 8.0f * a_scale - dmin * float(mn);
    meta_plane[idx] = make_float2(a_scale, b_bias);

    const uint8_t* qs = b->qs + (ib >> 1) * 32;
    const bool hi = (ib & 1) != 0;
    uint32_t* dst = qs_plane + idx * 4;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        int c[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t byte = qs[w * 8 + k];
            const int q = hi ? (byte >> 4) : (byte & 0x0F);
            c[k] = q - 8;
        }
        dst[w] = pack_s4x8(c);
    }
}

// Each thread repacks one 32-weight sub-block of IQ3_S (type 21) -> 4 uint32 + float2{a_scale, b_bias}.
// Every IQ3_S value is odd in [-15, 15], so c = (q - 1) / 2 in [-8, 7] is an exact bijection!
__global__ __launch_bounds__(256)
void repack_iq3s_to_w4s8_kernel(const block_iq3_s* __restrict__ src,
                                uint32_t* __restrict__ qs_plane,
                                float2* __restrict__ meta_plane,
                                int n_out, int n_in) {
    const int nb = n_in / 32;
    const int n_sb = n_in / 256;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) n_out * nb;
    if (idx >= total) return;
    const int row = int(idx / nb);
    const int sub = int(idx - (int64_t) row * nb);
    const int sb = sub >> 3;
    const int ib = sub & 7;
    const block_iq3_s* b = src + (int64_t) row * n_sb + sb;

    const float d = __half2float(b->d);
    const int ls = (b->scales[ib >> 1] >> ((ib & 1) ? 4 : 0)) & 0x0F;
    const float ds = d * float(1 + 2 * ls);
    meta_plane[idx] = make_float2(2.0f * ds, ds);

    uint32_t* dst = qs_plane + idx * 4;
    const int qh = b->qh[ib];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        int c[8];
        const int sg_byte = b->signs[ib * 4 + w];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int l = w * 2 + g;
            const uint32_t gword = iq3s_grid[b->qs[ib * 8 + l] | (((qh >> l) & 1) << 8)];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int mag = int((gword >> (8 * j)) & 0xFFu);   // odd in [1..15]
                const int neg = (sg_byte >> (g * 4 + j)) & 1;
                const int q = neg ? -mag : mag;                    // odd in [-15..15]
                c[g * 4 + j] = (q - 1) >> 1;                       // exact in [-8..7]
            }
        }
        dst[w] = pack_s4x8(c);
    }
}

// Q4_0 and Q4_1 use the same low/high nibble order. Their scale and bias differ.
__device__ __forceinline__ void repack_q4_codes(const uint8_t* qs, uint32_t* dst) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        int c[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            c[k] = int((qs[(w % 2) * 8 + k] >> (4 * (w / 2))) & 0x0F) - 8;
        dst[w] = pack_s4x8(c);
    }
}

__global__ __launch_bounds__(256)
void repack_q4_0_to_w4s8_kernel(const block_q4_0* __restrict__ src,
                                uint32_t* __restrict__ qs_plane,
                                float2* __restrict__ meta_plane,
                                int n_out, int n_in) {
    const int nb = n_in / 32;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) n_out * nb;
    if (idx >= total) return;
    const block_q4_0* b = src + idx;
    const float d = __half2float(b->d);
    meta_plane[idx] = make_float2(d, 0.0f);
    repack_q4_codes(b->qs, qs_plane + idx * 4);
}

__global__ __launch_bounds__(256)
void repack_q4_1_to_w4s8_kernel(const block_q4_1* __restrict__ src,
                                uint32_t* __restrict__ qs_plane,
                                float2* __restrict__ meta_plane,
                                int n_out, int n_in) {
    const int nb = n_in / 32;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) n_out * nb;
    if (idx >= total) return;
    const block_q4_1* b = src + idx;
    const float2 dm = __half22float2(b->dm);
    const float d = dm.x;
    const float m = dm.y;
    meta_plane[idx] = make_float2(d, 8.0f * d + m);
    repack_q4_codes(b->qs, qs_plane + idx * 4);
}

// Wave64 W4S8 decode/verify GEMV:
//   - 1 wavefront (64 lanes) computes R output rows.
//   - 1 lane covers 1 sub-block of 32 weights: single coalesced 16-byte global_load_dwordx4 (NT)!
//   - 4x v_dot8_i32_i4 on a_lo + 4x v_dot8_i32_i4 on a_hi, zero weight unpack instructions.
//   - Zero LDS, zero __syncthreads(), pure 64-lane __shfl_xor(..., 64) reduction.
template<int NCOLS, int R>
__launch_bounds__(256)
__global__ void mi50_w4s8_gemv_wave64_kernel(const uint32_t* __restrict__ qs_plane,
                                             const float2* __restrict__ meta_plane,
                                             const Q4x2Block* __restrict__ x_q4x2,
                                             float* __restrict__ y,
                                             int n_in, int n_out) {
    const int lane = int(threadIdx.x) & 63;
    const int wave = int(threadIdx.x) >> 6;
    const int row0 = (int(blockIdx.x) * 4 + wave) * R;
    if (row0 >= n_out) return;
    const int nb = n_in / 32;
    float acc[NCOLS][R] = {};
    for (int sub = lane; sub < nb; sub += 64) {
        u32x4 alo[NCOLS], ahi[NCOLS];
        float dx[NCOLS], sx[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q4x2Block* xb = x_q4x2 + (int64_t) j * nb + sub;
            alo[j] = *reinterpret_cast<const u32x4*>(xb->a_lo);
            ahi[j] = *reinterpret_cast<const u32x4*>(xb->a_hi);
            dx[j] = xb->d_x;
            sx[j] = xb->sum_x;
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int row = row0 + i;
            if (row < n_out) {
                const int64_t idx = (int64_t) row * nb + sub;
                const u32x4 wv = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qs_plane + idx * 4));
                const float2 ab = meta_plane[idx];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    int lo = 0, hi = 0;
                    lo = sdot8(wv[0], alo[j][0], lo);
                    lo = sdot8(wv[1], alo[j][1], lo);
                    lo = sdot8(wv[2], alo[j][2], lo);
                    lo = sdot8(wv[3], alo[j][3], lo);
                    hi = sdot8(wv[0], ahi[j][0], hi);
                    hi = sdot8(wv[1], ahi[j][1], hi);
                    hi = sdot8(wv[2], ahi[j][2], hi);
                    hi = sdot8(wv[3], ahi[j][3], hi);
                    const float dot = float(16 * hi + lo);
                    acc[j][i] = fmaf(ab.x * dx[j], dot, fmaf(ab.y, sx[j], acc[j][i]));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = acc[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[(int64_t) j * n_out + row0 + i] = v;
        }
    }
}

// Prefill tiled W4S8 GEMM using native v_dot8_i32_i4:
//   - Output tile: 64 rows of X (M/T) x 64 rows of W (N)
//   - Thread block: 16x16 = 256 threads (4 wavefronts), each thread owns a 4x4 output tile
//   - K-stage: 1 sub-block of 32 weights per iteration (super-lean ~3.6 KiB LDS -> max CU occupancy!)
//   - Zero bit-unpacking inside the inner loop: straight uint32_t -> v_dot8_i32_i4.
__global__ __launch_bounds__(256)
void mi50_w4s8_gemm_prefill_kernel(const uint32_t* __restrict__ qs_plane,
                                   const float2* __restrict__ meta_plane,
                                   const Q4x2Block* __restrict__ x_q4x2,
                                   float* __restrict__ Y,
                                   int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    const int64_t bn = (int64_t) blockIdx.x * 64;
    const int64_t bm = (int64_t) blockIdx.y * 64;
    const int tx = threadIdx.x;   // 0..15
    const int ty = threadIdx.y;   // 0..15
    const int tid = ty * 16 + tx; // 0..255
    const int nb = int(K >> 5);

    // Total LDS: 64*5*4 * 3 + 64*4*4 = 3840 + 1024 = 4864 bytes (< 5 KiB -> huge occupancy!).
    __shared__ uint32_t sW[64][5];
    __shared__ uint32_t sAlo[64][5];
    __shared__ uint32_t sAhi[64][5];
    __shared__ float sWa[64], sWb[64];
    __shared__ float sXd[64], sXs[64];

    float acc[4][4] = {};
    const int r_load = tid >> 2;   // 0..63
    const int c_load = tid & 3;    // 0..3
    const int64_t m_row = bm + r_load;
    const int64_t n_row = bn + r_load;

    for (int sub = 0; sub < nb; ++sub) {
        if (n_row < N) {
            const int64_t widx = n_row * nb + sub;
            sW[r_load][c_load] = qs_plane[widx * 4 + c_load];
            if (c_load == 0) {
                const float2 ab = meta_plane[widx];
                sWa[r_load] = ab.x;
                sWb[r_load] = ab.y;
            }
        } else {
            sW[r_load][c_load] = 0u;
            if (c_load == 0) { sWa[r_load] = 0.0f; sWb[r_load] = 0.0f; }
        }
        if (m_row < T) {
            const Q4x2Block* xb = x_q4x2 + m_row * nb + sub;
            sAlo[r_load][c_load] = xb->a_lo[c_load];
            sAhi[r_load][c_load] = xb->a_hi[c_load];
            if (c_load == 0) {
                sXd[r_load] = xb->d_x;
                sXs[r_load] = xb->sum_x;
            }
        } else {
            sAlo[r_load][c_load] = 0u;
            sAhi[r_load][c_load] = 0u;
            if (c_load == 0) { sXd[r_load] = 0.0f; sXs[r_load] = 0.0f; }
        }
        __syncthreads();

        int lo[4][4] = {};
        int hi[4][4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t al0 = sAlo[ty * 4 + 0][k], al1 = sAlo[ty * 4 + 1][k];
            const uint32_t al2 = sAlo[ty * 4 + 2][k], al3 = sAlo[ty * 4 + 3][k];
            const uint32_t ah0 = sAhi[ty * 4 + 0][k], ah1 = sAhi[ty * 4 + 1][k];
            const uint32_t ah2 = sAhi[ty * 4 + 2][k], ah3 = sAhi[ty * 4 + 3][k];
            const uint32_t b0 = sW[tx * 4 + 0][k], b1 = sW[tx * 4 + 1][k];
            const uint32_t b2 = sW[tx * 4 + 2][k], b3 = sW[tx * 4 + 3][k];
            lo[0][0] = sdot8(al0, b0, lo[0][0]); lo[0][1] = sdot8(al0, b1, lo[0][1]);
            lo[0][2] = sdot8(al0, b2, lo[0][2]); lo[0][3] = sdot8(al0, b3, lo[0][3]);
            lo[1][0] = sdot8(al1, b0, lo[1][0]); lo[1][1] = sdot8(al1, b1, lo[1][1]);
            lo[1][2] = sdot8(al1, b2, lo[1][2]); lo[1][3] = sdot8(al1, b3, lo[1][3]);
            lo[2][0] = sdot8(al2, b0, lo[2][0]); lo[2][1] = sdot8(al2, b1, lo[2][1]);
            lo[2][2] = sdot8(al2, b2, lo[2][2]); lo[2][3] = sdot8(al2, b3, lo[2][3]);
            lo[3][0] = sdot8(al3, b0, lo[3][0]); lo[3][1] = sdot8(al3, b1, lo[3][1]);
            lo[3][2] = sdot8(al3, b2, lo[3][2]); lo[3][3] = sdot8(al3, b3, lo[3][3]);

            hi[0][0] = sdot8(ah0, b0, hi[0][0]); hi[0][1] = sdot8(ah0, b1, hi[0][1]);
            hi[0][2] = sdot8(ah0, b2, hi[0][2]); hi[0][3] = sdot8(ah0, b3, hi[0][3]);
            hi[1][0] = sdot8(ah1, b0, hi[1][0]); hi[1][1] = sdot8(ah1, b1, hi[1][1]);
            hi[1][2] = sdot8(ah1, b2, hi[1][2]); hi[1][3] = sdot8(ah1, b3, hi[1][3]);
            hi[2][0] = sdot8(ah2, b0, hi[2][0]); hi[2][1] = sdot8(ah2, b1, hi[2][1]);
            hi[2][2] = sdot8(ah2, b2, hi[2][2]); hi[2][3] = sdot8(ah2, b3, hi[2][3]);
            hi[3][0] = sdot8(ah3, b0, hi[3][0]); hi[3][1] = sdot8(ah3, b1, hi[3][1]);
            hi[3][2] = sdot8(ah3, b2, hi[3][2]); hi[3][3] = sdot8(ah3, b3, hi[3][3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xd = sXd[ty * 4 + i];
            const float xs = sXs[ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float wa = sWa[tx * 4 + j];
                const float wb = sWb[tx * 4 + j];
                const float dot = float(16 * hi[i][j] + lo[i][j]);
                acc[i][j] = fmaf(xd * wa, dot, fmaf(xs, wb, acc[i][j]));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = bm + ty * 4 + i;
        if (m >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t n = bn + tx * 4 + j;
            if (n >= N) continue;
            const int64_t oi = m * ldy + n;
            Y[oi] = (beta == 0.0f) ? acc[i][j] : (acc[i][j] + beta * Y[oi]);
        }
    }
}

template<int NCOLS>
void launch_gemv_nc(const uint32_t* qs, const float2* meta, const Q4x2Block* x, float* y,
                    int n_in, int n_out, int rpw, hipStream_t s) {
    if (rpw == 4) {
        const unsigned grid = unsigned((n_out + 15) / 16);
        mi50_w4s8_gemv_wave64_kernel<NCOLS, 4><<<grid, 256, 0, s>>>(qs, meta, x, y, n_in, n_out);
    } else if (rpw == 2) {
        const unsigned grid = unsigned((n_out + 7) / 8);
        mi50_w4s8_gemv_wave64_kernel<NCOLS, 2><<<grid, 256, 0, s>>>(qs, meta, x, y, n_in, n_out);
    } else {
        const unsigned grid = unsigned((n_out + 3) / 4);
        mi50_w4s8_gemv_wave64_kernel<NCOLS, 1><<<grid, 256, 0, s>>>(qs, meta, x, y, n_in, n_out);
    }
}

__device__ __forceinline__ float clamp_f16(float x) {
    if (isnan(x)) return x;
    return fmaxf(-65504.0f, fminf(65504.0f, x));
}

// ---- Wave64 v_dot2_f32_f16 QSA prompt attention for gfx906 (G=12, HD=256, KV_MODE=1 int8 or 3 k8v4) ----
template<int KV_MODE>
__global__ __launch_bounds__(256)
void qsa_prompt_attn_fdot2_kernel(const float* __restrict__ q,
                                  const int8_t* __restrict__ k_q, const uint16_t* __restrict__ k_scale,
                                  const int8_t* __restrict__ v_q, const uint16_t* __restrict__ v_scale,
                                  const uint8_t* __restrict__ v_q4,
                                  const int32_t* __restrict__ page_table,
                                  const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ steps,
                                  int n_kv_heads, int page_size, float scale,
                                  float* __restrict__ attn, int64_t cap) {
    // Split the twelve query heads across three blocks. Each lane keeps
    // its four pairs of packed query vectors live across the whole KV scan.
    constexpr int G = 4, HD = 256, KV_Q8_GRP = 64;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int n_ids = min((int) cap, steps[qi * 4 + 3]);
    const int64_t offset = ((int64_t(qi) * n_kv_heads + kvh) * 12 + blockIdx.z * G) * HD;
    fp16x2 qa[G], qb[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float* x = q + offset + h * HD + lane * 4;
        qa[h] = {(__fp16) clamp_f16(x[0]), (__fp16) clamp_f16(x[1])};
        qb[h] = {(__fp16) clamp_f16(x[2]), (__fp16) clamp_f16(x[3])};
    }

    // Each wave processes 1 cell per step (64 lanes x 4 dims = 256) using fdot2 for Q.K,
    // accumulates its own partial online softmax over its assigned cells, and merges at the end.
    float m_w[G];
    float l_w[G];
    float acc_w[G][4];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        m_w[h] = -3.402823466e+38f;
        l_w[h] = 0.0f;
        acc_w[h][0] = acc_w[h][1] = acc_w[h][2] = acc_w[h][3] = 0.0f;
    }

    const int32_t* q_ids = ids + (int64_t) qi * cap;
    for (int c = wave; c < n_ids; c += 4) {
        const int cell = __ldg(q_ids + c);
        const int64_t page = (int64_t) __ldg(page_table + cell / page_size);
        if (page < 0) continue;
        const int64_t row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);

        // Load 4 int8 K elements per lane (64 lanes * 4 = 256) and convert to 2x fp16x2 scaled by k_scale.
        const int d0 = lane * 4;
        const int8_t* kp = k_q + row * HD + d0;
        const float ksc = __half2float(__ushort_as_half(__ldg(k_scale + row * (HD / KV_Q8_GRP) + (d0 / KV_Q8_GRP))));
        fp16x2 k0 = {(__fp16) clamp_f16(float(kp[0]) * ksc), (__fp16) clamp_f16(float(kp[1]) * ksc)};
        fp16x2 k1 = {(__fp16) clamp_f16(float(kp[2]) * ksc), (__fp16) clamp_f16(float(kp[3]) * ksc)};

        // Load 4 V elements per lane.
        float v0, v1, v2, v3;
        if constexpr (KV_MODE == 1) {
            const int8_t* vp = v_q + row * HD + d0;
            const float vsc = __half2float(__ushort_as_half(__ldg(v_scale + row * (HD / KV_Q8_GRP) + (d0 / KV_Q8_GRP))));
            v0 = float(vp[0]) * vsc;
            v1 = float(vp[1]) * vsc;
            v2 = float(vp[2]) * vsc;
            v3 = float(vp[3]) * vsc;
        } else {
            // Q4_0 V block (32 values per 18-byte block)
            constexpr int BYTES = (HD / 32) * 18;
            const int blk = d0 >> 5;
            const int rem = d0 & 31;
            const uint8_t* bp = v_q4 + row * BYTES + blk * 18;
            const uint16_t d_raw = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
            const float vd = __half2float(__ushort_as_half(d_raw));
            const uint8_t* qs = bp + 2;
            const int j = (rem < 16) ? rem : (rem - 16);
            const int shift = (rem < 16) ? 0 : 4;
            v0 = float(int((qs[j + 0] >> shift) & 0x0F) - 8) * vd;
            v1 = float(int((qs[j + 1] >> shift) & 0x0F) - 8) * vd;
            v2 = float(int((qs[j + 2] >> shift) & 0x0F) - 8) * vd;
            v3 = float(int((qs[j + 3] >> shift) & 0x0F) - 8) * vd;
        }

        // Interleave heads so the next shuffle can issue before the previous
        // head's result is ready. Preserve the original XOR reduction order.
        float dot[G];
#pragma unroll
        for (int h = 0; h < G; ++h)
            dot[h] = fdot2(qb[h], k1, fdot2(qa[h], k0, 0.0f));
#pragma unroll
        for (int off = 32; off >= 16; off >>= 1) {
#pragma unroll
            for (int h = 0; h < G; ++h)
                dot[h] += __shfl_xor(dot[h], off, 64);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            // Rotate each 16-lane row by eight, then XOR the remaining
            // three bits within that row (quad permutations for 2 and 1).
            float x = dot[h];
            x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 15, 15, false));
            x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (4 << 10) | 31));
            x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
            x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
            const float sc = x * scale;
            const float m_new = fmaxf(m_w[h], sc);
            // One exponent is always zero after subtracting the maximum.
            const float rescale = __expf(-fabsf(m_w[h] - sc));
            const float alpha = sc > m_w[h] ? rescale : 1.0f;
            const float p = sc > m_w[h] ? 1.0f : rescale;
            l_w[h] = l_w[h] * alpha + p;
            m_w[h] = m_new;
            acc_w[h][0] = fmaf(p, v0, acc_w[h][0] * alpha);
            acc_w[h][1] = fmaf(p, v1, acc_w[h][1] * alpha);
            acc_w[h][2] = fmaf(p, v2, acc_w[h][2] * alpha);
            acc_w[h][3] = fmaf(p, v3, acc_w[h][3] * alpha);
        }
    }

    // Merge the 4 wavefronts' online softmax states in LDS, one output head per wave.
    __shared__ float sm_w[G][4], sl_w[G][4];
    __shared__ float partial[G][4][4][64];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        if (lane == 0) {
            sm_w[h][wave] = m_w[h];
            sl_w[h][wave] = l_w[h];
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float m = fmaxf(fmaxf(sm_w[h][0], sm_w[h][1]), fmaxf(sm_w[h][2], sm_w[h][3]));
        const float factor = l_w[h] > 0.0f ? __expf(m_w[h] - m) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) partial[h][wave][k][lane] = acc_w[h][k] * factor;
    }
    __syncthreads();
    const float m = fmaxf(fmaxf(sm_w[wave][0], sm_w[wave][1]), fmaxf(sm_w[wave][2], sm_w[wave][3]));
    float denom = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w)
        denom += sl_w[wave][w] > 0.0f ? sl_w[wave][w] * __expf(sm_w[wave][w] - m) : 0.0f;
    const float inv = denom > 0 ? 1.0f / denom : 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float sum = partial[wave][0][k][lane] + partial[wave][1][k][lane] +
                          partial[wave][2][k][lane] + partial[wave][3][k][lane];
        attn[offset + wave * HD + lane * 4 + k] = sum * inv;
    }
}

}  // namespace

enum class PrefillMode { Off, Tuned, All };

static PrefillMode prefill_mode() noexcept {
    static const PrefillMode mode = [] {
        const char* v = std::getenv("STRATA_MI50_W4S8");
        if (v && std::strcmp(v, "auto") == 0) return PrefillMode::Tuned;
        return v && std::strcmp(v, "1") == 0 ? PrefillMode::All : PrefillMode::Off;
    }();
    return mode;
}

bool enabled() noexcept {
    return prefill_mode() != PrefillMode::Off;
}

bool use_shape(int type, int64_t T, int64_t N, int64_t K, float beta) noexcept {
    // Include activation packing and weight repacking in the crossover.
    // Only the measured Q4_K shape won at T=256. Keep other shapes native.
    const auto mode = prefill_mode();
    return mode == PrefillMode::All ||
           (mode == PrefillMode::Tuned && type == 12 && T == 256 && N == 640 && K == 2560 && beta == 0.0f);
}

void quantize_f32_to_q4x2(const float* x, int64_t n_rows, int64_t n_cols, Q4x2Block* out, void* stream) {
    if (n_rows <= 0 || n_cols <= 0 || (n_cols % 32) != 0) return;
    const int64_t n_blocks = n_rows * (n_cols / 32);
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);
    quantize_f32_to_q4x2_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(x, out, n_blocks);
}

void quantize_f16_to_q4x2(const uint16_t* x_f16, int64_t n_rows, int64_t n_cols, Q4x2Block* out, void* stream) {
    if (n_rows <= 0 || n_cols <= 0 || (n_cols % 32) != 0) return;
    const int64_t n_blocks = n_rows * (n_cols / 32);
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);
    quantize_f16_to_q4x2_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(
        reinterpret_cast<const __half*>(x_f16), out, n_blocks);
}

void repack_q4k_to_w4s8(const void* w_q4k, int n_out, int n_in,
                        uint32_t* qs_plane, void* meta_float2, void* stream) {
    const int64_t total = (int64_t) n_out * (n_in / 32);
    if (total <= 0 || (n_in % 256) != 0) return;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    repack_q4k_to_w4s8_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(
        static_cast<const block_q4_K*>(w_q4k), qs_plane, static_cast<float2*>(meta_float2), n_out, n_in);
}

void repack_iq3s_to_w4s8(const void* w_iq3s, int n_out, int n_in,
                         uint32_t* qs_plane, void* meta_float2, void* stream) {
    const int64_t total = (int64_t) n_out * (n_in / 32);
    if (total <= 0 || (n_in % 256) != 0) return;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    repack_iq3s_to_w4s8_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(
        static_cast<const block_iq3_s*>(w_iq3s), qs_plane, static_cast<float2*>(meta_float2), n_out, n_in);
}

void repack_q4_0_to_w4s8(const void* w_q4_0, int n_out, int n_in,
                         uint32_t* qs_plane, void* meta_float2, void* stream) {
    const int64_t total = (int64_t) n_out * (n_in / 32);
    if (total <= 0 || (n_in % 32) != 0) return;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    repack_q4_0_to_w4s8_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(
        static_cast<const block_q4_0*>(w_q4_0), qs_plane, static_cast<float2*>(meta_float2), n_out, n_in);
}

void repack_q4_1_to_w4s8(const void* w_q4_1, int n_out, int n_in,
                         uint32_t* qs_plane, void* meta_float2, void* stream) {
    const int64_t total = (int64_t) n_out * (n_in / 32);
    if (total <= 0 || (n_in % 32) != 0) return;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    repack_q4_1_to_w4s8_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(
        static_cast<const block_q4_1*>(w_q4_1), qs_plane, static_cast<float2*>(meta_float2), n_out, n_in);
}

void gemv(const uint32_t* qs_plane, const void* meta_float2, const Q4x2Block* x_q4x2,
          float* y, int n_in, int n_out, int ncols, int rows_per_wave, void* stream) {
    if (n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % 32) != 0) return;
    const int rpw = (rows_per_wave == 4 || rows_per_wave == 2) ? rows_per_wave : 1;
    const hipStream_t cs = (hipStream_t) stream;
    const auto* meta = static_cast<const float2*>(meta_float2);
    switch (ncols) {
        case 1: launch_gemv_nc<1>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 2: launch_gemv_nc<2>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 3: launch_gemv_nc<3>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 4: launch_gemv_nc<4>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 5: launch_gemv_nc<5>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 6: launch_gemv_nc<6>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 7: launch_gemv_nc<7>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        case 8: launch_gemv_nc<8>(qs_plane, meta, x_q4x2, y, n_in, n_out, rpw, cs); break;
        default: {
            const int nb = n_in / 32;
            for (int c = 0; c < ncols; c += 8) {
                const int nc = std::min(8, ncols - c);
                gemv(qs_plane, meta_float2, x_q4x2 + (int64_t) c * nb, y + (int64_t) c * n_out,
                     n_in, n_out, nc, rpw, stream);
            }
        }
    }
}

void gemm(const uint32_t* qs_plane, const void* meta_float2, const Q4x2Block* x_q4x2,
          float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) return;
    const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64));
    const dim3 block(16, 16);
    mi50_w4s8_gemm_prefill_kernel<<<grid, block, 0, (hipStream_t) stream>>>(
        qs_plane, static_cast<const float2*>(meta_float2), x_q4x2, Y, T, N, K, ldy > 0 ? ldy : N, beta);
}

bool try_prefill_gemm(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                      int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                      void* scratch, int64_t scratch_bytes, void* stream) {
    if (!use_shape(ggml_type, T, N, K, beta) || scratch == nullptr || scratch_bytes <= 0 || T < 32 || N <= 0 || K <= 0 || (K % 32) != 0)
        return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    const bool ok_type = (ggml_type == 12 && (K % 256) == 0) ||
                         (ggml_type == 21 && (K % 256) == 0) ||
                         (ggml_type == 2) || (ggml_type == 3);
    if (!ok_type) return false;

    const int64_t nb = K / 32;
    const size_t x_bytes = ((size_t) T * nb * sizeof(Q4x2Block) + 255u) & ~size_t(255u);
    const size_t qs_bytes = ((size_t) N * nb * 16u + 255u) & ~size_t(255u);
    const size_t meta_bytes = ((size_t) N * nb * sizeof(float2) + 255u) & ~size_t(255u);
    if (x_bytes + qs_bytes + meta_bytes > (size_t) scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    auto* x_q4x2 = reinterpret_cast<Q4x2Block*>(base);
    auto* qs_plane = reinterpret_cast<uint32_t*>(base + x_bytes);
    auto* meta_plane = reinterpret_cast<float2*>(base + x_bytes + qs_bytes);

    static thread_local bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr, "strata prefill: MI50 W4S8 native v_dot8_i32_i4 active\n");
    }
    quantize_f16_to_q4x2(X_f16, T, K, x_q4x2, stream);
    if (ggml_type == 12) repack_q4k_to_w4s8(W_blocks, (int) N, (int) K, qs_plane, meta_plane, stream);
    else if (ggml_type == 21) repack_iq3s_to_w4s8(W_blocks, (int) N, (int) K, qs_plane, meta_plane, stream);
    else if (ggml_type == 2) repack_q4_0_to_w4s8(W_blocks, (int) N, (int) K, qs_plane, meta_plane, stream);
    else repack_q4_1_to_w4s8(W_blocks, (int) N, (int) K, qs_plane, meta_plane, stream);
    gemm(qs_plane, meta_plane, x_q4x2, Y, T, N, K, ldy, beta, stream);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "strata prefill: MI50 W4S8 launch failed: %s\n", hipGetErrorString(err));
        std::exit(1);
    }
    return true;
}

bool qsa_prompt_attn_fdot2_gfx906(const float* q, const int8_t* k_q, const uint16_t* k_scale,
                                  const int8_t* v_q, const uint16_t* v_scale, const uint8_t* v_q4,
                                  const int32_t* page_table, const int32_t* ids, const int32_t* steps,
                                  int n_kv_heads, int page_size, int kv_mode, float scale,
                                  float* attn, int64_t cap, int64_t n_q, void* stream) {
    if (n_q <= 0 || cap <= 0 || n_kv_heads <= 0 || page_size <= 0 || !q || !k_q || !k_scale || !page_table || !ids || !steps || !attn)
        return false;
    if (kv_mode != 1 && kv_mode != 3) return false;
    if (kv_mode == 1 && (!v_q || !v_scale)) return false;
    if (kv_mode == 3 && !v_q4) return false;
    const dim3 grid((unsigned) n_q, (unsigned) n_kv_heads, 3);
    const hipStream_t cs = (hipStream_t) stream;
    if (kv_mode == 1) {
        qsa_prompt_attn_fdot2_kernel<1><<<grid, 256, 0, cs>>>(
            q, k_q, k_scale, v_q, v_scale, nullptr, page_table, ids, steps, n_kv_heads, page_size, scale, attn, cap);
    } else {
        qsa_prompt_attn_fdot2_kernel<3><<<grid, 256, 0, cs>>>(
            q, k_q, k_scale, nullptr, nullptr, v_q4, page_table, ids, steps, n_kv_heads, page_size, scale, attn, cap);
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::kernels::mi50_w4s8

#endif  // STRATA_HIP_GFX906
