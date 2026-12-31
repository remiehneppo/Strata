// include/strata/kernels/mi50_w4s8.hpp - MI50 (gfx906) native bit-sliced W4A8 packing and v_dot8_i32_i4 kernels.
//
// Opt-in via STRATA_MI50_W4S8=1 (default OFF). Compiled only into STRATA_HIP_GFX906 builds.
//
// Hardware basis (AMD Instinct MI50 / Vega 20, gfx906):
//   - v_dot8_i32_i4 (__builtin_amdgcn_sdot8): 8 signed 4-bit MACs per instruction (~105 TOPS peak, 8x FP32)
//   - v_dot4_i32_i8 (__builtin_amdgcn_sdot4): 4 signed 8-bit MACs per instruction (~52.6 TOPS peak, 4x FP32)
//   - v_dot2_f32_f16 (__builtin_amdgcn_fdot2): 2 FP16 MACs per instruction (~26.3 TFLOPS peak, 2x FP32)
//
// Planar W4S8 weight layout (24 bytes per 32 weights, 16-byte aligned qs + 8-byte aligned float2 meta):
//   qs_plane   [N, K/32] of uint4   (16 bytes per 32 weights: 8 signed 4-bit codes c in [-8, 7] per uint32)
//   meta_plane [N, K/32] of float2  ( 8 bytes per 32 weights: {a_scale, b_bias} in full FP32 to avoid FP16
//                                     subnormal loss on small Q4_K/IQ3_S scales; w_i = a_scale * c_i + b_bias)
//
// Exact bijections into c in [-8, 7]:
//   Q4_K  (type 12): q in [0..15], c = q - 8,       a = d*sc,        b = 8*d*sc - dmin*m
//   IQ3_S (type 21): q odd [-15..15], c = (q-1)/2,  a = 2*d*(1+2ls), b = d*(1+2ls)
//   Q4_0  (type  2): q in [0..15], c = q - 8,       a = d,           b = 0
//   Q4_1  (type  3): q in [0..15], c = q - 8,       a = d,           b = 8*d + m
//
// Split-nibble Q4x2 activation layout (48 bytes per 32 activations: 40 B payload + 8 B padding for 16-byte alignment):
//   q = clamp(round(x / d_x), -120, 119),  d_x = amax / 119.0f
//   q_hi = (q + 8) >> 4   (in [-7, 7])
//   q_lo = q - (q_hi << 4) (in [-8, 7])
//   Exact identity: 16 * q_hi + q_lo == q  (7.91-bit symmetric dynamic range, native sdot8!)
//   Dot product over 32 elements:
//     sum w_i * x_i = d_x * a_scale * ((sdot8(c, q_hi) << 4) + sdot8(c, q_lo)) + b_bias * sum_x
#pragma once

#include <cstdint>

namespace strata::kernels::mi50_w4s8 {

struct alignas(16) Q4x2Block {
    uint32_t a_lo[4];   // 32 signed 4-bit low nibbles  in [-8, 7]
    uint32_t a_hi[4];   // 32 signed 4-bit high nibbles in [-7, 7]
    float d_x;          // activation scale = amax / 119.0f
    float sum_x;        // d_x * sum(q[0..31]) for fused bias/min term
};
static_assert(sizeof(Q4x2Block) == 48, "Q4x2Block must be 48 bytes (16-byte aligned)");

/// Runtime opt-in: 1 for all supported shapes, auto for measured shapes only.
bool enabled() noexcept;
bool use_shape(int type, int64_t T, int64_t N, int64_t K, float beta) noexcept;

/// Quantize [n_rows, n_cols] FP32 activations into [n_rows, n_cols/32] Q4x2Block.
void quantize_f32_to_q4x2(const float* x, int64_t n_rows, int64_t n_cols, Q4x2Block* out, void* stream);

/// Transcode GGUF Q4_K (type 12) matrix [n_out, n_in] to planar W4S8 (n_in % 256 == 0).
void repack_q4k_to_w4s8(const void* w_q4k, int n_out, int n_in,
                        uint32_t* qs_plane, void* meta_float2, void* stream);

/// Transcode GGUF IQ3_S (type 21) matrix [n_out, n_in] to planar W4S8 (n_in % 256 == 0).
void repack_iq3s_to_w4s8(const void* w_iq3s, int n_out, int n_in,
                         uint32_t* qs_plane, void* meta_float2, void* stream);

/// Transcode GGUF Q4_0 (type 2) matrix [n_out, n_in] to planar W4S8 (n_in % 32 == 0).
void repack_q4_0_to_w4s8(const void* w_q4_0, int n_out, int n_in,
                         uint32_t* qs_plane, void* meta_float2, void* stream);

/// Transcode GGUF Q4_1 (type 3) matrix [n_out, n_in] to planar W4S8 (n_in % 32 == 0).
void repack_q4_1_to_w4s8(const void* w_q4_1, int n_out, int n_in,
                         uint32_t* qs_plane, void* meta_float2, void* stream);

/// Wave64 decode/verify GEMV: y[ncols, n_out] = W_w4s8[n_out, n_in] * x_q4x2[ncols, n_in]^T (1 <= ncols <= 8).
void gemv(const uint32_t* qs_plane, const void* meta_float2, const Q4x2Block* x_q4x2,
          float* y, int n_in, int n_out, int ncols, int rows_per_wave, void* stream);

/// Prefill tiled sdot8 GEMM: Y[T, N] (+)= W_w4s8[N, K] * X_q4x2[T, K]^T (beta == 0 or 1).
void gemm(const uint32_t* qs_plane, const void* meta_float2, const Q4x2Block* x_q4x2,
          float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, void* stream);

/// Quantize FP16 [T, K] activations to Q4x2Block [T, K/32] (for Gemm::native integration).
void quantize_f16_to_q4x2(const uint16_t* x_f16, int64_t n_rows, int64_t n_cols, Q4x2Block* out, void* stream);

/// Opt-in helper for Gemm::native(): if STRATA_MI50_W4S8=1 and ggml_type is supported (12/21/2/3),
/// repacks W into scratch (when it fits) and runs sdot8 prefill GEMM. Returns false to fall through.
bool try_prefill_gemm(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                      int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                      void* scratch, int64_t scratch_bytes, void* stream);

/// Opt-in MI50 QSA prompt attention using Wave64 + v_dot2_f32_f16 (STRATA_GFX906_PATTN_FDOT2=1).
/// Supports KV_MODE=1 (int8 K & V) and KV_MODE=3 (int8 K, q4_0 V), HD=256, G=12.
bool qsa_prompt_attn_fdot2_gfx906(const float* q, const int8_t* k_q, const uint16_t* k_scale,
                                  const int8_t* v_q, const uint16_t* v_scale, const uint8_t* v_q4,
                                  const int32_t* page_table, const int32_t* ids, const int32_t* steps,
                                  int n_kv_heads, int page_size, int kv_mode, float scale,
                                  float* attn, int64_t cap, int64_t n_q, void* stream);

}  // namespace strata::kernels::mi50_w4s8
