// Spark-X2.6-4B Live Apple M1 Max Metal Engine:
//   Fused Stateless Register-Decoded IH-4 (H_64 + simd_shuffle_up),
//   Materialized IH-4 Unpack Control,
//   Fused Nibble-Packed LUT4 (S63), Online Register-Only FWHT-64 & Zero-TGEM FWHT-512 + D_512,
//   Optional Sparse Peel2 Residual, Dense BF16, and Tied W8 Group-64 LM-Head.
//
// Builds cleanly in both -DHAVE_M1MAX_SENSE=0 (portable) and -DHAVE_M1MAX_SENSE=1 (full telemetry).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <mach/mach_time.h>

#if defined(HAVE_M1MAX_SENSE) && HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#endif

static const uint32_t IH4_SEED = 0x9E375A5Au & 0x3FFFFu;
static const uint32_t IH4_M0[4] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu};
static const uint32_t IH4_M1[4] = {0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u};

static const float S63_F32[16] = {
    -2.62109375f, -1.9951171875f, -1.5615234375f, -1.2109375f,
    -0.90673828125f, -0.63037109375f, -0.37109375f, -0.1224365234375f,
     0.1224365234375f,  0.37109375f,  0.63037109375f,  0.90673828125f,
     1.2109375f,  1.5615234375f,  1.9951171875f,  2.62109375f
};

[[maybe_unused]] static inline double now_us() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * ((double)tb.numer / (double)tb.denom) * 1e-3;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (uint16_t)((u >> 16) | ((u & 0xFFFFu) ? 1u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2);
    return (float)h;
}

// Host exact IH-4 reference decoder (mirrors spark_spheremap.py::torch_decode bit-for-bit)
static void ih4_decode_group_host(const uint8_t *coarse16, const uint8_t *fine16,
                                  uint16_t scale_f16, bool rotate, double out64[64]) {
    int32_t code[64];
    for (int s = 0; s < 16; ++s) {
        uint32_t lo = coarse16[s];
        uint32_t mid = (s >= 1) ? (uint32_t)coarse16[s - 1] : (IH4_SEED & 255u);
        uint32_t hi = (s >= 2) ? ((uint32_t)coarse16[s - 2] & 3u)
                               : ((s == 1) ? (IH4_SEED & 3u) : ((IH4_SEED >> 8) & 3u));
        uint32_t state = (hi << 16) | (mid << 8) | lo;
        uint32_t ph = (uint32_t)s & 3u;
        uint32_t a = state * IH4_M0[ph];
        uint32_t rot = ((state >> 7) | (state << 11)) & 0x3FFFFu;
        uint32_t b = rot * IH4_M1[ph];
        uint32_t sums = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu)
                      + (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        uint32_t fn = fine16[s];
        for (int j = 0; j < 4; ++j) {
            int32_t c_val = (int32_t)((sums >> (8 * j)) & 255u) - 30;
            int32_t f_val = (int32_t)((fn >> (2 * j)) & 3u);
            code[s * 4 + j] = 2 * c_val + 10 * f_val - 15;
        }
    }
    if (rotate) {
        for (int stride = 1; stride < 64; stride <<= 1) {
            int32_t tmp[64];
            for (int l = 0; l < 64; ++l) {
                tmp[l] = ((l & stride) ? -code[l] : code[l]) + code[l ^ stride];
            }
            std::memcpy(code, tmp, sizeof(code));
        }
    }
    float sc_f = f16_to_f32(scale_f16);
    float mult_f = (sc_f > 0.0f) ? (sc_f * (rotate ? 0.0065f : 0.052f)) : 0.0f;
    for (int i = 0; i < 64; ++i) {
        out64[i] = (double)((float)code[i] * mult_f);
    }
}

static void fwht_host_f64(double *v, uint32_t n) {
    for (uint32_t stride = 1; stride < n; stride <<= 1) {
        for (uint32_t i = 0; i < n; i += 2 * stride) {
            for (uint32_t j = 0; j < stride; ++j) {
                double a = v[i + j];
                double b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
}

static uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_sym(uint32_t &s) {
    return ((float)(xorshift32(s) & 0xFFFFu) / 32768.0f) - 1.0f;
}

// ============================================================================
// Metal Shaders (Apple7 M1 Max)
// ============================================================================
static NSString *const kSparkMetalSource = @R"METAL(
#include <metal_stdlib>
using namespace metal;

constant uint IH4_M0_C[4] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu};
constant uint IH4_M1_C[4] = {0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u};
constant uint IH4_SEED_C  = 0x9E375A5Au & 0x3FFFFu;

constant half S63_H[16] = {
    half(-2.62109375h), half(-1.9951171875h), half(-1.5615234375h), half(-1.2109375h),
    half(-0.90673828125h), half(-0.63037109375h), half(-0.37109375h), half(-0.1224365234375h),
    half( 0.1224365234375h), half( 0.37109375h), half( 0.63037109375h), half( 0.90673828125h),
    half( 1.2109375h), half( 1.5615234375h), half( 1.9951171875h), half( 2.62109375h)
};

// 1. Online register-only 6-stage Sylvester FWHT-64 (+ optional diagonal + scale)
//    32 SIMD lanes x 2 floats = 64 elements. 0 B TGEM, 0 threadgroup_barrier.
kernel void fwht64_vec(
    device const float *x_in   [[buffer(0)]],
    device const float *diag   [[buffer(1)]],
    device float *x_out        [[buffer(2)]],
    constant uint &K           [[buffer(3)]],
    constant uint &use_diag    [[buffer(4)]],
    constant float &scale      [[buffer(5)]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint base = tg_id * 64u + lane * 2u;
    if (base + 1u >= K) return;
    float a = x_in[base];
    float b = x_in[base + 1u];
    if (use_diag != 0u) {
        a *= diag[base];
        b *= diag[base + 1u];
    }
    // Stage 0 (stride 1, thread-local)
    float t0 = a + b;
    float t1 = a - b;
    a = t0; b = t1;
    // Stages 1..5 (strides 2, 4, 8, 16, 32 via simd_shuffle_xor on lane)
    for (uint sh = 1u; sh <= 16u; sh <<= 1u) {
        float pa = simd_shuffle_xor(a, sh);
        float pb = simd_shuffle_xor(b, sh);
        bool neg = (lane & sh) != 0u;
        a = (neg ? -a : a) + pa;
        b = (neg ? -b : b) + pb;
    }
    x_out[base]      = a * scale;
    x_out[base + 1u] = b * scale;
}

// 2. Zero-TGEM register-only 9-stage Sylvester FWHT-512 + Rademacher Diagonal D_512
//    32 SIMD lanes x 16 floats = 512 elements.
//    Stages 0..3 (strides 1, 2, 4, 8): thread-local in float r[16].
//    Stages 4..8 (strides 16, 32, 64, 128, 256): 5 simd_shuffle_xor passes.
//    0 B threadgroup memory, 0 barriers, 0 bank conflicts.
kernel void fwht512_diag_vec(
    device const float *x_in   [[buffer(0)]],
    device const float *diag   [[buffer(1)]],
    device float *x_out        [[buffer(2)]],
    constant uint &K           [[buffer(3)]],
    constant uint &use_diag    [[buffer(4)]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint base = tg_id * 512u + lane * 16u;
    if (base + 15u >= K) return;
    float r[16];
    for (uint i = 0u; i < 16u; ++i) {
        float v = x_in[base + i];
        if (use_diag != 0u) v *= diag[base + i];
        r[i] = v;
    }
    // Local stages 0..3: strides 1, 2, 4, 8
    for (uint stride = 1u; stride < 16u; stride <<= 1u) {
        for (uint i = 0u; i < 16u; i += 2u * stride) {
            for (uint j = 0u; j < stride; ++j) {
                float u = r[i + j];
                float v = r[i + j + stride];
                r[i + j]          = u + v;
                r[i + j + stride] = u - v;
            }
        }
    }
    // SIMD stages 4..8: strides 16, 32, 64, 128, 256 across 32 lanes
    for (uint sh = 1u; sh <= 16u; sh <<= 1u) {
        bool neg = (lane & sh) != 0u;
        for (uint i = 0u; i < 16u; ++i) {
            float p = simd_shuffle_xor(r[i], sh);
            r[i] = (neg ? -r[i] : r[i]) + p;
        }
    }
    const float inv_sqrt512 = 0.04419417382415922f; // 1 / (16 * sqrt(2))
    for (uint i = 0u; i < 16u; ++i) {
        x_out[base + i] = r[i] * inv_sqrt512;
    }
}

// 3. Dense BF16 GEMV baseline (2.0 B/weight, exact IEEE-754 BF16 bit-shift)
//    4 SIMDgroups per threadgroup (128 threads) = 4 output rows per TG.
kernel void gemv_bf16(
    device const ushort4 *W_bf16 [[buffer(0)]],
    device const float4  *x_f4   [[buffer(1)]],
    device float         *y_out  [[buffer(2)]],
    constant uint &R             [[buffer(3)]],
    constant uint &K             [[buffer(4)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= R) return;
    uint k4 = K >> 2u;
    device const ushort4 *wrow = W_bf16 + (ulong)row * (ulong)k4;
    float acc = 0.0f;
    for (uint idx = lane; idx < k4; idx += 32u) {
        ushort4 h = wrow[idx];
        float4 w = float4(
            as_type<float>(uint(h.x) << 16u),
            as_type<float>(uint(h.y) << 16u),
            as_type<float>(uint(h.z) << 16u),
            as_type<float>(uint(h.w) << 16u)
        );
        acc += dot(w, x_f4[idx]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y_out[row] = acc;
}

// 4. TRUE FUSED Stateless Register-Decoded IH-4 GEMV (4.25 bpw, zero weight materialization!)
//    x_h64 is pre-transformed by unnormalized fwht64_vec(x).
//    Vectorized 4-step-per-lane uint32 loads:
//      4 lanes = 1 full 64-group (phases 0,1,2,3 hardcoded at compile time!).
//      1 SIMDgroup (32 lanes) processes 8 full 64-groups (512 weights) per iteration.
//      Only ONE simd_shuffle_up(c4, 1) per 16 weights (8x fewer shuffles, 128 B coalesced loads).
inline float ih4_step_dot(uint state, uint m0, uint m1, uint fn_byte, float4 xv) {
    uint a = state * m0;
    uint rot = ((state >> 7u) | (state << 11u)) & 0x3FFFFu;
    uint b = rot * m1;
    uint sums = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu)
              + (b & 0x0F0F0F0Fu) + ((b >> 4u) & 0x0F0F0F0Fu);
    int c0 = 2 * (int((sums       ) & 255u) - 30) + 10 * int((fn_byte       ) & 3u) - 15;
    int c1 = 2 * (int((sums >>  8u) & 255u) - 30) + 10 * int((fn_byte >>  2u) & 3u) - 15;
    int c2 = 2 * (int((sums >> 16u) & 255u) - 30) + 10 * int((fn_byte >>  4u) & 3u) - 15;
    int c3 = 2 * (int((sums >> 24u) & 255u) - 30) + 10 * int((fn_byte >>  6u) & 3u) - 15;
    return xv.x * float(c0) + xv.y * float(c1) + xv.z * float(c2) + xv.w * float(c3);
}

kernel void gemv_ih4_fused(
    device const uint   *coarse_u32 [[buffer(0)]],
    device const uint   *fine_u32   [[buffer(1)]],
    device const half   *scales_h   [[buffer(2)]],
    device const float4 *x_h64_f4   [[buffer(3)]],
    device float        *y_out      [[buffer(4)]],
    constant uint &R                [[buffer(5)]],
    constant uint &K                [[buffer(6)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= R) return;
    uint n_groups = K >> 6u;
    uint g_in_wave = lane >> 2u; // 0..7
    uint q         = lane & 3u;  // 0..3 -> steps 4*q + {0,1,2,3}

    ulong row_u32    = (ulong)row * (ulong)(n_groups * 4u);
    ulong row_groups = (ulong)row * (ulong)n_groups;
    device const uint *c_row = coarse_u32 + row_u32;
    device const uint *f_row = fine_u32   + row_u32;
    device const half *s_row = scales_h   + row_groups;

    float acc = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 8u) {
        uint g = g_base + g_in_wave;
        bool valid = (g < n_groups);
        uint u_idx = g * 4u + q;
        uint c4 = valid ? c_row[u_idx] : 0u;
        uint prev_c4 = simd_shuffle_up(c4, 1);
        if (valid) {
            uint f4 = f_row[u_idx];
            uint b0 =  c4        & 255u;
            uint b1 = (c4 >>  8u) & 255u;
            uint b2 = (c4 >> 16u) & 255u;
            uint b3 = (c4 >> 24u) & 255u;
            uint mid0 = (q == 0u) ? (IH4_SEED_C & 255u) : ((prev_c4 >> 24u) & 255u);
            uint hi0  = (q == 0u) ? ((IH4_SEED_C >> 8u) & 3u) : ((prev_c4 >> 16u) & 3u);
            uint hi1  = (q == 0u) ? (IH4_SEED_C & 3u) : (mid0 & 3u);

            uint st0 = (hi0 << 16u) | (mid0 << 8u) | b0;
            uint st1 = (hi1 << 16u) | (b0   << 8u) | b1;
            uint st2 = ((b0 & 3u) << 16u) | (b1 << 8u) | b2;
            uint st3 = ((b1 & 3u) << 16u) | (b2 << 8u) | b3;

            uint x_base = u_idx * 4u;
            float g_dot =
                ih4_step_dot(st0, 0x6A09E667u, 0x510E527Fu,  f4        & 255u, x_h64_f4[x_base + 0u]) +
                ih4_step_dot(st1, 0xBB67AE85u, 0x9B05688Du, (f4 >>  8u) & 255u, x_h64_f4[x_base + 1u]) +
                ih4_step_dot(st2, 0x3C6EF373u, 0x1F83D9ABu, (f4 >> 16u) & 255u, x_h64_f4[x_base + 2u]) +
                ih4_step_dot(st3, 0xA54FF53Bu, 0x5BE0CD19u, (f4 >> 24u) & 255u, x_h64_f4[x_base + 3u]);

            float s = float(s_row[g]);
            float sc = (s > 0.0f) ? (s * 0.0065f) : 0.0f;
            acc += sc * g_dot;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) y_out[row] = acc;
}

// 5. Unfused Control: Materialize IH-4 -> dense BF16 (exact integer H_64 in registers -> BF16 DRAM)
//    1 SIMDgroup (32 lanes, 2 weights/lane) decodes 1 64-group.
kernel void ih4_unpack_to_bf16(
    device const uchar *coarse_u8 [[buffer(0)]],
    device const uchar *fine_u8   [[buffer(1)]],
    device const half  *scales_h  [[buffer(2)]],
    device ushort      *W_bf16    [[buffer(3)]],
    constant uint &total_groups   [[buffer(4)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint g = tg_id * 4u + simd_id;
    if (g >= total_groups) return;
    uint step = lane >> 1u;     // 0..15
    uint sub2 = lane & 1u;      // 0 -> sublanes (0,1), 1 -> sublanes (2,3)
    ulong b_idx = (ulong)g * 16u + (ulong)step;
    uint lo = (uint)coarse_u8[b_idx];
    uint p1 = simd_shuffle_up(lo, 2);
    uint p2 = simd_shuffle_up(lo, 4);
    uint mid = (step >= 1u) ? p1 : (IH4_SEED_C & 255u);
    uint hi  = (step >= 2u) ? (p2 & 3u) : ((step == 1u) ? (IH4_SEED_C & 3u) : ((IH4_SEED_C >> 8u) & 3u));
    uint state = (hi << 16u) | (mid << 8u) | lo;
    uint ph = step & 3u;
    uint a = state * IH4_M0_C[ph];
    uint rot = ((state >> 7u) | (state << 11u)) & 0x3FFFFu;
    uint b = rot * IH4_M1_C[ph];
    uint sums = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu)
              + (b & 0x0F0F0F0Fu) + ((b >> 4u) & 0x0F0F0F0Fu);
    uint fn = (uint)fine_u8[b_idx];
    uint j0 = sub2 * 2u;
    uint j1 = j0 + 1u;
    int c0 = 2 * (int((sums >> (8u * j0)) & 255u) - 30) + 10 * int((fn >> (2u * j0)) & 3u) - 15;
    int c1 = 2 * (int((sums >> (8u * j1)) & 255u) - 30) + 10 * int((fn >> (2u * j1)) & 3u) - 15;
    // Exact 6-stage integer hadamard_sum
    int t0 = c0 + c1;
    int t1 = c0 - c1;
    c0 = t0; c1 = t1;
    for (uint sh = 1u; sh <= 16u; sh <<= 1u) {
        int q0 = simd_shuffle_xor(c0, sh);
        int q1 = simd_shuffle_xor(c1, sh);
        bool neg = (lane & sh) != 0u;
        c0 = (neg ? -c0 : c0) + q0;
        c1 = (neg ? -c1 : c1) + q1;
    }
    float s = float(scales_h[g]);
    float sc = (s > 0.0f) ? (s * 0.0065f) : 0.0f;
    float f0 = float(c0) * sc;
    float f1 = float(c1) * sc;
    uint u0 = as_type<uint>(f0);
    uint u1 = as_type<uint>(f1);
    ushort h0 = ushort((u0 + 0x7FFFu + ((u0 >> 16u) & 1u)) >> 16u);
    ushort h1 = ushort((u1 + 0x7FFFu + ((u1 >> 16u) & 1u)) >> 16u);
    ulong out_base = (ulong)g * 64u + (ulong)(lane * 2u);
    W_bf16[out_base]      = h0;
    W_bf16[out_base + 1u] = h1;
}

// 6. TRUE FUSED Nibble-Packed LUT4 (S63) GEMV (+ optional Peel2 2-ch outlier residual)
//    4.25 bpw (qindices_u4 + scales_f16). Matches spark_spheremap.py FP16 rounding bit-for-bit.
//    Low-register-pressure ushort loads (4 weights/lane, 2 64-groups/iter) with 2-row-per-SIMDgroup
//    activation reuse (1 TG = 4 SIMDgroups = 8 rows) for high Apple7 occupancy and bandwidth.
kernel void gemv_lut4_fused(
    device const ushort  *qidx_u16  [[buffer(0)]],
    device const half    *scales_h  [[buffer(1)]],
    device const float4  *x_rot_f4  [[buffer(2)]],
    device const float   *x_raw     [[buffer(3)]],
    device const ushort2 *peel_idx  [[buffer(4)]],
    device const float2  *peel_val  [[buffer(5)]],
    device float         *y_out     [[buffer(6)]],
    constant uint &R                [[buffer(7)]],
    constant uint &K                [[buffer(8)]],
    constant uint &has_peel2        [[buffer(9)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id * 8u + simd_id * 2u;
    if (row0 >= R) return;
    uint row1 = row0 + 1u;
    bool has1 = (row1 < R);
    uint n_groups = K >> 6u;
    uint half_wave = lane >> 4u;
    uint step      = lane & 15u;

    ulong stride_u16 = (ulong)(n_groups * 16u);
    ulong stride_g   = (ulong)n_groups;
    device const ushort *q0 = qidx_u16 + (ulong)row0 * stride_u16;
    device const half   *s0 = scales_h + (ulong)row0 * stride_g;
    device const ushort *q1 = has1 ? (q0 + stride_u16) : q0;
    device const half   *s1 = has1 ? (s0 + stride_g)   : s0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 2u) {
        uint g = g_base + half_wave;
        if (g < n_groups) {
            uint u16_idx = g * 16u + step;
            float4 xv = x_rot_f4[u16_idx];
            {
                uint pk = (uint)q0[u16_idx];
                half s = s0[g];
                half sh = (s > half(0.0h)) ? s : half(0.0h);
                float4 w = float4(
                    float(half(S63_H[ pk        & 15u] * sh)),
                    float(half(S63_H[(pk >>  4u) & 15u] * sh)),
                    float(half(S63_H[(pk >>  8u) & 15u] * sh)),
                    float(half(S63_H[(pk >> 12u) & 15u] * sh))
                );
                acc0 += dot(w, xv);
            }
            if (has1) {
                uint pk = (uint)q1[u16_idx];
                half s = s1[g];
                half sh = (s > half(0.0h)) ? s : half(0.0h);
                float4 w = float4(
                    float(half(S63_H[ pk        & 15u] * sh)),
                    float(half(S63_H[(pk >>  4u) & 15u] * sh)),
                    float(half(S63_H[(pk >>  8u) & 15u] * sh)),
                    float(half(S63_H[(pk >> 12u) & 15u] * sh))
                );
                acc1 += dot(w, xv);
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_peel2 != 0u) {
            ushort2 pi0 = peel_idx[row0];
            float2  pv0 = peel_val[row0];
            acc0 += pv0.x * x_raw[pi0.x] + pv0.y * x_raw[pi0.y];
        }
        y_out[row0] = acc0;
        if (has1) {
            if (has_peel2 != 0u) {
                ushort2 pi1 = peel_idx[row1];
                float2  pv1 = peel_val[row1];
                acc1 += pv1.x * x_raw[pi1.x] + pv1.y * x_raw[pi1.y];
            }
            y_out[row1] = acc1;
        }
    }
}

// 7. Tied W8 Group-64 GEMV (LM-head (131072, 2560), 8.25 bpw: int8 + F16 scale)
kernel void gemv_w8_g64(
    device const char4  *q_i8_4   [[buffer(0)]],
    device const half   *scales_h [[buffer(1)]],
    device const float4 *x_f4     [[buffer(2)]],
    device float        *y_out    [[buffer(3)]],
    constant uint &R              [[buffer(4)]],
    constant uint &K              [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= R) return;
    uint n_groups = K >> 6u;
    uint half_wave = lane >> 4u;
    uint step      = lane & 15u;
    ulong row_q4     = (ulong)row * (ulong)(n_groups * 16u);
    ulong row_groups = (ulong)row * (ulong)n_groups;
    device const char4 *q_row = q_i8_4   + row_q4;
    device const half  *s_row = scales_h + row_groups;

    float acc = 0.0f;
    for (uint g_base = 0u; g_base < n_groups; g_base += 2u) {
        uint g = g_base + half_wave;
        if (g < n_groups) {
            uint q_idx = g * 16u + step;
            char4 qv = q_row[q_idx];
            half s = s_row[g];
            half sh = (s > half(0.0h)) ? s : half(0.0h);
            float4 w = float4(
                float(half(half(qv.x) * sh)),
                float(half(half(qv.y) * sh)),
                float(half(half(qv.z) * sh)),
                float(half(half(qv.w) * sh))
            );
            acc += dot(w, x_f4[q_idx]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) y_out[row] = acc;
}
)METAL";

// ============================================================================
// Telemetry & SMC Tick-2 Tracker (Fail-Closed PHPC > 0 && PMVR > 0, plus PSVR)
// ============================================================================
struct SmcRailTracker {
    double phpc_sum = 0.0;
    double pmvr_sum = 0.0;
    double psvr_sum = 0.0;
    double pstr_sum = 0.0;
    uint32_t valid_samples = 0;
    uint32_t rejected_samples = 0;
    uint32_t prev_phpc_bits = 0;
    bool has_prev = false;
    uint32_t distinct_ticks = 0;
};

#if defined(HAVE_M1MAX_SENSE) && HAVE_M1MAX_SENSE
static void smc_poll_once(m1max_sense_ctx_t *ctx, SmcRailTracker &tr) {
    float phpc = 0.0f, pmvr = 0.0f, psvr = 0.0f, pstr = 0.0f;
    uint32_t b_p = 0, b_m = 0, b_s = 0, b_t = 0;
    int rc_p = m1max_smc_read_f32(ctx, "PHPC", &phpc, &b_p);
    int rc_m = m1max_smc_read_f32(ctx, "PMVR", &pmvr, &b_m);
    int rc_s = m1max_smc_read_f32(ctx, "PSVR", &psvr, &b_s);
    int rc_t = m1max_smc_read_f32(ctx, "PSTR", &pstr, &b_t);
    if (rc_p == 0 && rc_m == 0 && rc_s == 0 && rc_t == 0 &&
        std::isfinite(phpc) && std::isfinite(pmvr) && std::isfinite(psvr) && std::isfinite(pstr) &&
        phpc > 0.0f && pmvr > 0.0f && psvr > 0.0f && pstr > 0.0f) {
        if (!tr.has_prev || b_p != tr.prev_phpc_bits) {
            tr.distinct_ticks++;
            tr.prev_phpc_bits = b_p;
            tr.has_prev = true;
            // Tick-2+: discard tick 1 (stale pre-burst latch) once distinct_ticks >= 2
            if (tr.distinct_ticks >= 2u) {
                tr.phpc_sum += (double)phpc;
                tr.pmvr_sum += (double)pmvr;
                tr.psvr_sum += (double)psvr;
                tr.pstr_sum += (double)pstr;
                tr.valid_samples++;
            }
        }
    } else {
        tr.rejected_samples++;
    }
}
#endif

struct MetalEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pFwht64 = nil;
    id<MTLComputePipelineState> pFwht512 = nil;
    id<MTLComputePipelineState> pBf16 = nil;
    id<MTLComputePipelineState> pIh4Fused = nil;
    id<MTLComputePipelineState> pIh4Unpack = nil;
    id<MTLComputePipelineState> pLut4Fused = nil;
    id<MTLComputePipelineState> pW8 = nil;

    bool init() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "ERROR: no Metal device\n"); return false; }
        queue = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSparkMetalSource options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: Metal compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { std::fprintf(stderr, "ERROR: missing kernel %s\n", [name UTF8String]); return nil; }
            NSError *pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) { std::fprintf(stderr, "ERROR: PSO %s: %s\n", [name UTF8String], [[pe localizedDescription] UTF8String]); return nil; }
            return pso;
        };
        pFwht64    = mk(@"fwht64_vec");
        pFwht512   = mk(@"fwht512_diag_vec");
        pBf16      = mk(@"gemv_bf16");
        pIh4Fused  = mk(@"gemv_ih4_fused");
        pIh4Unpack = mk(@"ih4_unpack_to_bf16");
        pLut4Fused = mk(@"gemv_lut4_fused");
        pW8        = mk(@"gemv_w8_g64");
        return pFwht64 && pFwht512 && pBf16 && pIh4Fused && pIh4Unpack && pLut4Fused && pW8;
    }

    id<MTLBuffer> alloc(size_t bytes) {
        return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    }
};

static bool check_vec_parity(const float *got, const double *ref, uint32_t n, double tol) {
    if (n == 0u) return false;
    double max_err = 0.0, ref_sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return false;
        double e = std::fabs((double)got[i] - ref[i]);
        if (!std::isfinite(e)) return false;
        if (e > max_err) max_err = e;
        ref_sq += ref[i] * ref[i];
    }
    return (ref_sq > 0.0) && (max_err < tol);
}

// ============================================================================
// 9/9 Live Metal Self-Test (Works identically in SENSE=0 and SENSE=1; K=2560 real Spark hidden_size)
// ============================================================================
static int run_selftest(MetalEngine &eng) {
    bool ok_ih4_ref = true, ok_ih4_gemv = true, ok_ih4_unpack = true, ok_lut4_gemv = true;
    bool ok_lut4_h64 = true, ok_fwht512 = true, ok_lut4_h512 = true, ok_bf16 = true, ok_w8_peel2 = true;

    const uint32_t R = 128, K = 2560; // Real Spark hidden_size (K > 1024, K % 512 == 0)
    const uint32_t n_groups = K / 64;
    uint32_t rng = 0x20261227u;

    id<MTLBuffer> bX     = eng.alloc(K * sizeof(float));
    id<MTLBuffer> bXRot  = eng.alloc(K * sizeof(float));
    id<MTLBuffer> bDiag  = eng.alloc(K * sizeof(float));
    id<MTLBuffer> bY     = eng.alloc(R * sizeof(float));

    float *xp = (float *)bX.contents;
    float *dp = (float *)bDiag.contents;
    for (uint32_t k = 0; k < K; ++k) {
        xp[k] = rand_sym(rng) * 0.75f;
        dp[k] = (xorshift32(rng) & 1u) ? 1.0f : -1.0f;
    }

    // (1) Test IH-4 host reference + fused Metal GEMV + unfused Metal unpack->BF16 GEMV
    id<MTLBuffer> bCoarse = eng.alloc((size_t)R * n_groups * 16);
    id<MTLBuffer> bFine   = eng.alloc((size_t)R * n_groups * 16);
    id<MTLBuffer> bScale  = eng.alloc((size_t)R * n_groups * sizeof(uint16_t));
    id<MTLBuffer> bWbf16  = eng.alloc((size_t)R * K * sizeof(uint16_t));
    uint8_t  *cp = (uint8_t *)bCoarse.contents;
    uint8_t  *fp = (uint8_t *)bFine.contents;
    uint16_t *sp = (uint16_t *)bScale.contents;

    for (size_t i = 0; i < (size_t)R * n_groups * 16; ++i) {
        cp[i] = (uint8_t)(xorshift32(rng) & 255u);
        fp[i] = (uint8_t)(xorshift32(rng) & 255u);
    }
    for (size_t g = 0; g < (size_t)R * n_groups; ++g) {
        // Include a zero/negative scale edge case on g==7
        sp[g] = (g == 7) ? f32_to_f16(0.0f) : f32_to_f16(0.02f + 0.04f * ((float)(xorshift32(rng) & 255u) / 255.0f));
    }

    // Host exact FP64 reference y_ih4 & bf16 unpacked reference
    std::vector<double> y_ih4_ref(R, 0.0), y_ih4_bf16_ref(R, 0.0);
    std::vector<uint16_t> w_ih4_bf16_host((size_t)R * K, 0);
    for (uint32_t r = 0; r < R; ++r) {
        double acc = 0.0, acc_bf = 0.0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            double w64[64];
            ih4_decode_group_host(cp + ((size_t)r * n_groups + g) * 16,
                                  fp + ((size_t)r * n_groups + g) * 16,
                                  sp[(size_t)r * n_groups + g], true, w64);
            if (r == 0 && g == 7) {
                for (int j = 0; j < 64; ++j) if (w64[j] != 0.0) ok_ih4_ref = false;
            }
            for (int j = 0; j < 64; ++j) {
                uint32_t k = g * 64 + j;
                acc += w64[j] * (double)xp[k];
                uint16_t bh = f32_to_bf16_rne((float)w64[j]);
                w_ih4_bf16_host[(size_t)r * K + k] = bh;
                acc_bf += (double)bf16_to_f32(bh) * (double)xp[k];
            }
        }
        y_ih4_ref[r] = acc;
        y_ih4_bf16_ref[r] = acc_bf;
    }

    // Run fused IH-4: fwht64_vec (unnormalized, scale=1.0) -> gemv_ih4_fused
    {
        uint32_t use_d = 0; float sc1 = 1.0f;
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng.pFwht64];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bDiag offset:0 atIndex:1];
        [enc setBuffer:bXRot offset:0 atIndex:2];
        [enc setBytes:&K length:4 atIndex:3];
        [enc setBytes:&use_d length:4 atIndex:4];
        [enc setBytes:&sc1 length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:eng.pIh4Fused];
        [enc setBuffer:bCoarse offset:0 atIndex:0];
        [enc setBuffer:bFine offset:0 atIndex:1];
        [enc setBuffer:bScale offset:0 atIndex:2];
        [enc setBuffer:bXRot offset:0 atIndex:3];
        [enc setBuffer:bY offset:0 atIndex:4];
        [enc setBytes:&R length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const float *yp = (const float *)bY.contents;
        if (!check_vec_parity(yp, y_ih4_ref.data(), R, 1e-4)) ok_ih4_gemv = false;
    }

    // Run unfused IH-4 unpack -> dense BF16 -> gemv_bf16
    {
        uint32_t tot_g = R * n_groups;
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng.pIh4Unpack];
        [enc setBuffer:bCoarse offset:0 atIndex:0];
        [enc setBuffer:bFine offset:0 atIndex:1];
        [enc setBuffer:bScale offset:0 atIndex:2];
        [enc setBuffer:bWbf16 offset:0 atIndex:3];
        [enc setBytes:&tot_g length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tot_g + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:eng.pBf16];
        [enc setBuffer:bWbf16 offset:0 atIndex:0];
        [enc setBuffer:bX offset:0 atIndex:1];
        [enc setBuffer:bY offset:0 atIndex:2];
        [enc setBytes:&R length:4 atIndex:3];
        [enc setBytes:&K length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const uint16_t *wgpu = (const uint16_t *)bWbf16.contents;
        uint32_t bf16_mismatches = 0;
        for (size_t i = 0; i < (size_t)R * K; ++i) {
            if (wgpu[i] != w_ih4_bf16_host[i]) bf16_mismatches++;
        }
        const float *yp = (const float *)bY.contents;
        bool y_ok = check_vec_parity(yp, y_ih4_bf16_ref.data(), R, 1e-4);
        if (bf16_mismatches != 0u || !y_ok) ok_ih4_unpack = false;
        if (!y_ok) ok_bf16 = false;
    }

    // (2) Test zero-TGEM register-only FWHT-512 + D_512 against exact host FP64 Sylvester H_512
    {
        uint32_t use_d = 1;
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng.pFwht512];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bDiag offset:0 atIndex:1];
        [enc setBuffer:bXRot offset:0 atIndex:2];
        [enc setBytes:&K length:4 atIndex:3];
        [enc setBytes:&use_d length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(K / 512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const float *xr = (const float *)bXRot.contents;
        std::vector<double> xr_ref(K, 0.0);
        double inv_sq = 1.0 / std::sqrt(512.0);
        for (uint32_t blk = 0; blk < K / 512; ++blk) {
            double v[512];
            for (uint32_t i = 0; i < 512; ++i) v[i] = (double)xp[blk * 512 + i] * (double)dp[blk * 512 + i];
            fwht_host_f64(v, 512);
            for (uint32_t i = 0; i < 512; ++i) xr_ref[blk * 512 + i] = v[i] * inv_sq;
        }
        if (!check_vec_parity(xr, xr_ref.data(), K, 1e-5)) ok_fwht512 = false;
    }

    // (3) Test fused LUT4 (unrotated, H_512 rotated, and + Peel2) + tied W8 group-64
    {
        id<MTLBuffer> bQ4   = eng.alloc((size_t)R * (K / 2));
        id<MTLBuffer> bPIdx = eng.alloc((size_t)R * 2 * sizeof(uint16_t));
        id<MTLBuffer> bPVal = eng.alloc((size_t)R * 2 * sizeof(float));
        uint8_t  *q4p = (uint8_t *)bQ4.contents;
        uint16_t *pip = (uint16_t *)bPIdx.contents;
        float    *pvp = (float *)bPVal.contents;
        for (size_t i = 0; i < (size_t)R * (K / 2); ++i) q4p[i] = (uint8_t)(xorshift32(rng) & 255u);
        for (uint32_t r = 0; r < R; ++r) {
            pip[r * 2 + 0] = (uint16_t)(xorshift32(rng) % K);
            pip[r * 2 + 1] = (uint16_t)(xorshift32(rng) % K);
            pvp[r * 2 + 0] = rand_sym(rng) * 1.5f;
            pvp[r * 2 + 1] = rand_sym(rng) * 1.5f;
        }

        // Unrotated LUT4 parity
        uint32_t has_p2 = 0;
        {
            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng.pLut4Fused];
            [enc setBuffer:bQ4 offset:0 atIndex:0];
            [enc setBuffer:bScale offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBuffer:bX offset:0 atIndex:3];
            [enc setBuffer:bPIdx offset:0 atIndex:4];
            [enc setBuffer:bPVal offset:0 atIndex:5];
            [enc setBuffer:bY offset:0 atIndex:6];
            [enc setBytes:&R length:4 atIndex:7];
            [enc setBytes:&K length:4 atIndex:8];
            [enc setBytes:&has_p2 length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float *yp = (const float *)bY.contents;
            std::vector<double> y_ref(R, 0.0);
            for (uint32_t r = 0; r < R; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    float sh = f16_to_f32(sp[(size_t)r * n_groups + g]);
                    if (sh < 0.0f) sh = 0.0f;
                    for (uint32_t j = 0; j < 64; ++j) {
                        uint8_t by = q4p[((size_t)r * (K / 2)) + g * 32 + (j / 2)];
                        uint32_t idx = (j & 1u) ? (by >> 4) : (by & 15u);
                        float w = f16_to_f32(f32_to_f16(S63_F32[idx] * sh));
                        acc += (double)w * (double)xp[g * 64 + j];
                    }
                }
                y_ref[r] = acc;
            }
            if (!check_vec_parity(yp, y_ref.data(), R, 1e-4)) ok_lut4_gemv = false;
        }

        // Fused FWHT-64 + D_64 (use_diag=1, scale=0.125) + LUT4 parity (D1 headline arm test)
        {
            uint32_t use_d = 1u;
            float sc_h64 = 0.125f;
            id<MTLBuffer> bXRot64 = eng.alloc(K * sizeof(float));
            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng.pFwht64];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDiag offset:0 atIndex:1];
            [enc setBuffer:bXRot64 offset:0 atIndex:2];
            [enc setBytes:&K length:4 atIndex:3];
            [enc setBytes:&use_d length:4 atIndex:4];
            [enc setBytes:&sc_h64 length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            uint32_t no_p2 = 0u;
            [enc setComputePipelineState:eng.pLut4Fused];
            [enc setBuffer:bQ4 offset:0 atIndex:0];
            [enc setBuffer:bScale offset:0 atIndex:1];
            [enc setBuffer:bXRot64 offset:0 atIndex:2];
            [enc setBuffer:bX offset:0 atIndex:3];
            [enc setBuffer:bPIdx offset:0 atIndex:4];
            [enc setBuffer:bPVal offset:0 atIndex:5];
            [enc setBuffer:bY offset:0 atIndex:6];
            [enc setBytes:&R length:4 atIndex:7];
            [enc setBytes:&K length:4 atIndex:8];
            [enc setBytes:&no_p2 length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float *xr64 = (const float *)bXRot64.contents;
            std::vector<double> xr64_ref(K, 0.0);
            for (uint32_t blk = 0; blk < K / 64; ++blk) {
                double v[64];
                for (uint32_t i = 0; i < 64; ++i) v[i] = (double)xp[blk * 64 + i] * (double)dp[blk * 64 + i];
                fwht_host_f64(v, 64);
                for (uint32_t i = 0; i < 64; ++i) xr64_ref[blk * 64 + i] = v[i] * 0.125;
            }
            if (!check_vec_parity(xr64, xr64_ref.data(), K, 1e-5)) ok_lut4_h64 = false;

            const float *yp = (const float *)bY.contents;
            std::vector<double> y_ref(R, 0.0);
            for (uint32_t r = 0; r < R; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    float sh = f16_to_f32(sp[(size_t)r * n_groups + g]);
                    if (sh < 0.0f) sh = 0.0f;
                    for (uint32_t j = 0; j < 64; ++j) {
                        uint8_t by = q4p[((size_t)r * (K / 2)) + g * 32 + (j / 2)];
                        uint32_t idx = (j & 1u) ? (by >> 4) : (by & 15u);
                        float w = f16_to_f32(f32_to_f16(S63_F32[idx] * sh));
                        acc += (double)w * xr64_ref[g * 64 + j];
                    }
                }
                y_ref[r] = acc;
            }
            if (!check_vec_parity(yp, y_ref.data(), R, 1e-4)) ok_lut4_h64 = false;
        }

        // Fused FWHT-512 + LUT4 + Peel2 parity (note bXRot already holds FWHT-512(D*x)!)
        has_p2 = 1;
        {
            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng.pLut4Fused];
            [enc setBuffer:bQ4 offset:0 atIndex:0];
            [enc setBuffer:bScale offset:0 atIndex:1];
            [enc setBuffer:bXRot offset:0 atIndex:2];
            [enc setBuffer:bX offset:0 atIndex:3];
            [enc setBuffer:bPIdx offset:0 atIndex:4];
            [enc setBuffer:bPVal offset:0 atIndex:5];
            [enc setBuffer:bY offset:0 atIndex:6];
            [enc setBytes:&R length:4 atIndex:7];
            [enc setBytes:&K length:4 atIndex:8];
            [enc setBytes:&has_p2 length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float *yp = (const float *)bY.contents;
            const float *xr = (const float *)bXRot.contents;
            std::vector<double> y_ref(R, 0.0);
            for (uint32_t r = 0; r < R; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    float sh = f16_to_f32(sp[(size_t)r * n_groups + g]);
                    if (sh < 0.0f) sh = 0.0f;
                    for (uint32_t j = 0; j < 64; ++j) {
                        uint8_t by = q4p[((size_t)r * (K / 2)) + g * 32 + (j / 2)];
                        uint32_t idx = (j & 1u) ? (by >> 4) : (by & 15u);
                        float w = f16_to_f32(f32_to_f16(S63_F32[idx] * sh));
                        acc += (double)w * (double)xr[g * 64 + j];
                    }
                }
                acc += (double)pvp[r * 2 + 0] * (double)xp[pip[r * 2 + 0]]
                     + (double)pvp[r * 2 + 1] * (double)xp[pip[r * 2 + 1]];
                y_ref[r] = acc;
            }
            if (!check_vec_parity(yp, y_ref.data(), R, 1e-4)) ok_lut4_h512 = false;
        }

        // Tied W8 group-64 parity
        id<MTLBuffer> bQ8 = eng.alloc((size_t)R * K);
        int8_t *q8p = (int8_t *)bQ8.contents;
        for (size_t i = 0; i < (size_t)R * K; ++i) q8p[i] = (int8_t)((int)(xorshift32(rng) % 255u) - 127);
        {
            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng.pW8];
            [enc setBuffer:bQ8 offset:0 atIndex:0];
            [enc setBuffer:bScale offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBuffer:bY offset:0 atIndex:3];
            [enc setBytes:&R length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float *yp = (const float *)bY.contents;
            std::vector<double> y_ref(R, 0.0);
            for (uint32_t r = 0; r < R; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    float sh = f16_to_f32(sp[(size_t)r * n_groups + g]);
                    if (sh < 0.0f) sh = 0.0f;
                    for (uint32_t j = 0; j < 64; ++j) {
                        float w = f16_to_f32(f32_to_f16((float)q8p[(size_t)r * K + g * 64 + j] * sh));
                        acc += (double)w * (double)xp[g * 64 + j];
                    }
                }
                y_ref[r] = acc;
            }
            if (!check_vec_parity(yp, y_ref.data(), R, 1e-4)) ok_w8_peel2 = false;
        }
    }

#if defined(HAVE_M1MAX_SENSE) && HAVE_M1MAX_SENSE
    const int smode = 1;
#else
    const int smode = 0;
#endif
    std::printf("[SELFTEST spark_metal HAVE_M1MAX_SENSE=%d] ih4_ref=%d ih4_gemv=%d ih4_unpack=%d lut4_gemv=%d lut4_h64=%d fwht512_reg=%d lut4_h512=%d bf16_gemv=%d w8_peel2=%d\n",
                smode, ok_ih4_ref, ok_ih4_gemv, ok_ih4_unpack, ok_lut4_gemv,
                ok_lut4_h64, ok_fwht512, ok_lut4_h512, ok_bf16, ok_w8_peel2);
    return (ok_ih4_ref && ok_ih4_gemv && ok_ih4_unpack && ok_lut4_gemv &&
            ok_lut4_h64 && ok_fwht512 && ok_lut4_h512 && ok_bf16 && ok_w8_peel2) ? 0 : 1;
}

// ============================================================================
// Live Real-Weight Metal Parity Probe: load raw binary IH-4 / LUT4 tensor from disk
// ============================================================================
static int run_verify_real_tensor(MetalEngine &eng, const std::string &mode,
                                  uint32_t R, uint32_t K, const std::string &dir_path) {
    auto read_raw = [&](const std::string &fn, void *dst, size_t expected) -> bool {
        std::ifstream ifs(dir_path + "/" + fn, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "ERROR: cannot open %s/%s\n", dir_path.c_str(), fn.c_str()); return false; }
        ifs.read((char *)dst, (std::streamsize)expected);
        return (size_t)ifs.gcount() == expected;
    };
    const uint32_t n_groups = K / 64;
    id<MTLBuffer> bX    = eng.alloc(K * sizeof(float));
    id<MTLBuffer> bXRot = eng.alloc(K * sizeof(float));
    id<MTLBuffer> bDiag = eng.alloc(K * sizeof(float));
    id<MTLBuffer> bY    = eng.alloc(R * sizeof(float));
    if (!read_raw("x.f32", bX.contents, K * sizeof(float))) return 1;
    std::vector<float> y_ref(R, 0.0f);
    if (!read_raw("y_ref.f32", y_ref.data(), R * sizeof(float))) return 1;

    if (mode == "ih4") {
        id<MTLBuffer> bC = eng.alloc((size_t)R * n_groups * 16);
        id<MTLBuffer> bF = eng.alloc((size_t)R * n_groups * 16);
        id<MTLBuffer> bS = eng.alloc((size_t)R * n_groups * sizeof(uint16_t));
        if (!read_raw("coarse.u8", bC.contents, (size_t)R * n_groups * 16)) return 1;
        if (!read_raw("fine.u8",   bF.contents, (size_t)R * n_groups * 16)) return 1;
        if (!read_raw("scales.f16", bS.contents, (size_t)R * n_groups * 2)) return 1;

        uint32_t use_d = 0; float sc1 = 1.0f;
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng.pFwht64];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bDiag offset:0 atIndex:1];
        [enc setBuffer:bXRot offset:0 atIndex:2];
        [enc setBytes:&K length:4 atIndex:3];
        [enc setBytes:&use_d length:4 atIndex:4];
        [enc setBytes:&sc1 length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:eng.pIh4Fused];
        [enc setBuffer:bC offset:0 atIndex:0];
        [enc setBuffer:bF offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBuffer:bXRot offset:0 atIndex:3];
        [enc setBuffer:bY offset:0 atIndex:4];
        [enc setBytes:&R length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    } else if (mode == "lut4_h64" || mode == "lut4_h512" || mode == "lut4_h512_peel2") {
        id<MTLBuffer> bQ = eng.alloc((size_t)R * (K / 2));
        id<MTLBuffer> bS = eng.alloc((size_t)R * n_groups * sizeof(uint16_t));
        id<MTLBuffer> bPI = eng.alloc((size_t)R * 2 * sizeof(uint16_t));
        id<MTLBuffer> bPV = eng.alloc((size_t)R * 2 * sizeof(float));
        if (!read_raw("qidx.u4", bQ.contents, (size_t)R * (K / 2))) return 1;
        if (!read_raw("scales.f16", bS.contents, (size_t)R * n_groups * 2)) return 1;
        if (!read_raw("diag.f32", bDiag.contents, K * sizeof(float))) return 1;
        uint32_t has_p2 = (mode == "lut4_h512_peel2") ? 1u : 0u;
        if (has_p2) {
            if (!read_raw("peel_idx.u16", bPI.contents, (size_t)R * 2 * sizeof(uint16_t))) return 1;
            if (!read_raw("peel_val.f32", bPV.contents, (size_t)R * 2 * sizeof(float))) return 1;
        }
        uint32_t use_d = 1u;
        float sc_h64 = 0.125f;
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (mode == "lut4_h64") {
            [enc setComputePipelineState:eng.pFwht64];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDiag offset:0 atIndex:1];
            [enc setBuffer:bXRot offset:0 atIndex:2];
            [enc setBytes:&K length:4 atIndex:3];
            [enc setBytes:&use_d length:4 atIndex:4];
            [enc setBytes:&sc_h64 length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:eng.pFwht512];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDiag offset:0 atIndex:1];
            [enc setBuffer:bXRot offset:0 atIndex:2];
            [enc setBytes:&K length:4 atIndex:3];
            [enc setBytes:&use_d length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K / 512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc setComputePipelineState:eng.pLut4Fused];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBuffer:bXRot offset:0 atIndex:2];
        [enc setBuffer:bX offset:0 atIndex:3];
        [enc setBuffer:bPI offset:0 atIndex:4];
        [enc setBuffer:bPV offset:0 atIndex:5];
        [enc setBuffer:bY offset:0 atIndex:6];
        [enc setBytes:&R length:4 atIndex:7];
        [enc setBytes:&K length:4 atIndex:8];
        [enc setBytes:&has_p2 length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    } else {
        std::fprintf(stderr, "ERROR: unknown verify_real mode %s\n", mode.c_str());
        return 1;
    }

    const float *yp = (const float *)bY.contents;
    double max_err = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    uint32_t nonfin = 0u;
    for (uint32_t r = 0; r < R; ++r) {
        if (!std::isfinite(yp[r]) || !std::isfinite(y_ref[r])) {
            nonfin++;
            continue;
        }
        double e = (double)yp[r] - (double)y_ref[r];
        if (std::fabs(e) > max_err) max_err = std::fabs(e);
        sum_sq += e * e;
        ref_sq += (double)y_ref[r] * (double)y_ref[r];
    }
    if (nonfin > 0u) {
        std::fprintf(stderr, "ERROR: verify_real detected %u non-finite outputs\n", nonfin);
        return 1;
    }
    double rmse = std::sqrt(sum_sq / (double)R);
    double ref_rms = std::sqrt(ref_sq / (double)R);
    double rel_rmse = rmse / std::max(ref_rms, 1e-12);
    std::printf("{\"mode\":\"%s\",\"R\":%u,\"K\":%u,\"max_abs_err\":%.6e,\"rmse\":%.6e,\"ref_rms\":%.6e,\"rel_rmse\":%.6e}\n",
                mode.c_str(), R, K, max_err, rmse, ref_rms, rel_rmse);
    if (!(std::isfinite(max_err) && std::isfinite(rel_rmse) && max_err < 1e-4 && rel_rmse < 1e-5)) {
        std::fprintf(stderr, "ERROR: verify_real parity failed (max_abs_err=%.6e rel_rmse=%.6e)\n", max_err, rel_rmse);
        return 1;
    }
    return 0;
}

#if defined(HAVE_M1MAX_SENSE) && HAVE_M1MAX_SENSE
// ============================================================================
// Timed Live M1 Max Benchmarks (P6 = 1296 MHz locked, IOReport DCS + SMC Tick-2+)
// ============================================================================
struct BurstTelemetry {
    double med_us = 0.0;
    double min_us = 0.0;
    double p95_us = 0.0;
    double eff_gb_s = 0.0;
    double dcs_rd_mib = 0.0;
    double dcs_wr_mib = 0.0;
    double slc_hit_rate = 0.0;
    double gpu_mj = 0.0;
    double smc_phpc_w = 0.0;
    double smc_pmvr_w = 0.0;
    double smc_soc_w = 0.0;
    double smc_psvr_w = 0.0;
    double smc_pstr_w = 0.0;
    double smc_soc_mj = 0.0;
    double smc_psvr_mj = 0.0;
    double smc_pstr_mj = 0.0;
    double gpuph_mhz = 0.0;
    int p6_locked = 0;
    int smc_fallback = 1;
    uint32_t smc_valid = 0;
    uint32_t smc_rejected = 0;
    uint32_t batches = 0;
};

template <typename Fn>
static BurstTelemetry measure_burst(m1max_sense_ctx_t *sense,
                                    uint32_t calls_per_batch,
                                    double logical_bytes_per_call,
                                    double min_burst_s,
                                    Fn &&run_batch_cb) {
    BurstTelemetry out;
    for (int attempt = 0; attempt < 3; ++attempt) {
        out = BurstTelemetry{};
        // Warmup GPU to P6 = 1296 MHz (~900 ms active burn before measurement)
        double w0 = now_us();
        while ((now_us() - w0) < 900000.0) {
            id<MTLCommandBuffer> cb = run_batch_cb();
            [cb commit];
            [cb waitUntilCompleted];
        }

        SmcRailTracker tr;
        smc_poll_once(sense, tr); // capture initial pre-burst latch

        m1max_ior_snapshot_t s0{}, s1{};
        m1max_ior_snapshot(sense, &s0);

        std::vector<double> per_call_us;
        per_call_us.reserve(256);
        double t_start = now_us();
        // Run until BOTH min_burst_s elapsed AND >= 2 valid Tick-2+ SMC samples arrived (cap 9s)
        while (true) {
            double b0 = now_us();
            id<MTLCommandBuffer> cb = run_batch_cb();
            [cb commit];
            [cb waitUntilCompleted];
            double b1 = now_us();
            double dt_us = (cb.GPUEndTime > cb.GPUStartTime)
                         ? ((cb.GPUEndTime - cb.GPUStartTime) * 1e6)
                         : (b1 - b0);
            per_call_us.push_back(dt_us / (double)calls_per_batch);
            out.batches++;
            smc_poll_once(sense, tr);
            double elapsed_s = (now_us() - t_start) * 1e-6;
            if (elapsed_s >= min_burst_s && tr.valid_samples >= 2u) break;
            if (elapsed_s >= 9.0) break;
        }

        m1max_ior_snapshot(sense, &s1);
        int64_t total_calls = (int64_t)out.batches * (int64_t)calls_per_batch;
        m1max_ior_delta_t d{};
        m1max_ior_compute_delta(&s0, &s1, total_calls, &d);

        std::sort(per_call_us.begin(), per_call_us.end());
        size_t n = per_call_us.size();
        out.med_us = per_call_us[n / 2];
        out.min_us = per_call_us.front();
        out.p95_us = per_call_us[(size_t)std::min<double>(n - 1, std::floor(0.95 * (double)(n - 1)))];
        out.eff_gb_s = (logical_bytes_per_call / (out.med_us * 1e-6)) / 1e9;
        out.dcs_rd_mib = ((double)d.gfx_dcs_rd_bytes / (double)total_calls) / (1024.0 * 1024.0);
        out.dcs_wr_mib = ((double)d.gfx_dcs_wr_bytes / (double)total_calls) / (1024.0 * 1024.0);
        out.slc_hit_rate = std::isfinite(d.group13_slc_hit_rate) ? d.group13_slc_hit_rate : 0.0;
        out.gpu_mj = std::isfinite(d.gpu_mj_per_decode) ? d.gpu_mj_per_decode : 0.0;
        out.gpuph_mhz = std::isfinite(d.gpuph_weighted_mhz) ? d.gpuph_weighted_mhz : 0.0;
        out.p6_locked = d.gpuph_p6_locked;
        out.smc_valid = tr.valid_samples;
        out.smc_rejected = tr.rejected_samples;
        if (tr.valid_samples > 0u) {
            out.smc_phpc_w = tr.phpc_sum / (double)tr.valid_samples;
            out.smc_pmvr_w = tr.pmvr_sum / (double)tr.valid_samples;
            out.smc_soc_w  = out.smc_phpc_w + out.smc_pmvr_w;
            out.smc_psvr_w = tr.psvr_sum / (double)tr.valid_samples;
            out.smc_pstr_w = tr.pstr_sum / (double)tr.valid_samples;
            out.smc_soc_mj = out.smc_soc_w * out.med_us * 1e-3;
            out.smc_psvr_mj = out.smc_psvr_w * out.med_us * 1e-3;
            out.smc_pstr_mj = out.smc_pstr_w * out.med_us * 1e-3;
            out.smc_fallback = 0;
        } else {
            out.smc_fallback = 1;
        }
        if (out.p6_locked == 1 && out.smc_fallback == 0 && out.gpu_mj > 0.0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    }
    return out;
}

static int run_bench_shapes(MetalEngine &eng, const std::string &out_csv, int shape_filter) {
    m1max_sense_ctx_t *sense = m1max_sense_create();
    if (!sense) { std::fprintf(stderr, "ERROR: m1max_sense_create failed\n"); return 1; }

    struct ShapeSpec { const char *name; uint32_t R; uint32_t K; };
    const ShapeSpec shapes[4] = {
        {"q_k_v_proj", 6144, 2560},
        {"out_proj",   2560, 4096},
        {"gate_up",   10240, 2560},
        {"down_proj",  2560, 10240},
    };
    const char *arms[7] = {
        "bf16_dense", "ih4_fused", "ih4_unpacked_bf16",
        "lut4_fused", "lut4_h64_fused", "lut4_h512_fused", "lut4_h512_peel2_fused"
    };

    bool append = (shape_filter > 0);
    std::ofstream ofs(out_csv, append ? (std::ios::out | std::ios::app) : std::ios::out);
    if (!append) {
        ofs << "shape,R,K,arm,logical_bytes,med_gpu_us,min_gpu_us,p95_gpu_us,eff_gb_s,speedup_vs_bf16,"
            << "dcs_rd_mib,dcs_wr_mib,group13_slc_hit_rate,gpu_mj,smc_phpc_w,smc_pmvr_w,smc_soc_w,smc_psvr_w,smc_pstr_w,"
            << "smc_soc_mj,smc_psvr_mj,smc_pstr_mj,gpuph_weighted_mhz,gpuph_p6_locked,smc_fallback,smc_valid_samples,smc_rejected_samples\n";
    }

    uint32_t rng = 0x51A42600u;
    int s_lo = (shape_filter >= 0) ? shape_filter : 0;
    int s_hi = (shape_filter >= 0) ? (shape_filter + 1) : 4;
    for (int si = s_lo; si < s_hi; ++si) {
        const uint32_t R = shapes[si].R, K = shapes[si].K;
        const uint32_t n_groups = K / 64;
        const size_t bf16_bytes = (size_t)R * K * 2;
        const size_t w4_bytes   = (size_t)R * (K / 2) + (size_t)R * n_groups * 2;
        const size_t peel_bytes = (size_t)R * (4 + 8);
        // Cold-SLC ring >= 192 MiB (>4x 48 MB SLC) so reads hit physical LPDDR5 DRAM!
        const uint32_t slots_bf16 = (uint32_t)std::max<size_t>(4, (220ull * 1024 * 1024 + bf16_bytes - 1) / bf16_bytes);
        const uint32_t slots_w4   = (uint32_t)std::max<size_t>(8, (220ull * 1024 * 1024 + w4_bytes - 1) / w4_bytes);
        // Repeat ring inside each command buffer to keep GPU continuously saturated (~15-30 ms/CB) -> P6=1296 MHz lock!
        const uint32_t reps_bf16  = 24u;
        const uint32_t reps_w4    = 24u;

        id<MTLBuffer> bX    = eng.alloc(K * sizeof(float));
        id<MTLBuffer> bXRot = eng.alloc(K * sizeof(float));
        id<MTLBuffer> bDiag = eng.alloc(K * sizeof(float));
        id<MTLBuffer> bY    = eng.alloc(R * sizeof(float));
        float *xp = (float *)bX.contents, *dp = (float *)bDiag.contents;
        for (uint32_t k = 0; k < K; ++k) {
            xp[k] = rand_sym(rng) * 0.5f;
            dp[k] = (xorshift32(rng) & 1u) ? 1.0f : -1.0f;
        }

        double bf16_med_us = 0.0;

        for (int ai = 0; ai < 7; ++ai) {
            std::string arm = arms[ai];
            BurstTelemetry bt;
            size_t logical_b = w4_bytes;

            @autoreleasepool {
                if (arm == "bf16_dense") {
                    logical_b = bf16_bytes;
                    std::vector<id<MTLBuffer>> ring(slots_bf16);
                    for (uint32_t s = 0; s < slots_bf16; ++s) {
                        ring[s] = eng.alloc(bf16_bytes);
                        std::memset(ring[s].contents, (int)(0x3C + (s & 3)), bf16_bytes);
                    }
                    uint32_t cpb = slots_bf16 * reps_bf16;
                    bt = measure_burst(sense, cpb, (double)logical_b, 2.2, [&]() {
                        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:eng.pBf16];
                        [enc setBuffer:bX offset:0 atIndex:1];
                        [enc setBuffer:bY offset:0 atIndex:2];
                        [enc setBytes:&R length:4 atIndex:3];
                        [enc setBytes:&K length:4 atIndex:4];
                        for (uint32_t c = 0; c < cpb; ++c) {
                            [enc setBuffer:ring[c % slots_bf16] offset:0 atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding];
                        return cb;
                    });
                    bf16_med_us = bt.med_us;
                } else if (arm == "ih4_fused" || arm == "ih4_unpacked_bf16") {
                    logical_b = w4_bytes;
                    std::vector<id<MTLBuffer>> c_ring(slots_w4), f_ring(slots_w4), s_ring(slots_w4);
                    for (uint32_t s = 0; s < slots_w4; ++s) {
                        c_ring[s] = eng.alloc((size_t)R * n_groups * 16);
                        f_ring[s] = eng.alloc((size_t)R * n_groups * 16);
                        s_ring[s] = eng.alloc((size_t)R * n_groups * 2);
                        std::memset(c_ring[s].contents, (int)(0x55 + s), (size_t)R * n_groups * 16);
                        std::memset(f_ring[s].contents, (int)(0xA3 + s), (size_t)R * n_groups * 16);
                        uint16_t *sp = (uint16_t *)s_ring[s].contents;
                        uint16_t hval = f32_to_f16(0.03f);
                        for (size_t g = 0; g < (size_t)R * n_groups; ++g) sp[g] = hval;
                    }
                    if (arm == "ih4_fused") {
                        uint32_t cpb = slots_w4 * reps_w4;
                        uint32_t use_d = 0; float sc1 = 1.0f;
                        bt = measure_burst(sense, cpb, (double)logical_b, 2.2, [&]() {
                            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (uint32_t c = 0; c < cpb; ++c) {
                                uint32_t sl = c % slots_w4;
                                [enc setComputePipelineState:eng.pFwht64];
                                [enc setBuffer:bX offset:0 atIndex:0];
                                [enc setBuffer:bDiag offset:0 atIndex:1];
                                [enc setBuffer:bXRot offset:0 atIndex:2];
                                [enc setBytes:&K length:4 atIndex:3];
                                [enc setBytes:&use_d length:4 atIndex:4];
                                [enc setBytes:&sc1 length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                                [enc setComputePipelineState:eng.pIh4Fused];
                                [enc setBuffer:c_ring[sl] offset:0 atIndex:0];
                                [enc setBuffer:f_ring[sl] offset:0 atIndex:1];
                                [enc setBuffer:s_ring[sl] offset:0 atIndex:2];
                                [enc setBuffer:bXRot offset:0 atIndex:3];
                                [enc setBuffer:bY offset:0 atIndex:4];
                                [enc setBytes:&R length:4 atIndex:5];
                                [enc setBytes:&K length:4 atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            [enc endEncoding];
                            return cb;
                        });
                    } else {
                        id<MTLBuffer> bScratch = eng.alloc(bf16_bytes);
                        uint32_t cpb = slots_w4 * 4u;
                        uint32_t tot_g = R * n_groups;
                        bt = measure_burst(sense, cpb, (double)logical_b, 2.2, [&]() {
                            id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (uint32_t c = 0; c < cpb; ++c) {
                                uint32_t sl = c % slots_w4;
                                [enc setComputePipelineState:eng.pIh4Unpack];
                                [enc setBuffer:c_ring[sl] offset:0 atIndex:0];
                                [enc setBuffer:f_ring[sl] offset:0 atIndex:1];
                                [enc setBuffer:s_ring[sl] offset:0 atIndex:2];
                                [enc setBuffer:bScratch offset:0 atIndex:3];
                                [enc setBytes:&tot_g length:4 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((tot_g + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                [enc setComputePipelineState:eng.pBf16];
                                [enc setBuffer:bScratch offset:0 atIndex:0];
                                [enc setBuffer:bX offset:0 atIndex:1];
                                [enc setBuffer:bY offset:0 atIndex:2];
                                [enc setBytes:&R length:4 atIndex:3];
                                [enc setBytes:&K length:4 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            [enc endEncoding];
                            return cb;
                        });
                    }
                } else {
                    // LUT4 variants: lut4_fused, lut4_h64_fused, lut4_h512_fused, lut4_h512_peel2_fused
                    uint32_t has_p2 = (arm == "lut4_h512_peel2_fused") ? 1u : 0u;
                    logical_b = w4_bytes + (has_p2 ? peel_bytes : 0u);
                    std::vector<id<MTLBuffer>> q_ring(slots_w4), s_ring(slots_w4), pi_ring(slots_w4), pv_ring(slots_w4);
                    for (uint32_t s = 0; s < slots_w4; ++s) {
                        q_ring[s] = eng.alloc((size_t)R * (K / 2));
                        s_ring[s] = eng.alloc((size_t)R * n_groups * 2);
                        pi_ring[s] = eng.alloc((size_t)R * 4);
                        pv_ring[s] = eng.alloc((size_t)R * 8);
                        std::memset(q_ring[s].contents, (int)(0x73 + s), (size_t)R * (K / 2));
                        uint16_t *sp = (uint16_t *)s_ring[s].contents;
                        uint16_t hval = f32_to_f16(0.03f);
                        for (size_t g = 0; g < (size_t)R * n_groups; ++g) sp[g] = hval;
                        uint16_t *pip = (uint16_t *)pi_ring[s].contents;
                        float *pvp = (float *)pv_ring[s].contents;
                        for (uint32_t r = 0; r < R; ++r) {
                            pip[r * 2 + 0] = (uint16_t)(r % K);
                            pip[r * 2 + 1] = (uint16_t)((r * 7 + 13) % K);
                            pvp[r * 2 + 0] = 0.25f;
                            pvp[r * 2 + 1] = -0.15f;
                        }
                    }
                    uint32_t cpb = slots_w4 * reps_w4;
                    uint32_t use_d = 1; float sc_h64 = 0.125f;
                    bt = measure_burst(sense, cpb, (double)logical_b, 2.2, [&]() {
                        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t c = 0; c < cpb; ++c) {
                            uint32_t sl = c % slots_w4;
                            id<MTLBuffer> x_in_gemv = bX;
                            if (arm == "lut4_h64_fused") {
                                [enc setComputePipelineState:eng.pFwht64];
                                [enc setBuffer:bX offset:0 atIndex:0];
                                [enc setBuffer:bDiag offset:0 atIndex:1];
                                [enc setBuffer:bXRot offset:0 atIndex:2];
                                [enc setBytes:&K length:4 atIndex:3];
                                [enc setBytes:&use_d length:4 atIndex:4];
                                [enc setBytes:&sc_h64 length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                x_in_gemv = bXRot;
                            } else if (arm == "lut4_h512_fused" || arm == "lut4_h512_peel2_fused") {
                                [enc setComputePipelineState:eng.pFwht512];
                                [enc setBuffer:bX offset:0 atIndex:0];
                                [enc setBuffer:bDiag offset:0 atIndex:1];
                                [enc setBuffer:bXRot offset:0 atIndex:2];
                                [enc setBytes:&K length:4 atIndex:3];
                                [enc setBytes:&use_d length:4 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(K / 512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                x_in_gemv = bXRot;
                            }
                            [enc setComputePipelineState:eng.pLut4Fused];
                            [enc setBuffer:q_ring[sl] offset:0 atIndex:0];
                            [enc setBuffer:s_ring[sl] offset:0 atIndex:1];
                            [enc setBuffer:x_in_gemv offset:0 atIndex:2];
                            [enc setBuffer:bX offset:0 atIndex:3];
                            [enc setBuffer:pi_ring[sl] offset:0 atIndex:4];
                            [enc setBuffer:pv_ring[sl] offset:0 atIndex:5];
                            [enc setBuffer:bY offset:0 atIndex:6];
                            [enc setBytes:&R length:4 atIndex:7];
                            [enc setBytes:&K length:4 atIndex:8];
                            [enc setBytes:&has_p2 length:4 atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding];
                        return cb;
                    });
                }
            } // autoreleasepool releases ring before next arm

            double sp = bf16_med_us / bt.med_us;
            ofs << shapes[si].name << "," << R << "," << K << "," << arm << "," << logical_b << ","
                << std::fixed << std::setprecision(2) << bt.med_us << "," << bt.min_us << "," << bt.p95_us << ","
                << std::setprecision(2) << bt.eff_gb_s << "," << std::setprecision(3) << sp << ","
                << std::setprecision(3) << bt.dcs_rd_mib << "," << bt.dcs_wr_mib << ","
                << std::setprecision(4) << bt.slc_hit_rate << ","
                << std::setprecision(4) << bt.gpu_mj << ","
                << std::setprecision(2) << bt.smc_phpc_w << "," << bt.smc_pmvr_w << ","
                << bt.smc_soc_w << "," << bt.smc_psvr_w << "," << bt.smc_pstr_w << ","
                << std::setprecision(4) << bt.smc_soc_mj << "," << bt.smc_psvr_mj << "," << bt.smc_pstr_mj << ","
                << std::setprecision(1) << bt.gpuph_mhz << "," << bt.p6_locked << ","
                << bt.smc_fallback << "," << bt.smc_valid << "," << bt.smc_rejected << "\n";
            std::printf("[SHAPE %s %ux%u %s] %.2f us | %.1f GB/s (%.2fx) | DCS=%.2f MiB (SLC=%.1f%%) | P6=%d (%.1f MHz) | SMC_fb=%d\n",
                        shapes[si].name, R, K, arm.c_str(), bt.med_us, bt.eff_gb_s, sp,
                        bt.dcs_rd_mib, bt.slc_hit_rate * 100.0, bt.p6_locked, bt.gpuph_mhz, bt.smc_fallback);
            if (bt.p6_locked != 1 || bt.smc_fallback != 0 || bt.gpu_mj <= 0.0) {
                std::fprintf(stderr, "FAIL-CLOSED: P6=%d smc_fallback=%d gpu_mj=%.4f on %s/%s\n",
                             bt.p6_locked, bt.smc_fallback, bt.gpu_mj, shapes[si].name, arm.c_str());
                m1max_sense_destroy(sense);
                return 2;
            }
        }
    }
    m1max_sense_destroy(sense);
    return 0;
}

// Full 36-Layer Cold-DRAM Spark-X2.6-4B Projection + LM-Head Decode Stream:
//   36 layers x (q_k_v_proj 6144x2560, out_proj 2560x4096, gate_proj 10240x2560,
//                up_proj 10240x2560, down_proj 2560x10240, g_proj 16x2560 BF16)
//   + 1 tied LM-head (131072x2560 W8 for 4-bit arms, BF16 for dense BF16 baseline).
//   Uses a cold-SLC rotating ring (>600 MiB = >12x 48 MB SLC, RSS <= 1.3 GiB) so every
//   single projection hits true LPDDR5 DRAM.
static int run_bench_36l(MetalEngine &eng, const std::string &out_csv) {
    m1max_sense_ctx_t *sense = m1max_sense_create();
    if (!sense) { std::fprintf(stderr, "ERROR: m1max_sense_create failed\n"); return 1; }

    struct LayerProj { uint32_t R; uint32_t K; };
    const LayerProj w4_projs[5] = {
        {6144, 2560}, {2560, 4096}, {10240, 2560}, {10240, 2560}, {2560, 10240}
    };
    const uint32_t G_R = 16, G_K = 2560;
    const uint32_t LM_R = 131072, LM_K = 2560;
    const uint32_t N_LAYERS = 36;

    const char *arms[7] = {
        "bf16_dense", "ih4_fused", "ih4_unpacked_bf16",
        "lut4_fused", "lut4_h64_fused", "lut4_h512_fused", "lut4_h512_peel2_fused"
    };

    std::ofstream ofs(out_csv);
    ofs << "arm,logical_gib,med_ms_per_step,min_ms_per_step,p95_ms_per_step,steps_per_s,eff_gb_s,speedup_vs_bf16,"
        << "dcs_rd_gib_per_step,dcs_wr_gib_per_step,group13_slc_hit_rate,gpu_j_per_step,smc_phpc_w,smc_pmvr_w,"
        << "smc_soc_w,smc_psvr_w,smc_pstr_w,smc_soc_j_per_step,smc_psvr_j_per_step,smc_pstr_j_per_step,gpuph_weighted_mhz,gpuph_p6_locked,"
        << "smc_fallback,smc_valid_samples,smc_rejected_samples\n";

    uint32_t rng = 0x364B0001u;
    id<MTLBuffer> bX    = eng.alloc(10240 * sizeof(float));
    id<MTLBuffer> bXRot = eng.alloc(10240 * sizeof(float));
    id<MTLBuffer> bDiag = eng.alloc(10240 * sizeof(float));
    id<MTLBuffer> bY    = eng.alloc(LM_R * sizeof(float));
    float *xp = (float *)bX.contents, *dp = (float *)bDiag.contents;
    for (uint32_t k = 0; k < 10240; ++k) {
        xp[k] = rand_sym(rng) * 0.5f;
        dp[k] = (xorshift32(rng) & 1u) ? 1.0f : -1.0f;
    }

    double bf16_med_ms = 0.0;

    for (int ai = 0; ai < 7; ++ai) {
        std::string arm = arms[ai];
        BurstTelemetry bt;
        uint64_t logical_bytes = 0;

        @autoreleasepool {
            if (arm == "bf16_dense") {
                // 3 cold layers (600 MiB = 12.5x SLC) cycled 12x = 36 layers + full BF16 LM-head (640 MiB)
                const uint32_t RING_L = 3;
                struct BfLayer { id<MTLBuffer> p[5]; id<MTLBuffer> gp; };
                std::vector<BfLayer> layers(RING_L);
                for (uint32_t l = 0; l < RING_L; ++l) {
                    for (int pi = 0; pi < 5; ++pi) {
                        size_t sz = (size_t)w4_projs[pi].R * w4_projs[pi].K * 2;
                        layers[l].p[pi] = eng.alloc(sz);
                        std::memset(layers[l].p[pi].contents, (int)(0x3C + l + pi), sz);
                    }
                    layers[l].gp = eng.alloc((size_t)G_R * G_K * 2);
                    std::memset(layers[l].gp.contents, 0x3C, (size_t)G_R * G_K * 2);
                }
                size_t lm_sz = (size_t)LM_R * LM_K * 2;
                id<MTLBuffer> bLm = eng.alloc(lm_sz);
                std::memset(bLm.contents, 0x3C, lm_sz);

                uint64_t layer_b = (uint64_t)G_R * G_K * 2;
                for (int pi = 0; pi < 5; ++pi) layer_b += (uint64_t)w4_projs[pi].R * w4_projs[pi].K * 2;
                logical_bytes = (uint64_t)N_LAYERS * layer_b + lm_sz;

                bt = measure_burst(sense, 1, (double)logical_bytes, 2.5, [&]() {
                    id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:eng.pBf16];
                    [enc setBuffer:bX offset:0 atIndex:1];
                    [enc setBuffer:bY offset:0 atIndex:2];
                    for (uint32_t l = 0; l < N_LAYERS; ++l) {
                        uint32_t rl = l % RING_L;
                        for (int pi = 0; pi < 5; ++pi) {
                            uint32_t R = w4_projs[pi].R, K = w4_projs[pi].K;
                            [enc setBuffer:layers[rl].p[pi] offset:0 atIndex:0];
                            [enc setBytes:&R length:4 atIndex:3];
                            [enc setBytes:&K length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc setBuffer:layers[rl].gp offset:0 atIndex:0];
                        [enc setBytes:&G_R length:4 atIndex:3];
                        [enc setBytes:&G_K length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((G_R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc setBuffer:bLm offset:0 atIndex:0];
                    [enc setBytes:&LM_R length:4 atIndex:3];
                    [enc setBytes:&LM_K length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((LM_R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    return cb;
                });
                bf16_med_ms = bt.med_us * 1e-3;
            } else {
                // 12 cold W4 layers (638 MiB = 13.3x SLC) cycled 3x = 36 layers + full W8 LM-head (330 MiB) = 968 MiB RSS
                const uint32_t RING_L = 12;
                const bool is_ih4 = (arm == "ih4_fused" || arm == "ih4_unpacked_bf16");
                const bool is_unpacked = (arm == "ih4_unpacked_bf16");
                const uint32_t has_p2 = (arm == "lut4_h512_peel2_fused") ? 1u : 0u;

                size_t lm_q8_sz = (size_t)LM_R * LM_K;
                size_t lm_sc_sz = (size_t)LM_R * (LM_K / 64) * 2;
                id<MTLBuffer> bLmQ8 = eng.alloc(lm_q8_sz);
                id<MTLBuffer> bLmSc = eng.alloc(lm_sc_sz);
                std::memset(bLmQ8.contents, 0x25, lm_q8_sz);
                {
                    uint16_t *sp = (uint16_t *)bLmSc.contents;
                    uint16_t hv = f32_to_f16(0.01f);
                    for (size_t i = 0; i < (size_t)LM_R * (LM_K / 64); ++i) sp[i] = hv;
                }

                struct W4Layer {
                    id<MTLBuffer> a[5]; // coarse or qidx
                    id<MTLBuffer> b[5]; // fine (ih4 only)
                    id<MTLBuffer> s[5]; // scales_f16
                    id<MTLBuffer> pi[5];
                    id<MTLBuffer> pv[5];
                    id<MTLBuffer> gp;
                };
                std::vector<W4Layer> layers(RING_L);
                uint64_t layer_b = (uint64_t)G_R * G_K * 2;
                for (int pi = 0; pi < 5; ++pi) {
                    layer_b += (uint64_t)w4_projs[pi].R * (w4_projs[pi].K / 2)
                             + (uint64_t)w4_projs[pi].R * (w4_projs[pi].K / 64) * 2
                             + (has_p2 ? (uint64_t)w4_projs[pi].R * 12 : 0ull);
                }
                logical_bytes = (uint64_t)N_LAYERS * layer_b + lm_q8_sz + lm_sc_sz;

                for (uint32_t l = 0; l < RING_L; ++l) {
                    for (int pi = 0; pi < 5; ++pi) {
                        uint32_t R = w4_projs[pi].R, K = w4_projs[pi].K, ng = K / 64;
                        if (is_ih4) {
                            layers[l].a[pi] = eng.alloc((size_t)R * ng * 16);
                            layers[l].b[pi] = eng.alloc((size_t)R * ng * 16);
                            std::memset(layers[l].a[pi].contents, (int)(0x55 + l + pi), (size_t)R * ng * 16);
                            std::memset(layers[l].b[pi].contents, (int)(0xA3 + l + pi), (size_t)R * ng * 16);
                        } else {
                            layers[l].a[pi] = eng.alloc((size_t)R * (K / 2));
                            std::memset(layers[l].a[pi].contents, (int)(0x73 + l + pi), (size_t)R * (K / 2));
                            layers[l].pi[pi] = eng.alloc((size_t)R * 4);
                            layers[l].pv[pi] = eng.alloc((size_t)R * 8);
                            uint16_t *pip = (uint16_t *)layers[l].pi[pi].contents;
                            float *pvp = (float *)layers[l].pv[pi].contents;
                            for (uint32_t r = 0; r < R; ++r) {
                                pip[r * 2 + 0] = (uint16_t)(r % K);
                                pip[r * 2 + 1] = (uint16_t)((r * 7 + 13) % K);
                                pvp[r * 2 + 0] = 0.25f;
                                pvp[r * 2 + 1] = -0.15f;
                            }
                        }
                        layers[l].s[pi] = eng.alloc((size_t)R * ng * 2);
                        uint16_t *sp = (uint16_t *)layers[l].s[pi].contents;
                        uint16_t hv = f32_to_f16(0.03f);
                        for (size_t g = 0; g < (size_t)R * ng; ++g) sp[g] = hv;
                    }
                    layers[l].gp = eng.alloc((size_t)G_R * G_K * 2);
                    std::memset(layers[l].gp.contents, 0x3C, (size_t)G_R * G_K * 2);
                }

                id<MTLBuffer> bScratch = is_unpacked ? eng.alloc((size_t)10240 * 2560 * 2) : nil;
                uint32_t use_d0 = 0, use_d1 = 1;
                float sc1 = 1.0f, sc_h64 = 0.125f;

                bt = measure_burst(sense, 1, (double)logical_bytes, 2.5, [&]() {
                    id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t l = 0; l < N_LAYERS; ++l) {
                        uint32_t rl = l % RING_L;
                        for (int pi = 0; pi < 5; ++pi) {
                            uint32_t R = w4_projs[pi].R, K = w4_projs[pi].K, ng = K / 64;
                            if (arm == "ih4_fused") {
                                [enc setComputePipelineState:eng.pFwht64];
                                [enc setBuffer:bX offset:0 atIndex:0];
                                [enc setBuffer:bDiag offset:0 atIndex:1];
                                [enc setBuffer:bXRot offset:0 atIndex:2];
                                [enc setBytes:&K length:4 atIndex:3];
                                [enc setBytes:&use_d0 length:4 atIndex:4];
                                [enc setBytes:&sc1 length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                                [enc setComputePipelineState:eng.pIh4Fused];
                                [enc setBuffer:layers[rl].a[pi] offset:0 atIndex:0];
                                [enc setBuffer:layers[rl].b[pi] offset:0 atIndex:1];
                                [enc setBuffer:layers[rl].s[pi] offset:0 atIndex:2];
                                [enc setBuffer:bXRot offset:0 atIndex:3];
                                [enc setBuffer:bY offset:0 atIndex:4];
                                [enc setBytes:&R length:4 atIndex:5];
                                [enc setBytes:&K length:4 atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else if (arm == "ih4_unpacked_bf16") {
                                uint32_t tot_g = R * ng;
                                [enc setComputePipelineState:eng.pIh4Unpack];
                                [enc setBuffer:layers[rl].a[pi] offset:0 atIndex:0];
                                [enc setBuffer:layers[rl].b[pi] offset:0 atIndex:1];
                                [enc setBuffer:layers[rl].s[pi] offset:0 atIndex:2];
                                [enc setBuffer:bScratch offset:0 atIndex:3];
                                [enc setBytes:&tot_g length:4 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((tot_g + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                [enc setComputePipelineState:eng.pBf16];
                                [enc setBuffer:bScratch offset:0 atIndex:0];
                                [enc setBuffer:bX offset:0 atIndex:1];
                                [enc setBuffer:bY offset:0 atIndex:2];
                                [enc setBytes:&R length:4 atIndex:3];
                                [enc setBytes:&K length:4 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                id<MTLBuffer> x_in = bX;
                                if (arm == "lut4_h64_fused") {
                                    [enc setComputePipelineState:eng.pFwht64];
                                    [enc setBuffer:bX offset:0 atIndex:0];
                                    [enc setBuffer:bDiag offset:0 atIndex:1];
                                    [enc setBuffer:bXRot offset:0 atIndex:2];
                                    [enc setBytes:&K length:4 atIndex:3];
                                    [enc setBytes:&use_d1 length:4 atIndex:4];
                                    [enc setBytes:&sc_h64 length:4 atIndex:5];
                                    [enc dispatchThreadgroups:MTLSizeMake(K / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                    x_in = bXRot;
                                } else if (arm == "lut4_h512_fused" || arm == "lut4_h512_peel2_fused") {
                                    [enc setComputePipelineState:eng.pFwht512];
                                    [enc setBuffer:bX offset:0 atIndex:0];
                                    [enc setBuffer:bDiag offset:0 atIndex:1];
                                    [enc setBuffer:bXRot offset:0 atIndex:2];
                                    [enc setBytes:&K length:4 atIndex:3];
                                    [enc setBytes:&use_d1 length:4 atIndex:4];
                                    [enc dispatchThreadgroups:MTLSizeMake(K / 512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                    x_in = bXRot;
                                }
                                [enc setComputePipelineState:eng.pLut4Fused];
                                [enc setBuffer:layers[rl].a[pi] offset:0 atIndex:0];
                                [enc setBuffer:layers[rl].s[pi] offset:0 atIndex:1];
                                [enc setBuffer:x_in offset:0 atIndex:2];
                                [enc setBuffer:bX offset:0 atIndex:3];
                                [enc setBuffer:layers[rl].pi[pi] offset:0 atIndex:4];
                                [enc setBuffer:layers[rl].pv[pi] offset:0 atIndex:5];
                                [enc setBuffer:bY offset:0 atIndex:6];
                                [enc setBytes:&R length:4 atIndex:7];
                                [enc setBytes:&K length:4 atIndex:8];
                                [enc setBytes:&has_p2 length:4 atIndex:9];
                                [enc dispatchThreadgroups:MTLSizeMake((R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        }
                        // g_proj (16x2560 BF16)
                        [enc setComputePipelineState:eng.pBf16];
                        [enc setBuffer:layers[rl].gp offset:0 atIndex:0];
                        [enc setBuffer:bX offset:0 atIndex:1];
                        [enc setBuffer:bY offset:0 atIndex:2];
                        [enc setBytes:&G_R length:4 atIndex:3];
                        [enc setBytes:&G_K length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((G_R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    // Tied W8 LM-head (131072x2560)
                    [enc setComputePipelineState:eng.pW8];
                    [enc setBuffer:bLmQ8 offset:0 atIndex:0];
                    [enc setBuffer:bLmSc offset:0 atIndex:1];
                    [enc setBuffer:bX offset:0 atIndex:2];
                    [enc setBuffer:bY offset:0 atIndex:3];
                    [enc setBytes:&LM_R length:4 atIndex:4];
                    [enc setBytes:&LM_K length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((LM_R + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    return cb;
                });
            }
        }

        double med_ms = bt.med_us * 1e-3;
        double min_ms = bt.min_us * 1e-3;
        double p95_ms = bt.p95_us * 1e-3;
        double steps_s = 1000.0 / med_ms;
        double sp     = bf16_med_ms / med_ms;
        double log_gib = (double)logical_bytes / (1024.0 * 1024.0 * 1024.0);
        double dcs_rd_gib = bt.dcs_rd_mib / 1024.0;
        double dcs_wr_gib = bt.dcs_wr_mib / 1024.0;
        double gpu_j  = bt.gpu_mj * 1e-3;
        double soc_j  = bt.smc_soc_mj * 1e-3;
        double psvr_j = bt.smc_psvr_mj * 1e-3;
        double pstr_j = bt.smc_pstr_mj * 1e-3;

        ofs << arm << "," << std::fixed << std::setprecision(4) << log_gib << ","
            << std::setprecision(3) << med_ms << "," << min_ms << "," << p95_ms << ","
            << std::setprecision(2) << steps_s << "," << bt.eff_gb_s << ","
            << std::setprecision(3) << sp << ","
            << std::setprecision(4) << dcs_rd_gib << "," << dcs_wr_gib << ","
            << std::setprecision(4) << bt.slc_hit_rate << ","
            << std::setprecision(4) << gpu_j << ","
            << std::setprecision(2) << bt.smc_phpc_w << "," << bt.smc_pmvr_w << ","
            << bt.smc_soc_w << "," << bt.smc_psvr_w << "," << bt.smc_pstr_w << ","
            << std::setprecision(4) << soc_j << "," << psvr_j << "," << pstr_j << ","
            << std::setprecision(1) << bt.gpuph_mhz << "," << bt.p6_locked << ","
            << bt.smc_fallback << "," << bt.smc_valid << "," << bt.smc_rejected << "\n";
        std::printf("[36L %s] %.2f ms/step (%.2f steps/s, %.2fx BF16) | %.1f GB/s | DCS=%.3f GiB (SLC=%.1f%%) | GPU=%.3f PSTR=%.3f Rail=%.3f J/step | P6=%d (%.1f MHz) SMC_fb=%d\n",
                    arm.c_str(), med_ms, steps_s, sp, bt.eff_gb_s, dcs_rd_gib,
                    bt.slc_hit_rate * 100.0, gpu_j, pstr_j, soc_j, bt.p6_locked, bt.gpuph_mhz, bt.smc_fallback);
        if (bt.p6_locked != 1 || bt.smc_fallback != 0 || bt.gpu_mj <= 0.0) {
            std::fprintf(stderr, "FAIL-CLOSED: P6=%d smc_fallback=%d gpu_mj=%.4f on 36L %s\n",
                         bt.p6_locked, bt.smc_fallback, bt.gpu_mj, arm.c_str());
            m1max_sense_destroy(sense);
            return 2;
        }
    }
    m1max_sense_destroy(sense);
    return 0;
}
#endif

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::fprintf(stderr, "Usage: %s selftest | verify_real <mode> <R> <K> <dir> | bench_shapes <csv> | bench_36l <csv>\n", argv[0]);
            return 1;
        }
        MetalEngine eng;
        if (!eng.init()) return 1;
        std::string cmd = argv[1];
        if (cmd == "selftest") {
            return run_selftest(eng);
        }
        if (cmd == "verify_real") {
            if (argc < 6) { std::fprintf(stderr, "Usage: %s verify_real <mode> <R> <K> <dir>\n", argv[0]); return 1; }
            return run_verify_real_tensor(eng, argv[2], (uint32_t)std::stoul(argv[3]), (uint32_t)std::stoul(argv[4]), argv[5]);
        }
#if defined(HAVE_M1MAX_SENSE) && HAVE_M1MAX_SENSE
        if (cmd == "bench_shapes") {
            if (argc < 3) { std::fprintf(stderr, "Usage: %s bench_shapes <out.csv> [shape_idx]\n", argv[0]); return 1; }
            int sf = (argc >= 4) ? std::stoi(argv[3]) : -1;
            return run_bench_shapes(eng, argv[2], sf);
        }
        if (cmd == "bench_36l") {
            if (argc < 3) { std::fprintf(stderr, "Usage: %s bench_36l <out.csv>\n", argv[0]); return 1; }
            return run_bench_36l(eng, argv[2]);
        }
#else
        if (cmd == "bench_shapes" || cmd == "bench_36l") {
            std::fprintf(stderr, "ERROR: %s requires -DHAVE_M1MAX_SENSE=1 build\n", cmd.c_str());
            return 1;
        }
#endif
        std::fprintf(stderr, "ERROR: unknown command %s\n", cmd.c_str());
        return 1;
    }
}
