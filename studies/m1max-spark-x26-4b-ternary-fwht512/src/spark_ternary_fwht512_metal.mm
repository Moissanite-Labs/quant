// Clean-Room Apple7 Metal Engine: XHToken/Spark-X2.6-4B Ternary 5-Trits/Byte Bit-Slip + FWHT-512
//
// 100% Apache-2.0 clean-room implementation for Apple M1 Max (32-core Apple7, 32,768 B max TGEM):
//   - Exact base-3 5-trits/byte codec (0..242 bijective <-> {-1,0,+1}^5; 243..255 fail-closed poison -> NaN)
//   - Exact 143/80 = 1.7875 bits/w superblock on 640-aligned widths (K = 2560, 10240 -> 144/180 matrices)
//     and tail-exact 229/128 = 1.7890625 bits/w on K = 4096 = 6*640 + 256 (36/180 out_proj matrices; 820 B trits + 96 B meta)
//   - IEEE-754 binary16 bit-slip (0xC000C000u -> {+0,-0,+2,-2} * 0.5) + binary16 vs FP32 gain LUT
//   - Log-scale grid S(s) = 2^((s - 192) / 16), s in 0..255 (covers 2^-12..2^3.9375 cleanly for all 180 Spark matrices)
//   - Both 2-barrier Radix-8 TGEM FWHT-512 (2,048 B TGEM, H_8 x H_8 x H_8) and 0 B TGEM Register-Only FWHT-512
//   - Optional sparse Peel2 (2 FP32 channels/row) fused into down_proj GEMV
//   - Unpacked 2-bit bit-slip (35/16 = 2.1875 bpw), Dense BF16 baseline, BF16 g_proj, and Tied W8 Group-64 LM-Head
//   - Modes:
//       selftest
//       verify_real <mode> <R> <K> <dir>
//       bench_36l <out_csv>
//       bench_shapes <out_csv>
//
// Portable -DHAVE_M1MAX_SENSE=0/1 builds with -Wall -Wextra -Werror.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 0
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else
typedef struct m1max_sense_ctx m1max_sense_ctx_t;
typedef struct { uint64_t cntvct_ticks; } m1max_ior_snapshot_t;
typedef struct {
    double duration_s;
    int64_t gfx_fabric_rd_bytes;
    int64_t gfx_dcs_rd_bytes;
    int64_t gfx_dcs_wr_bytes;
    int64_t gpu_energy_nj;
    double gpu_avg_watts;
    double gpuph_weighted_mhz;
    double gpuph_active_duty;
    int32_t gpuph_p6_locked;
} m1max_ior_delta_t;
static inline m1max_sense_ctx_t *m1max_sense_create(void) { return nullptr; }
static inline void m1max_sense_destroy(m1max_sense_ctx_t *) {}
static inline uint64_t m1max_read_cntfrq(void) {
    uint64_t v = 24000000ULL;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}
static inline int m1max_ior_snapshot(m1max_sense_ctx_t *, m1max_ior_snapshot_t *) { return -1; }
static inline int m1max_ior_compute_delta(const m1max_ior_snapshot_t *, const m1max_ior_snapshot_t *,
                                          int64_t, m1max_ior_delta_t *o) {
    memset(o, 0, sizeof(*o));
    return -1;
}
static inline int m1max_smc_read_f32(m1max_sense_ctx_t *, const char[5], float *, uint32_t *) { return -1; }
#endif

static constexpr double kLogScaleBias    = 192.0;
static constexpr double kGainF16[4]      = {635.0 / 1024.0, 1761.0 / 2048.0, 1147.0 / 1024.0, 379.0 / 256.0};
static constexpr double kGainF32Dec[4]   = {0.62, 0.86, 1.12, 1.48};
static constexpr double kInvSqrt512_d    = 0.044194173824159216;

static inline uint64_t read_cntvct_ser() {
    uint64_t v;
    asm volatile("isb\nmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t sm64_next(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static bool check_cb_ok(id<MTLCommandBuffer> cb, const char *ctx) {
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "ERROR: Metal command buffer failed in %s (status=%ld)\n", ctx, (long)[cb status]);
        return false;
    }
    return true;
}

static inline uint16_t f32_to_f16_rne(float f) {
    __fp16 h = (__fp16)f;
    uint16_t b = 0;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b) {
    __fp16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)((u >> 16) | ((u & 0xFFFFu) ? 1u : 0u));
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static void build_log_scale_table(float out[256]) {
    for (int s = 0; s < 256; ++s) {
        out[s] = (float)std::exp2(((double)s - kLogScaleBias) / 16.0);
    }
}

static inline uint32_t trit_to_slip2(int t) {
    if (t == 1)  return 1u;
    if (t == -1) return 3u;
    return 0u;
}

static void build_trit_slip_table(uint32_t tbl[256]) {
    for (int b = 0; b < 256; ++b) {
        if (b >= 243) {
            tbl[b] = 1u; /* bit 0 = 1 poison flag */
        } else {
            int rem = b, t[5];
            for (int i = 0; i < 5; ++i) { t[i] = (rem % 3) - 1; rem /= 3; }
            tbl[b] = (trit_to_slip2(t[0]) << 14) | (trit_to_slip2(t[1]) << 30)
                   | (trit_to_slip2(t[2]) << 12) | (trit_to_slip2(t[3]) << 28)
                   | (trit_to_slip2(t[4]) << 10);
        }
    }
}

static inline uint8_t encode_5trits(const int8_t t[5]) {
    return (uint8_t)((t[0] + 1) + 3 * (t[1] + 1) + 9 * (t[2] + 1) + 27 * (t[3] + 1) + 81 * (t[4] + 1));
}

static inline uint32_t pack_16trits_u32(const int8_t t[16]) {
    uint32_t w = 0u;
    for (int k = 0; k < 8; ++k) {
        w |= (trit_to_slip2(t[2 * k])     << (14 - 2 * k));
        w |= (trit_to_slip2(t[2 * k + 1]) << (30 - 2 * k));
    }
    return w;
}

static inline uint32_t row_u32_for_k(uint32_t K) {
    uint32_t n_sb640 = K / 640u;
    uint32_t k_tail  = K - n_sb640 * 640u;
    return n_sb640 * 32u + (k_tail + 19u) / 20u;
}

static inline size_t ternary_5t_row_bytes(uint32_t K) {
    return (size_t)row_u32_for_k(K) * 4u + (size_t)(K / 128u) * 3u;
}

static inline size_t ternary_2b_row_bytes(uint32_t K) {
    return (size_t)(K / 16u) * 4u + (size_t)(K / 128u) * 3u;
}

static void cpu_fwht512_d512_fp64(const double *in, const int8_t *diag, double *out, uint32_t n_blocks) {
    for (uint32_t blk = 0; blk < n_blocks; ++blk) {
        double tmp[512];
        const double *src = in + (size_t)blk * 512u;
        const int8_t *d   = diag + (size_t)blk * 512u;
        for (int i = 0; i < 512; ++i) tmp[i] = src[i] * (double)d[i];
        for (int len = 1; len < 512; len <<= 1) {
            for (int i = 0; i < 512; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    double u = tmp[i + j], v = tmp[i + j + len];
                    tmp[i + j] = u + v;
                    tmp[i + j + len] = u - v;
                }
            }
        }
        double *dst = out + (size_t)blk * 512u;
        for (int i = 0; i < 512; ++i) dst[i] = tmp[i] * kInvSqrt512_d;
    }
}

struct ErrStats {
    double max_abs  = 0.0;
    double rmse     = 0.0;
    double rel_rmse = 0.0;
    int nan_count   = 0;
};

static ErrStats compare_vec(const float *got, const double *ref, uint32_t n) {
    ErrStats es;
    double sum_sq = 0.0, ref_sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { es.nan_count++; continue; }
        double d = (double)got[i] - ref[i];
        es.max_abs = std::max(es.max_abs, std::fabs(d));
        sum_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    es.rmse = std::sqrt(sum_sq / (double)n);
    es.rel_rmse = (ref_sq > 0.0) ? std::sqrt(sum_sq / ref_sq) : 0.0;
    return es;
}

static ErrStats compare_f32_f32(const float *a, const float *b, uint32_t n) {
    std::vector<double> bd(n);
    for (uint32_t i = 0; i < n; ++i) bd[i] = (double)b[i];
    return compare_vec(a, bd.data(), n);
}

/* Strict Tick-2+ AppleSMC multi-rail collector (PHPC, PMVR, PSTR, PSVR) with zero fallback */
struct SmcBurstReading {
    double phpc_w = 0.0;
    double pmvr_w = 0.0;
    double rail_sum_w = 0.0;
    double psvr_w = 0.0;
    double pstr_w = 0.0;
    int valid_samples = 0;
    int rejected_samples = 0;
    int fallback = 0;
};

struct SmcMultiTracker {
    uint32_t last_phpc_bits = 0;
    int ticks_seen = 0;
    double sum_phpc = 0.0, sum_pmvr = 0.0, sum_psvr = 0.0, sum_pstr = 0.0;
    int valid_samples = 0;
    int rejected_samples = 0;
};

static SmcMultiTracker smc_multi_start(m1max_sense_ctx_t *sense) {
    SmcMultiTracker tr;
    if (!sense) return tr;
    float v = 0.0f;
    uint32_t b = 0;
    if (m1max_smc_read_f32(sense, "PHPC", &v, &b) == 0) tr.last_phpc_bits = b;
    return tr;
}

static void smc_multi_poll(m1max_sense_ctx_t *sense, SmcMultiTracker &tr) {
    if (!sense) return;
    float vp = 0.0f, vm = 0.0f, vs = 0.0f, vt = 0.0f;
    uint32_t bp = 0, bm = 0, bs = 0, bt = 0;
    if (m1max_smc_read_f32(sense, "PHPC", &vp, &bp) == 0 && bp != tr.last_phpc_bits) {
        tr.last_phpc_bits = bp;
        tr.ticks_seen++;
        if (tr.ticks_seen >= 2) {
            int ok_m = m1max_smc_read_f32(sense, "PMVR", &vm, &bm);
            int ok_s = m1max_smc_read_f32(sense, "PSVR", &vs, &bs);
            int ok_t = m1max_smc_read_f32(sense, "PSTR", &vt, &bt);
            if (ok_m == 0 && ok_s == 0 && ok_t == 0 &&
                std::isfinite(vp) && std::isfinite(vm) && std::isfinite(vs) && std::isfinite(vt) &&
                vp > 0.0f && vm > 0.0f && vs > 0.0f && vt > 0.0f) {
                tr.sum_phpc += (double)vp;
                tr.sum_pmvr += (double)vm;
                tr.sum_psvr += (double)vs;
                tr.sum_pstr += (double)vt;
                tr.valid_samples++;
            } else {
                tr.rejected_samples++;
            }
        }
    }
}

static SmcBurstReading smc_multi_finish(const SmcMultiTracker &tr) {
    SmcBurstReading r;
    r.valid_samples = tr.valid_samples;
    r.rejected_samples = tr.rejected_samples;
    if (tr.valid_samples > 0) {
        double inv = 1.0 / (double)tr.valid_samples;
        r.phpc_w = tr.sum_phpc * inv;
        r.pmvr_w = tr.sum_pmvr * inv;
        r.rail_sum_w = r.phpc_w + r.pmvr_w;
        r.psvr_w = tr.sum_psvr * inv;
        r.pstr_w = tr.sum_pstr * inv;
        r.fallback = 0;
    } else {
        r.fallback = 1;
    }
    return r;
}

/* ---------- Metal Shader Source (Clean-Room Apple7) ---------- */
static const char *kMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

constant uint GAIN_MODE    [[function_constant(0)]]; /* 0 = binary16 dyadic LUT, 1 = FP32 decimal LUT */
constant uint CHECK_POISON [[function_constant(1)]]; /* 1 = fail-closed illegal-byte check, 0 = unchecked */
constant uint USE_PEEL2    [[function_constant(2)]]; /* 1 = add 2 FP32 residual channels/row, 0 = none */

constant float kInvSqrt512 = 0.04419417382415922f;

inline float get_gain_lut(uint idx) {
    if (GAIN_MODE == 0u) {
        constexpr float lut_f16[4] = {0.6201171875f, 0.85986328125f, 1.1201171875f, 1.48046875f};
        return lut_f16[idx & 3u];
    } else {
        constexpr float lut_f32[4] = {0.62f, 0.86f, 1.12f, 1.48f};
        return lut_f32[idx & 3u];
    }
}

inline float bf16_to_f32_m(ushort b) {
    return as_type<float>(uint(b) << 16);
}

/* P6 DVFS warmup kernel */
kernel void p6_warmup_fma(device float *out [[buffer(0)]],
                          constant uint &iters [[buffer(1)]],
                          uint tid [[thread_position_in_grid]]) {
    float4 a = float4(1.0001f + float(tid & 7u) * 1e-4f);
    float4 b = float4(0.9999f);
    float4 c = float4(0.5f);
    for (uint i = 0; i < iters; ++i) {
        a = fma(a, b, c);
        b = fma(b, a, c);
        c = fma(c, a, b);
        a = fma(a, c, b);
    }
    if (tid < 256u) out[tid] = a.x + b.y + c.z + a.w;
}

/* Exhaustive 65,536-pattern binary16 bit-slip check */
kernel void cert_bitslip_u16_gpu(device atomic_uint *stats [[buffer(0)]],
                                 uint tid [[thread_position_in_grid]]) {
    if (tid >= 65536u) return;
    uint32_t hi = (tid ^ 0xA55Au) & 0xFFFFu;
    uint32_t raw = tid | (hi << 16);
    half2 h = as_type<half2>(raw & 0xC000C000u) * half2(0.5h);
    if (isnan(h.x) || isinf(h.x) || isnan(h.y) || isinf(h.y)) {
        atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    }
    uint t_lo = (tid >> 14) & 3u;
    uint t_hi = (hi  >> 14) & 3u;
    uint16_t exp_lo = (t_lo == 0u) ? 0x0000u : (t_lo == 1u) ? 0x3C00u : (t_lo == 2u) ? 0x8000u : 0xBC00u;
    uint16_t exp_hi = (t_hi == 0u) ? 0x0000u : (t_hi == 1u) ? 0x3C00u : (t_hi == 2u) ? 0x8000u : 0xBC00u;
    if (as_type<ushort>(h.x) != exp_lo || as_type<ushort>(h.y) != exp_hi) {
        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&stats[2u + t_lo], 1u, memory_order_relaxed);
}

/* Exhaustive 256-byte base-3 codec + bit-slip check */
kernel void cert_codec_256_gpu(constant uint32_t *trit_slip [[buffer(0)]],
                               device atomic_uint *errs     [[buffer(1)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= 256u) return;
    uint32_t c = trit_slip[tid];
    if (tid >= 243u) {
        if ((c & 1u) == 0u) atomic_fetch_add_explicit(&errs[0], 1u, memory_order_relaxed);
        return;
    }
    if ((c & 1u) != 0u) atomic_fetch_add_explicit(&errs[0], 1u, memory_order_relaxed);
    half2 h01 = as_type<half2>(c & 0xC000C000u) * half2(0.5h);
    half2 h23 = as_type<half2>((c << 2) & 0xC000C000u) * half2(0.5h);
    half  h4  = as_type<half>(ushort((c << 4) & 0xC000u)) * half(0.5h);
    float got[5] = {float(h01.x), float(h01.y), float(h23.x), float(h23.y), float(h4)};
    uint rem = tid;
    for (uint i = 0; i < 5u; ++i) {
        float exp_v = float(int(rem % 3u) - 1);
        rem /= 3u;
        if (got[i] != exp_v) atomic_fetch_add_explicit(&errs[1], 1u, memory_order_relaxed);
    }
}

/* Zero-TGEM Register-Only FWHT-512 + D_512 (32 lanes x 16 regs = 1 block/TG, 0 B TGEM) */
kernel void fwht512_d512_reg(device const float *in_x   [[buffer(0)]],
                             device const char  *diag   [[buffer(1)]],
                             device float       *out_x  [[buffer(2)]],
                             constant uint      &n_blks [[buffer(3)]],
                             uint blk                   [[threadgroup_position_in_grid]],
                             uint lane                  [[thread_index_in_simdgroup]]) {
    if (blk >= n_blks) return;
    uint base = blk * 512u + lane * 16u;
    float r[16];
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) r[j] = in_x[base + j] * float(diag[base + j]);

    #pragma unroll
    for (uint i = 0; i < 16u; i += 2u) { float a = r[i], b = r[i+1u]; r[i] = a+b; r[i+1u] = a-b; }
    #pragma unroll
    for (uint i = 0; i < 16u; i += 4u) {
        float a0 = r[i], b0 = r[i+2u]; r[i] = a0+b0; r[i+2u] = a0-b0;
        float a1 = r[i+1u], b1 = r[i+3u]; r[i+1u] = a1+b1; r[i+3u] = a1-b1;
    }
    #pragma unroll
    for (uint i = 0; i < 16u; i += 8u) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) { float a = r[i+j], b = r[i+j+4u]; r[i+j] = a+b; r[i+j+4u] = a-b; }
    }
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) { float a = r[j], b = r[j+8u]; r[j] = a+b; r[j+8u] = a-b; }
    #pragma unroll
    for (uint s = 0; s < 5u; ++s) {
        ushort delta = ushort(1u << s);
        bool hi = ((lane & uint(delta)) != 0u);
        #pragma unroll
        for (uint j = 0; j < 16u; ++j) {
            float other = simd_shuffle_xor(r[j], delta);
            r[j] = hi ? (other - r[j]) : (r[j] + other);
        }
    }
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) out_x[base + j] = r[j] * kInvSqrt512;
}

/* 2-Barrier Radix-8 TGEM FWHT-512 + D_512 (64 threads/TG, 2,048 B TGEM, H_8 x H_8 x H_8) */
inline void fwht8_reg(thread float v[8]) {
    float a0 = v[0] + v[1], b0 = v[0] - v[1];
    float a1 = v[2] + v[3], b1 = v[2] - v[3];
    float a2 = v[4] + v[5], b2 = v[4] - v[5];
    float a3 = v[6] + v[7], b3 = v[6] - v[7];
    float c0 = a0 + a1, d0 = a0 - a1;
    float c1 = b0 + b1, d1 = b0 - b1;
    float c2 = a2 + a3, d2 = a2 - a3;
    float c3 = b2 + b3, d3 = b2 - b3;
    v[0] = c0 + c2; v[4] = c0 - c2;
    v[1] = c1 + c3; v[5] = c1 - c3;
    v[2] = d0 + d2; v[6] = d0 - d2;
    v[3] = d1 + d3; v[7] = d1 - d3;
}

kernel void fwht512_d512_tgem_radix8(device const float *in_x   [[buffer(0)]],
                                     device const char  *diag   [[buffer(1)]],
                                     device float       *out_x  [[buffer(2)]],
                                     constant uint      &n_blks [[buffer(3)]],
                                     threadgroup float  *smem   [[threadgroup(0)]],
                                     uint blk                   [[threadgroup_position_in_grid]],
                                     uint tid                   [[thread_index_in_threadgroup]]) {
    if (blk >= n_blks) return;
    uint base = blk * 512u;
    uint a_id = tid >> 3;
    uint c_id = tid & 7u;
    float v[8];

    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint idx = k * 64u + tid;
        v[k] = in_x[base + idx] * float(diag[base + idx]);
    }
    fwht8_reg(v);
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) smem[k * 64u + tid] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint b = 0; b < 8u; ++b) v[b] = smem[a_id * 64u + b * 8u + c_id];
    fwht8_reg(v);
    #pragma unroll
    for (uint b = 0; b < 8u; ++b) smem[a_id * 64u + b * 8u + c_id] = v[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint c = 0; c < 8u; ++c) v[c] = smem[tid * 8u + c];
    fwht8_reg(v);
    #pragma unroll
    for (uint c = 0; c < 8u; ++c) v[c] *= kInvSqrt512;
    device float4 *o4 = (device float4 *)(out_x + base + tid * 8u);
    o4[0] = float4(v[0], v[1], v[2], v[3]);
    o4[1] = float4(v[4], v[5], v[6], v[7]);
}

/* Dense BF16 GEMV (1 row/SIMDgroup, 4 SGs/TG = 128 threads/TG = 4 rows/TG -> full ~330+ GB/s bus saturation) */
kernel void gemv_bf16_dense(device const ushort4 *W [[buffer(0)]],
                            device const float4  *x [[buffer(1)]],
                            device float         *y [[buffer(2)]],
                            constant uint        &M [[buffer(3)]],
                            constant uint        &K [[buffer(4)]],
                            uint sg_id              [[simdgroup_index_in_threadgroup]],
                            uint tg_id              [[threadgroup_position_in_grid]],
                            uint lane               [[thread_index_in_simdgroup]]) {
    uint row = tg_id * 4u + sg_id;
    if (row >= M) return;
    uint k4 = K >> 2;
    device const ushort4 *wrow = W + (size_t)row * (size_t)k4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        ushort4 b = wrow[i];
        float4 w = float4(bf16_to_f32_m(b.x), bf16_to_f32_m(b.y), bf16_to_f32_m(b.z), bf16_to_f32_m(b.w));
        acc += dot(w, x[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}

/* Tied W8 Group-64 LM-Head GEMV (131072 x 2560, 1 row/SIMDgroup, 4 SGs/TG = 128 threads/TG) */
kernel void gemv_w8_lmhead(device const char4  *W_i8   [[buffer(0)]],
                           device const half   *scales [[buffer(1)]],
                           device const float4 *x      [[buffer(2)]],
                           device float        *y      [[buffer(3)]],
                           constant uint       &M      [[buffer(4)]],
                           constant uint       &K      [[buffer(5)]],
                           uint sg_id                  [[simdgroup_index_in_threadgroup]],
                           uint tg_id                  [[threadgroup_position_in_grid]],
                           uint lane                   [[thread_index_in_simdgroup]]) {
    uint row = tg_id * 4u + sg_id;
    if (row >= M) return;
    uint k4 = K >> 2;
    uint n_g64 = K >> 6;
    device const char4 *wrow = W_i8 + (size_t)row * (size_t)k4;
    device const half  *srow = scales + (size_t)row * (size_t)n_g64;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float s = float(srow[i >> 4]);
        acc += dot(float4(wrow[i]), x[i]) * s;
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}

/* Unpacked 2-bit bit-slip (35/16 = 2.1875 bpw exact on K=2560, 4096, 10240), 4 rows/SG x 4 SGs/TG (128 thr/TG = 16 rows/TG) */
kernel void gemv_ternary_2b_bitslip(device const uint32_t *W_u32  [[buffer(0)]],
                                    device const uint8_t  *scales [[buffer(1)]],
                                    device const uint16_t *gains  [[buffer(2)]],
                                    constant float        *log_s  [[buffer(3)]],
                                    device const float    *x      [[buffer(4)]],
                                    device float          *y      [[buffer(5)]],
                                    constant uint         &M      [[buffer(6)]],
                                    constant uint         &K      [[buffer(7)]],
                                    uint sg_id                    [[simdgroup_index_in_threadgroup]],
                                    uint tg_id                    [[threadgroup_position_in_grid]],
                                    uint lane                     [[thread_index_in_simdgroup]]) {
    uint r0 = (tg_id * 4u + sg_id) * 4u;
    if (r0 >= M) return;
    uint n_sb16 = K >> 4;
    uint n_g128 = K >> 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint sb = lane; sb < n_sb16; sb += 32u) {
        uint g = sb >> 3;
        uint loc = sb & 7u;
        device const float4 *x4 = (device const float4 *)(x + sb * 16u);
        float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            uint row = r0 + rr;
            uint g_idx = (uint(gains[(size_t)row * n_g128 + g]) >> (2u * loc)) & 3u;
            float eff_s = 0.5f * log_s[scales[(size_t)row * n_g128 + g]] * get_gain_lut(g_idx);
            uint32_t w32 = W_u32[(size_t)row * n_sb16 + sb];
            half2 t0 = as_type<half2>((w32 <<  0u) & 0xC000C000u);
            half2 t1 = as_type<half2>((w32 <<  2u) & 0xC000C000u);
            half2 t2 = as_type<half2>((w32 <<  4u) & 0xC000C000u);
            half2 t3 = as_type<half2>((w32 <<  6u) & 0xC000C000u);
            half2 t4 = as_type<half2>((w32 <<  8u) & 0xC000C000u);
            half2 t5 = as_type<half2>((w32 << 10u) & 0xC000C000u);
            half2 t6 = as_type<half2>((w32 << 12u) & 0xC000C000u);
            half2 t7 = as_type<half2>((w32 << 14u) & 0xC000C000u);
            float sub = dot(float4(t0.x, t0.y, t1.x, t1.y), xv0)
                      + dot(float4(t2.x, t2.y, t3.x, t3.y), xv1)
                      + dot(float4(t4.x, t4.y, t5.x, t5.y), xv2)
                      + dot(float4(t6.x, t6.y, t7.x, t7.y), xv3);
            acc[rr] += sub * eff_s;
        }
    }
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) acc[rr] = simd_sum(acc[rr]);
    if (lane == 0u) { y[r0+0u] = acc[0]; y[r0+1u] = acc[1]; y[r0+2u] = acc[2]; y[r0+3u] = acc[3]; }
}

/* Packed 5-trits/byte bit-slip (exact 143/80 on K=2560/10240; tail-exact 229/128 on K=4096) + optional Peel2, 128 thr/TG = 16 rows/TG */
kernel void gemv_ternary_5t_bitslip(device const uint32_t *trits_u32 [[buffer(0)]],
                                    device const uint8_t  *scales    [[buffer(1)]],
                                    device const uint16_t *gains     [[buffer(2)]],
                                    constant float        *log_s     [[buffer(3)]],
                                    constant uint32_t     *trit_slip [[buffer(4)]],
                                    device const float    *x         [[buffer(5)]],
                                    device float          *y         [[buffer(6)]],
                                    device atomic_uint    *poison_ct [[buffer(7)]],
                                    constant uint         &M         [[buffer(8)]],
                                    constant uint         &K         [[buffer(9)]],
                                    device const float    *x_orig    [[buffer(10)]],
                                    device const ushort2  *peel_idx  [[buffer(11)]],
                                    device const float2   *peel_val  [[buffer(12)]],
                                    uint sg_id                       [[simdgroup_index_in_threadgroup]],
                                    uint tg_id                       [[threadgroup_position_in_grid]],
                                    uint lane                        [[thread_index_in_simdgroup]]) {
    uint r0 = (tg_id * 4u + sg_id) * 4u;
    if (r0 >= M) return;
    uint n_sb640  = K / 640u;
    uint k_tail   = K - n_sb640 * 640u;
    uint tail_u32 = (k_tail + 19u) / 20u;
    uint n_g128   = K >> 7;
    uint row_u32  = n_sb640 * 32u + tail_u32;

    uint j_lane = lane * 20u;
    uint sb16_0 = j_lane >> 4;
    uint sb16_1 = sb16_0 + 1u;
    uint ph = lane & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint bad[4]  = {0u, 0u, 0u, 0u};

    for (uint sb = 0; sb < n_sb640; ++sb) {
        device const float4 *x4 = (device const float4 *)(x + sb * 640u + j_lane);
        float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3], xv4 = x4[4];
        uint g0 = sb * 5u + (sb16_0 >> 3); uint l0 = sb16_0 & 7u;
        uint g1 = sb * 5u + (sb16_1 >> 3); uint l1 = sb16_1 & 7u;

        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            uint row = r0 + rr;
            float s0 = 0.5f * log_s[scales[(size_t)row * n_g128 + g0]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g0]) >> (2u * l0)) & 3u);
            float s1 = 0.5f * log_s[scales[(size_t)row * n_g128 + g1]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g1]) >> (2u * l1)) & 3u);
            float m1 = (ph <= 2u) ? s0 : s1;
            float m2 = (ph <= 1u) ? s0 : s1;
            float m3 = (ph == 0u) ? s0 : s1;

            uint32_t pack4 = trits_u32[(size_t)row * row_u32 + sb * 32u + lane];
            uint32_t c0 = trit_slip[(pack4 >>  0u) & 0xFFu];
            uint32_t c1 = trit_slip[(pack4 >>  8u) & 0xFFu];
            uint32_t c2 = trit_slip[(pack4 >> 16u) & 0xFFu];
            uint32_t c3 = trit_slip[(pack4 >> 24u) & 0xFFu];
            if (CHECK_POISON != 0u) bad[rr] |= ((c0 | c1 | c2 | c3) & 1u);

            half2 a01 = as_type<half2>(c0 & 0xC000C000u);
            half2 a23 = as_type<half2>((c0 << 2) & 0xC000C000u);
            half  a4  = as_type<half>(ushort((c0 << 4) & 0xC000u));
            half2 b01 = as_type<half2>(c1 & 0xC000C000u);
            half2 b23 = as_type<half2>((c1 << 2) & 0xC000C000u);
            half  b4  = as_type<half>(ushort((c1 << 4) & 0xC000u));
            half2 e01 = as_type<half2>(c2 & 0xC000C000u);
            half2 e23 = as_type<half2>((c2 << 2) & 0xC000C000u);
            half  e4  = as_type<half>(ushort((c2 << 4) & 0xC000u));
            half2 f01 = as_type<half2>(c3 & 0xC000C000u);
            half2 f23 = as_type<half2>((c3 << 2) & 0xC000C000u);
            half  f4  = as_type<half>(ushort((c3 << 4) & 0xC000u));

            float d0 = dot(float4(a01.x, a01.y, a23.x, a23.y), xv0);
            float d1 = dot(float4(a4,    b01.x, b01.y, b23.x), xv1);
            float d2 = dot(float4(b23.y, b4,    e01.x, e01.y), xv2);
            float d3 = dot(float4(e23.x, e23.y, e4,    f01.x), xv3);
            float d4 = dot(float4(f01.y, f23.x, f23.y, f4   ), xv4);
            acc[rr] += d0 * s0 + d1 * m1 + d2 * m2 + d3 * m3 + d4 * s1;
        }
    }

    /* Tail-exact path for K % 640 != 0 (e.g. out_proj K = 4096 = 6*640 + 256, 13 uint32s) */
    if (k_tail > 0u && lane < tail_u32) {
        uint j_base = n_sb640 * 640u + j_lane;
        float4 xv0 = (j_base +  0u < K) ? *(device const float4 *)(x + j_base +  0u) : float4(0.0f);
        float4 xv1 = (j_base +  4u < K) ? *(device const float4 *)(x + j_base +  4u) : float4(0.0f);
        float4 xv2 = (j_base +  8u < K) ? *(device const float4 *)(x + j_base +  8u) : float4(0.0f);
        float4 xv3 = (j_base + 12u < K) ? *(device const float4 *)(x + j_base + 12u) : float4(0.0f);
        float4 xv4 = (j_base + 16u < K) ? *(device const float4 *)(x + j_base + 16u) : float4(0.0f);
        uint t_sb0 = j_base >> 4;
        uint t_sb1 = min(t_sb0 + 1u, (K >> 4) - 1u);
        uint g0 = t_sb0 >> 3; uint l0 = t_sb0 & 7u;
        uint g1 = t_sb1 >> 3; uint l1 = t_sb1 & 7u;

        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            uint row = r0 + rr;
            float s0 = 0.5f * log_s[scales[(size_t)row * n_g128 + g0]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g0]) >> (2u * l0)) & 3u);
            float s1 = 0.5f * log_s[scales[(size_t)row * n_g128 + g1]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g1]) >> (2u * l1)) & 3u);
            float m1 = (ph <= 2u) ? s0 : s1;
            float m2 = (ph <= 1u) ? s0 : s1;
            float m3 = (ph == 0u) ? s0 : s1;

            uint32_t pack4 = trits_u32[(size_t)row * row_u32 + n_sb640 * 32u + lane];
            uint32_t c0 = trit_slip[(pack4 >>  0u) & 0xFFu];
            uint32_t c1 = trit_slip[(pack4 >>  8u) & 0xFFu];
            uint32_t c2 = trit_slip[(pack4 >> 16u) & 0xFFu];
            uint32_t c3 = trit_slip[(pack4 >> 24u) & 0xFFu];
            if (CHECK_POISON != 0u) bad[rr] |= ((c0 | c1 | c2 | c3) & 1u);

            half2 a01 = as_type<half2>(c0 & 0xC000C000u);
            half2 a23 = as_type<half2>((c0 << 2) & 0xC000C000u);
            half  a4  = as_type<half>(ushort((c0 << 4) & 0xC000u));
            half2 b01 = as_type<half2>(c1 & 0xC000C000u);
            half2 b23 = as_type<half2>((c1 << 2) & 0xC000C000u);
            half  b4  = as_type<half>(ushort((c1 << 4) & 0xC000u));
            half2 e01 = as_type<half2>(c2 & 0xC000C000u);
            half2 e23 = as_type<half2>((c2 << 2) & 0xC000C000u);
            half  e4  = as_type<half>(ushort((c2 << 4) & 0xC000u));
            half2 f01 = as_type<half2>(c3 & 0xC000C000u);
            half2 f23 = as_type<half2>((c3 << 2) & 0xC000C000u);
            half  f4  = as_type<half>(ushort((c3 << 4) & 0xC000u));

            float d0 = dot(float4(a01.x, a01.y, a23.x, a23.y), xv0);
            float d1 = dot(float4(a4,    b01.x, b01.y, b23.x), xv1);
            float d2 = dot(float4(b23.y, b4,    e01.x, e01.y), xv2);
            float d3 = dot(float4(e23.x, e23.y, e4,    f01.x), xv3);
            float d4 = dot(float4(f01.y, f23.x, f23.y, f4   ), xv4);
            acc[rr] += d0 * s0 + d1 * m1 + d2 * m2 + d3 * m3 + d4 * s1;
        }
    }

    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
        float sum = simd_sum(acc[rr]);
        if (USE_PEEL2 != 0u && lane == 0u) {
            ushort2 pi = peel_idx[r0 + rr];
            float2  pv = peel_val[r0 + rr];
            sum += pv.x * x_orig[pi.x] + pv.y * x_orig[pi.y];
        }
        if (CHECK_POISON != 0u) {
            bool poisoned = simd_any(bad[rr] != 0u);
            if (lane == 0u) {
                if (poisoned) {
                    y[r0 + rr] = NAN;
                    atomic_fetch_add_explicit(poison_ct, 1u, memory_order_relaxed);
                } else {
                    y[r0 + rr] = sum;
                }
            }
        } else {
            if (lane == 0u) y[r0 + rr] = sum;
        }
    }
}
)";

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                            uint32_t gain_mode, uint32_t check_poison, uint32_t use_peel2) {
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&gain_mode    type:MTLDataTypeUInt atIndex:0];
    [fc setConstantValue:&check_poison type:MTLDataTypeUInt atIndex:1];
    [fc setConstantValue:&use_peel2    type:MTLDataTypeUInt atIndex:2];
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) {
        fprintf(stderr, "ERROR: fn(%s) failed: %s\n", [name UTF8String], err ? [[err localizedDescription] UTF8String] : "nil");
        exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "ERROR: PSO(%s) failed: %s\n", [name UTF8String], err ? [[err localizedDescription] UTF8String] : "nil");
        exit(1);
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_plain(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "ERROR: plain fn(%s) nil\n", [name UTF8String]); exit(1); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "ERROR: plain PSO(%s) failed: %s\n", [name UTF8String], err ? [[err localizedDescription] UTF8String] : "nil"); exit(1); }
    return pso;
}

static bool read_raw_file(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t)sz);
    return (sz == 0) ? true : (bool)f.read((char *)out.data(), sz);
}

struct TernaryHostMat {
    uint32_t M = 0, K = 0, row_u32 = 0, g_per_row = 0;
    std::vector<uint32_t> trits_5u32;
    std::vector<uint32_t> trits_2b;
    std::vector<uint8_t>  scales_u8;
    std::vector<uint16_t> gains_u16;
    std::vector<uint16_t> bf16_mat;
    std::vector<uint16_t> peel_idx; /* 2*M */
    std::vector<float>    peel_val; /* 2*M */
};

static TernaryHostMat synth_ternary_mat(uint32_t M, uint32_t K, uint64_t seed, const float log_s[256]) {
    TernaryHostMat mat;
    mat.M = M; mat.K = K;
    mat.row_u32 = row_u32_for_k(K);
    mat.g_per_row = K / 128u;
    uint32_t u32_2b_row = K / 16u;
    mat.trits_5u32.assign((size_t)M * mat.row_u32, 0u);
    mat.trits_2b.assign((size_t)M * u32_2b_row, 0u);
    mat.scales_u8.resize((size_t)M * mat.g_per_row);
    mat.gains_u16.resize((size_t)M * mat.g_per_row);
    mat.bf16_mat.resize((size_t)M * K);
    mat.peel_idx.resize((size_t)M * 2u);
    mat.peel_val.resize((size_t)M * 2u);

    uint64_t rng = seed;
    std::vector<int8_t> row_t(K + 20u, 0);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t g = 0; g < mat.g_per_row; ++g) {
            uint64_t z = sm64_next(&rng);
            mat.scales_u8[(size_t)r * mat.g_per_row + g] = (uint8_t)(112u + (z & 47u));
            mat.gains_u16[(size_t)r * mat.g_per_row + g] = (uint16_t)((z >> 16) & 0xFFFFu);
        }
        uint32_t row_bytes = mat.row_u32 * 4u;
        uint8_t *dst_b = (uint8_t *)(mat.trits_5u32.data() + (size_t)r * mat.row_u32);
        for (uint32_t j = 0; j < K; ++j) row_t[j] = (int8_t)((int)(sm64_next(&rng) % 3ULL) - 1);
        for (uint32_t j = K; j < K + 20u; ++j) row_t[j] = 0;
        for (uint32_t bi = 0; bi < row_bytes; ++bi) {
            dst_b[bi] = encode_5trits(&row_t[bi * 5u]);
        }
        for (uint32_t sb = 0; sb < u32_2b_row; ++sb) {
            mat.trits_2b[(size_t)r * u32_2b_row + sb] = pack_16trits_u32(&row_t[sb * 16u]);
        }
        for (uint32_t j = 0; j < K; ++j) {
            uint32_t g = j >> 7, loc = (j >> 4) & 7u;
            uint32_t gi = (mat.gains_u16[(size_t)r * mat.g_per_row + g] >> (2u * loc)) & 3u;
            float w = (float)row_t[j] * log_s[mat.scales_u8[(size_t)r * mat.g_per_row + g]] * (float)kGainF16[gi];
            mat.bf16_mat[(size_t)r * K + j] = f32_to_bf16_rne(w);
        }
        uint64_t zp = sm64_next(&rng);
        mat.peel_idx[r * 2u + 0u] = (uint16_t)(zp % K);
        mat.peel_idx[r * 2u + 1u] = (uint16_t)(((zp >> 16) + 7u) % K);
        mat.peel_val[r * 2u + 0u] = ((int32_t)((zp >> 32) & 1023u) - 512) * 0.002f;
        mat.peel_val[r * 2u + 1u] = ((int32_t)((zp >> 44) & 1023u) - 512) * 0.002f;
    }
    return mat;
}

static void cpu_ternary_fp64(const TernaryHostMat &mat, const float log_s[256], const float *x,
                             bool use_peel, const float *x_orig, int gain_mode, std::vector<double> &y_out) {
    const double *glut = (gain_mode == 0) ? kGainF16 : kGainF32Dec;
    y_out.assign(mat.M, 0.0);
    for (uint32_t r = 0; r < mat.M; ++r) {
        double acc = 0.0;
        const uint8_t  *rb = (const uint8_t *)(mat.trits_5u32.data() + (size_t)r * mat.row_u32);
        const uint8_t  *rs = mat.scales_u8.data() + (size_t)r * mat.g_per_row;
        const uint16_t *rg = mat.gains_u16.data() + (size_t)r * mat.g_per_row;
        for (uint32_t j = 0; j < mat.K; ++j) {
            uint32_t bi = j / 5u, rem = rb[bi];
            for (uint32_t k = 0; k < j % 5u; ++k) rem /= 3u;
            int t = (int)(rem % 3u) - 1;
            uint32_t g = j >> 7, loc = (j >> 4) & 7u;
            uint32_t gi = (rg[g] >> (2u * loc)) & 3u;
            double w = (double)t * (double)log_s[rs[g]] * glut[gi];
            acc += w * (double)x[j];
        }
        if (use_peel) {
            acc += (double)mat.peel_val[r * 2u + 0u] * (double)x_orig[mat.peel_idx[r * 2u + 0u]];
            acc += (double)mat.peel_val[r * 2u + 1u] * (double)x_orig[mat.peel_idx[r * 2u + 1u]];
        }
        y_out[r] = acc;
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <selftest | verify_real <mode> <R> <K> <dir> | bench_36l <csv> | bench_shapes <csv>>\n", argv[0]);
            return 1;
        }
        std::string cmd = argv[1];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "ERROR: No Metal device found.\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR: Metal shader compilation failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }

        float log_s_host[256];
        uint32_t trit_slip_host[256];
        build_log_scale_table(log_s_host);
        build_trit_slip_table(trit_slip_host);
        id<MTLBuffer> bLogS     = [dev newBufferWithBytes:log_s_host     length:sizeof(log_s_host)     options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTritSlip = [dev newBufferWithBytes:trit_slip_host length:sizeof(trit_slip_host) options:MTLResourceStorageModeShared];

        id<MTLComputePipelineState> pRef          = make_pso_plain(dev, lib, @"p6_warmup_fma");
        id<MTLComputePipelineState> pCertBitslip  = make_pso_plain(dev, lib, @"cert_bitslip_u16_gpu");
        id<MTLComputePipelineState> pCertCodec    = make_pso_plain(dev, lib, @"cert_codec_256_gpu");
        id<MTLComputePipelineState> pFwhtReg      = make_pso_plain(dev, lib, @"fwht512_d512_reg");
        id<MTLComputePipelineState> pFwhtR8       = make_pso_plain(dev, lib, @"fwht512_d512_tgem_radix8");
        id<MTLComputePipelineState> pBf16         = make_pso_plain(dev, lib, @"gemv_bf16_dense");
        id<MTLComputePipelineState> pW8           = make_pso_plain(dev, lib, @"gemv_w8_lmhead");
        id<MTLComputePipelineState> p2bF16        = make_pso(dev, lib, @"gemv_ternary_2b_bitslip", 0u, 0u, 0u);
        id<MTLComputePipelineState> p5tChkF16     = make_pso(dev, lib, @"gemv_ternary_5t_bitslip", 0u, 1u, 0u);
        id<MTLComputePipelineState> p5tChkF32     = make_pso(dev, lib, @"gemv_ternary_5t_bitslip", 1u, 1u, 0u);
        id<MTLComputePipelineState> p5tUnchF16    = make_pso(dev, lib, @"gemv_ternary_5t_bitslip", 0u, 0u, 0u);
        id<MTLComputePipelineState> p5tPeelChkF16 = make_pso(dev, lib, @"gemv_ternary_5t_bitslip", 0u, 1u, 1u);

        /* =====================================================================
         * MODE 1: SELFTEST (NaN-hardened, all kernels + K=4096 tail + 26 poison + telemetry)
         * ===================================================================== */
        if (cmd == "selftest") {
            if (argc != 2) { fprintf(stderr, "ERROR: selftest takes no extra arguments\n"); return 1; }
            printf("[Device] %s | maxTGEM=%lu B | HAVE_M1MAX_SENSE=%d\n",
                   [[dev name] UTF8String], (unsigned long)[dev maxThreadgroupMemoryLength], HAVE_M1MAX_SENSE);

            /* 1. Codec & bit-slip GPU certs */
            id<MTLBuffer> bStats = [dev newBufferWithLength:24 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCErrs = [dev newBufferWithLength:8  options:MTLResourceStorageModeShared];
            memset(bStats.contents, 0, 24); memset(bCErrs.contents, 0, 8);
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pCertBitslip]; [e setBuffer:bStats offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e setComputePipelineState:pCertCodec]; [e setBuffer:bTritSlip offset:0 atIndex:0]; [e setBuffer:bCErrs offset:0 atIndex:1];
                [e dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (!check_cb_ok(cb, "selftest_certs")) return 1;
            }
            uint32_t *st = (uint32_t *)bStats.contents;
            uint32_t *ce = (uint32_t *)bCErrs.contents;
            if (st[0] != 0u || st[1] != 0u || st[2] != 16384u || st[3] != 16384u || st[4] != 16384u || st[5] != 16384u || (ce[0] + ce[1]) != 0u) {
                fprintf(stderr, "ERROR: Codec/bitslip GPU cert failed!\n");
                return 1;
            }

            /* 2. FWHT-512 + D_512 (reg_0B & tgem_radix8) + orthogonality across 20 blocks (K=10240) */
            uint32_t f_blks = 20u, f_n = f_blks * 512u;
            id<MTLBuffer> bFxIn = [dev newBufferWithLength:f_n * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bFxD  = [dev newBufferWithLength:f_n     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bFx1  = [dev newBufferWithLength:f_n     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bFxRg = [dev newBufferWithLength:f_n * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bFxR8 = [dev newBufferWithLength:f_n * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bFxIv = [dev newBufferWithLength:f_n * 4 options:MTLResourceStorageModeShared];
            float *pfx = (float *)bFxIn.contents;
            int8_t *pfd = (int8_t *)bFxD.contents, *pf1 = (int8_t *)bFx1.contents;
            std::vector<double> fx_d(f_n), fx_ref(f_n);
            uint64_t rng = 0x51A4B512ULL;
            for (uint32_t i = 0; i < f_n; ++i) {
                uint64_t z = sm64_next(&rng);
                pfx[i] = (float)((int32_t)(z & 0xFFFFu) - 32768) * (1.0f / 8192.0f);
                fx_d[i] = (double)pfx[i];
                pfd[i] = ((z >> 18) & 1u) ? 1 : -1;
                pf1[i] = 1;
            }
            cpu_fwht512_d512_fp64(fx_d.data(), pfd, fx_ref.data(), f_blks);
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pFwhtReg];
                [e setBuffer:bFxIn offset:0 atIndex:0]; [e setBuffer:bFxD offset:0 atIndex:1];
                [e setBuffer:bFxRg offset:0 atIndex:2]; [e setBytes:&f_blks length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(f_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e setComputePipelineState:pFwhtR8];
                [e setBuffer:bFxIn offset:0 atIndex:0]; [e setBuffer:bFxD offset:0 atIndex:1];
                [e setBuffer:bFxR8 offset:0 atIndex:2]; [e setBytes:&f_blks length:4 atIndex:3];
                [e setThreadgroupMemoryLength:2048 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(f_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setBuffer:bFxR8 offset:0 atIndex:0]; [e setBuffer:bFx1 offset:0 atIndex:1];
                [e setBuffer:bFxIv offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(f_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (!check_cb_ok(cb, "selftest_fwht512")) return 1;
            }
            ErrStats eFwRg = compare_vec((const float *)bFxRg.contents, fx_ref.data(), f_n);
            ErrStats eFwR8 = compare_vec((const float *)bFxR8.contents, fx_ref.data(), f_n);
            int ortho_nans = 0; double ortho_err = 0.0;
            const float *piv = (const float *)bFxIv.contents;
            for (uint32_t i = 0; i < f_n; ++i) {
                if (!std::isfinite(piv[i])) ortho_nans++;
                else ortho_err = std::max(ortho_err, std::fabs((double)piv[i] * (double)pfd[i] - fx_d[i]));
            }
            if (eFwRg.nan_count || eFwR8.nan_count || ortho_nans || eFwRg.max_abs > 1e-4 || eFwR8.max_abs > 1e-4 || ortho_err > 1e-4) {
                fprintf(stderr, "ERROR: FWHT-512 selftest failed (rg=%.3e r8=%.3e ortho=%.3e nans=%d)\n",
                        eFwRg.max_abs, eFwR8.max_abs, ortho_err, eFwRg.nan_count + eFwR8.nan_count + ortho_nans);
                return 1;
            }

            /* 3. All GEMV kernels on K=2560, K=4096 (tail-exact 6*640+256), AND K=10240 + W8 LM head + 39 multi-lane poison */
            uint32_t test_Ks[3] = {2560u, 4096u, 10240u};
            int poison_caught_total = 0;
            for (int ti = 0; ti < 3; ++ti) {
                uint32_t M0 = 128u, K0 = test_Ks[ti];
                TernaryHostMat mat = synth_ternary_mat(M0, K0, 0xABC000ULL + (uint64_t)ti, log_s_host);
                std::vector<float> hx(K0), hx_orig(K0);
                for (uint32_t i = 0; i < K0; ++i) {
                    hx[i]      = (float)((int32_t)(sm64_next(&rng) & 1023u) - 512) * 0.01f;
                    hx_orig[i] = (float)((int32_t)(sm64_next(&rng) & 1023u) - 512) * 0.01f;
                }
                std::vector<double> ref_t, ref_t32, ref_tp, ref_bf(M0, 0.0), ref_w8(M0, 0.0);
                cpu_ternary_fp64(mat, log_s_host, hx.data(), false, hx_orig.data(), 0, ref_t);
                cpu_ternary_fp64(mat, log_s_host, hx.data(), false, hx_orig.data(), 1, ref_t32);
                cpu_ternary_fp64(mat, log_s_host, hx.data(), true,  hx_orig.data(), 0, ref_tp);
                for (uint32_t r = 0; r < M0; ++r) {
                    double a = 0.0;
                    for (uint32_t j = 0; j < K0; ++j) a += (double)bf16_to_f32(mat.bf16_mat[(size_t)r * K0 + j]) * (double)hx[j];
                    ref_bf[r] = a;
                }
                std::vector<int8_t> w8_q((size_t)M0 * K0);
                std::vector<uint16_t> w8_s((size_t)M0 * (K0 / 64u));
                for (size_t i = 0; i < w8_q.size(); ++i) w8_q[i] = (int8_t)((int)(sm64_next(&rng) % 251ULL) - 125);
                for (size_t i = 0; i < w8_s.size(); ++i) w8_s[i] = f32_to_f16_rne(0.002f + (float)(sm64_next(&rng) & 31u) * 0.0005f);
                for (uint32_t r = 0; r < M0; ++r) {
                    double a = 0.0;
                    for (uint32_t j = 0; j < K0; ++j) {
                        a += (double)w8_q[(size_t)r * K0 + j] * (double)f16_to_f32(w8_s[(size_t)r * (K0 / 64u) + (j >> 6)]) * (double)hx[j];
                    }
                    ref_w8[r] = a;
                }

                id<MTLBuffer> b5t = [dev newBufferWithBytes:mat.trits_5u32.data() length:mat.trits_5u32.size()*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b2b = [dev newBufferWithBytes:mat.trits_2b.data()   length:mat.trits_2b.size()*4   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSc = [dev newBufferWithBytes:mat.scales_u8.data()  length:mat.scales_u8.size()    options:MTLResourceStorageModeShared];
                id<MTLBuffer> bGn = [dev newBufferWithBytes:mat.gains_u16.data()  length:mat.gains_u16.size()*2  options:MTLResourceStorageModeShared];
                id<MTLBuffer> bBf = [dev newBufferWithBytes:mat.bf16_mat.data()   length:mat.bf16_mat.size()*2   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bWq = [dev newBufferWithBytes:w8_q.data()           length:w8_q.size()             options:MTLResourceStorageModeShared];
                id<MTLBuffer> bWs = [dev newBufferWithBytes:w8_s.data()           length:w8_s.size()*2           options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPi = [dev newBufferWithBytes:mat.peel_idx.data()   length:mat.peel_idx.size()*2   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPv = [dev newBufferWithBytes:mat.peel_val.data()   length:mat.peel_val.size()*4   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bX  = [dev newBufferWithBytes:hx.data()             length:K0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bXo = [dev newBufferWithBytes:hx_orig.data()        length:K0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY5  = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY53 = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYu  = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYp = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY2 = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYb = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYw = [dev newBufferWithLength:M0*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPo = [dev newBufferWithLength:4    options:MTLResourceStorageModeShared];
                memset(bPo.contents, 0, 4);
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p5tChkF16];
                    [e setBuffer:b5t offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1]; [e setBuffer:bGn offset:0 atIndex:2];
                    [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bX offset:0 atIndex:5];
                    [e setBuffer:bY5 offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                    [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                    [e setBuffer:bXo offset:0 atIndex:10]; [e setBuffer:bPi offset:0 atIndex:11]; [e setBuffer:bPv offset:0 atIndex:12];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:p5tChkF32]; [e setBuffer:bY53 offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:p5tUnchF16]; [e setBuffer:bYu offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:p5tPeelChkF16]; [e setBuffer:bYp offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:p2bF16];
                    [e setBuffer:b2b offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1]; [e setBuffer:bGn offset:0 atIndex:2];
                    [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bX offset:0 atIndex:4]; [e setBuffer:bY2 offset:0 atIndex:5];
                    [e setBytes:&M0 length:4 atIndex:6]; [e setBytes:&K0 length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:pBf16];
                    [e setBuffer:bBf offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bYb offset:0 atIndex:2];
                    [e setBytes:&M0 length:4 atIndex:3]; [e setBytes:&K0 length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:pW8];
                    [e setBuffer:bWq offset:0 atIndex:0]; [e setBuffer:bWs offset:0 atIndex:1]; [e setBuffer:bX offset:0 atIndex:2];
                    [e setBuffer:bYw offset:0 atIndex:3]; [e setBytes:&M0 length:4 atIndex:4]; [e setBytes:&K0 length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (!check_cb_ok(cb, "selftest_gemv")) return 1;
                }
                ErrStats e5  = compare_vec((const float *)bY5.contents,  ref_t.data(),   M0);
                ErrStats e53 = compare_vec((const float *)bY53.contents, ref_t32.data(), M0);
                ErrStats eu  = compare_vec((const float *)bYu.contents,  ref_t.data(),   M0);
                ErrStats ed  = compare_f32_f32((const float *)bY5.contents, (const float *)bYu.contents, M0);
                ErrStats ep  = compare_vec((const float *)bYp.contents,  ref_tp.data(),  M0);
                ErrStats e2  = compare_vec((const float *)bY2.contents,  ref_t.data(),   M0);
                ErrStats eb  = compare_vec((const float *)bYb.contents,  ref_bf.data(),  M0);
                ErrStats ew  = compare_vec((const float *)bYw.contents,  ref_w8.data(),  M0);
                uint32_t cpo = *(uint32_t *)bPo.contents;
                int nans = e5.nan_count + e53.nan_count + eu.nan_count + ed.nan_count + ep.nan_count + e2.nan_count + eb.nan_count + ew.nan_count;
                if (nans != 0 || cpo != 0u || ed.max_abs != 0.0 ||
                    e5.max_abs > 1e-4 || e53.max_abs > 1e-4 || eu.max_abs > 1e-4 || ep.max_abs > 1e-4 ||
                    e2.max_abs > 1e-4 || eb.max_abs > 1e-4 || ew.max_abs > 2e-4) {
                    fprintf(stderr, "ERROR: GEMV selftest failed K=%u (e5=%.3e e53=%.3e ep=%.3e e2=%.3e eb=%.3e ew=%.3e nans=%d po=%u)\n",
                            K0, e5.max_abs, e53.max_abs, ep.max_abs, e2.max_abs, eb.max_abs, ew.max_abs, nans, cpo);
                    return 1;
                }

                /* Inject all 13 illegal bytes (243..255) across all 4 byte lanes (incl. K=4096 tail byte 819!) */
                uint32_t row_bytes = mat.row_u32 * 4u;
                for (int bad = 243; bad <= 255; ++bad) {
                    uint32_t blane = (uint32_t)(bad - 243) & 3u;
                    uint32_t inj_off = (K0 == 4096u)
                        ? ((bad == 255) ? (row_bytes - 1u) : (row_bytes - 4u + blane))
                        : ((K0 == 10240u ? 1400u : 136u) + blane);
                    uint8_t *pb = (uint8_t *)b5t.contents;
                    size_t idx = (size_t)9u * row_bytes + inj_off;
                    uint8_t saved = pb[idx];
                    pb[idx] = (uint8_t)bad;
                    memset(bPo.contents, 0, 4);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p5tChkF16];
                    [e setBuffer:b5t offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1]; [e setBuffer:bGn offset:0 atIndex:2];
                    [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bX offset:0 atIndex:5];
                    [e setBuffer:bY5 offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                    [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                    [e setBuffer:bXo offset:0 atIndex:10]; [e setBuffer:bPi offset:0 atIndex:11]; [e setBuffer:bPv offset:0 atIndex:12];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (!check_cb_ok(cb, "selftest_poison")) return 1;
                    const float *py = (const float *)bY5.contents;
                    uint32_t pc = *(uint32_t *)bPo.contents;
                    int clean_ok = 0;
                    for (uint32_t r = 0; r < M0; ++r) if (r != 9u && std::isfinite(py[r])) clean_ok++;
                    if (pc == 1u && std::isnan(py[9]) && clean_ok == (int)(M0 - 1u)) poison_caught_total++;
                    pb[idx] = saved;
                }
            }
            if (poison_caught_total != 39) {
                fprintf(stderr, "ERROR: selftest poison caught %d/39\n", poison_caught_total);
                return 1;
            }

            const char *telem_tag = "OFF";
            #if HAVE_M1MAX_SENSE
            m1max_sense_ctx_t *st_sense = m1max_sense_create();
            if (!st_sense) { fprintf(stderr, "ERROR: m1max_sense_create failed\n"); return 1; }
            m1max_ior_snapshot_t st_s0; memset(&st_s0, 0, sizeof(st_s0));
            float st_phpc = 0.0f; uint32_t st_bits = 0;
            if (m1max_ior_snapshot(st_sense, &st_s0) != 0 ||
                m1max_smc_read_f32(st_sense, "PHPC", &st_phpc, &st_bits) != 0 ||
                !std::isfinite(st_phpc) || st_phpc <= 0.0f) {
                m1max_sense_destroy(st_sense);
                fprintf(stderr, "ERROR: selftest live telemetry probe failed\n");
                return 1;
            }
            m1max_sense_destroy(st_sense);
            telem_tag = "OK";
            #endif
            printf("SELFTEST PASS: codec=243/13, bitslip=65536/0nan, fwht512_r8=%.3e, ortho=%.3e, k2560_k4096_k10240_all7=OK, poison=39/39, nans=0, telemetry=%s.\n",
                   eFwR8.max_abs, ortho_err, telem_tag);
            return 0;
        }

        /* =====================================================================
         * MODE 2: VERIFY_REAL <mode> <R> <K> <dir>
         *   Runs live Metal kernel directly on real Spark-X2.6-4B tensors
         * ===================================================================== */
        if (cmd == "verify_real") {
            if (argc != 6) { fprintf(stderr, "ERROR: verify_real requires <mode> <R> <K> <dir>\n"); return 1; }
            std::string mode = argv[2];
            uint32_t M0 = (uint32_t)std::stoul(argv[3]);
            uint32_t K0 = (uint32_t)std::stoul(argv[4]);
            std::string dir = argv[5];

            std::vector<uint8_t> vx, vyref;
            if (!read_raw_file(dir + "/x.f32", vx) || !read_raw_file(dir + "/y_ref.f32", vyref)) {
                fprintf(stderr, "ERROR: verify_real missing x.f32/y_ref.f32 in %s\n", dir.c_str());
                return 1;
            }
            bool is_bf16 = (mode == "bf16_dense");
            bool is_2b   = (mode == "ternary_2b_r8");
            bool is_reg  = (mode == "ternary_5t_f16lut_reg");
            bool is_f32  = (mode == "ternary_5t_f32lut_r8");
            bool is_peel = (mode == "ternary_5t_peel2_r8");
            bool is_unch = (mode == "ternary_5t_unchecked_r8");
            if (!is_bf16 && !is_2b && mode != "ternary_5t_f16lut_r8" && !is_reg && !is_f32 && !is_peel && !is_unch) {
                fprintf(stderr, "ERROR: unknown verify_real mode %s\n", mode.c_str());
                return 1;
            }

            id<MTLBuffer> bX = [dev newBufferWithBytes:vx.data() length:vx.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [dev newBufferWithLength:M0 * 4                   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPo = [dev newBufferWithLength:4                       options:MTLResourceStorageModeShared];
            memset(bPo.contents, 0, 4);

            if (is_bf16) {
                std::vector<uint8_t> vbf;
                if (!read_raw_file(dir + "/w_bf16.u16", vbf)) {
                    fprintf(stderr, "ERROR: verify_real missing w_bf16.u16\n");
                    return 1;
                }
                id<MTLBuffer> bBf = [dev newBufferWithBytes:vbf.data() length:vbf.size() options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pBf16];
                [e setBuffer:bBf offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                [e setBytes:&M0 length:4 atIndex:3]; [e setBytes:&K0 length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(M0 / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (!check_cb_ok(cb, "verify_real_bf16")) return 1;
            } else {
                std::vector<uint8_t> vdiag, vsc, vgn, vw, vpi, vpv;
                if (!read_raw_file(dir + "/diag.i8", vdiag) || !read_raw_file(dir + "/scales.u8", vsc) ||
                    !read_raw_file(dir + "/gains.u16", vgn) ||
                    !read_raw_file(dir + (is_2b ? "/trits_2b.u32" : "/trits_5t.u32"), vw)) {
                    fprintf(stderr, "ERROR: verify_real missing ternary files in %s\n", dir.c_str());
                    return 1;
                }
                if (is_peel) {
                    if (!read_raw_file(dir + "/peel_idx.u16", vpi) || !read_raw_file(dir + "/peel_val.f32", vpv)) {
                        fprintf(stderr, "ERROR: verify_real missing peel2 files\n");
                        return 1;
                    }
                } else {
                    vpi.assign(M0 * 4u, 0);
                    vpv.assign(M0 * 8u, 0);
                }

                id<MTLBuffer> bXrot = [dev newBufferWithLength:K0 * 4                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> bDiag = [dev newBufferWithBytes:vdiag.data() length:vdiag.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bW    = [dev newBufferWithBytes:vw.data()    length:vw.size()    options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSc   = [dev newBufferWithBytes:vsc.data()   length:vsc.size()   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bGn   = [dev newBufferWithBytes:vgn.data()   length:vgn.size()   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPi   = [dev newBufferWithBytes:vpi.data()   length:vpi.size()   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPv   = [dev newBufferWithBytes:vpv.data()   length:vpv.size()   options:MTLResourceStorageModeShared];

                uint32_t nblk = K0 / 512u;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                if (is_reg) {
                    [e setComputePipelineState:pFwhtReg];
                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDiag offset:0 atIndex:1];
                    [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [e setComputePipelineState:pFwhtR8];
                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDiag offset:0 atIndex:1];
                    [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                    [e setThreadgroupMemoryLength:2048 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (is_2b) {
                    [e setComputePipelineState:p2bF16];
                    [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1]; [e setBuffer:bGn offset:0 atIndex:2];
                    [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bXrot offset:0 atIndex:4]; [e setBuffer:bY offset:0 atIndex:5];
                    [e setBytes:&M0 length:4 atIndex:6]; [e setBytes:&K0 length:4 atIndex:7];
                } else {
                    id<MTLComputePipelineState> gp = is_peel ? p5tPeelChkF16 : (is_unch ? p5tUnchF16 : (is_f32 ? p5tChkF32 : p5tChkF16));
                    [e setComputePipelineState:gp];
                    [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1]; [e setBuffer:bGn offset:0 atIndex:2];
                    [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bXrot offset:0 atIndex:5];
                    [e setBuffer:bY offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                    [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                    [e setBuffer:bX offset:0 atIndex:10]; [e setBuffer:bPi offset:0 atIndex:11]; [e setBuffer:bPv offset:0 atIndex:12];
                }
                [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (!check_cb_ok(cb, "verify_real")) return 1;
            }
            const float *pyref = (const float *)vyref.data();
            double ref_sq = 0.0;
            for (uint32_t i = 0; i < M0; ++i) ref_sq += (double)pyref[i] * (double)pyref[i];
            double ref_rms = std::sqrt(ref_sq / (double)M0);
            ErrStats es = compare_f32_f32((const float *)bY.contents, pyref, M0);
            uint32_t po = *(uint32_t *)bPo.contents;
            printf("{\"mode\":\"%s\",\"R\":%u,\"K\":%u,\"ref_rms\":%.6e,\"max_abs_err\":%.6e,\"rmse\":%.6e,\"rel_rmse\":%.6e,\"nan_count\":%d,\"poison_count\":%u}\n",
                   mode.c_str(), M0, K0, ref_rms, es.max_abs, es.rmse, es.rel_rmse, es.nan_count, po);
            return (es.nan_count == 0 && po == 0u && es.max_abs < 1e-4 && es.rel_rmse < 1e-5) ? 0 : 1;
        }

        /* =====================================================================
         * Shared P6-Locked + IOReport + Multi-Tick SMC Harness for bench_36l / bench_shapes
         * ===================================================================== */
        if (cmd != "bench_36l" && cmd != "bench_shapes") {
            fprintf(stderr, "ERROR: unknown command '%s'\n", cmd.c_str());
            return 1;
        }
        if (argc != 3) {
            fprintf(stderr, "ERROR: %s requires <out_csv>\n", cmd.c_str());
            return 1;
        }
        std::string out_csv = argv[2];
        m1max_sense_ctx_t *sense = m1max_sense_create();
        uint64_t cntfrq = m1max_read_cntfrq();
        id<MTLBuffer> refOut = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        uint32_t refIt = 256u;

        auto warm_p6 = [&](int count) -> double {
            NSMutableArray<id<MTLCommandBuffer>> *w = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
            for (int i = 0; i < count; ++i) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pRef]; [e setBuffer:refOut offset:0 atIndex:0]; [e setBytes:&refIt length:4 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [w addObject:cb];
            }
            [[w lastObject] waitUntilCompleted];
            double ns = (w[(NSUInteger)(count - 1)].GPUEndTime - w[(NSUInteger)(count - 1)].GPUStartTime) * 1e9;
            return (2048.0 * 256.0 * (double)refIt * 128.0) / (ns * 1e3);
        };

        struct BenchResult {
            double med_cb_us = 0.0, min_cb_us = 0.0, p95_cb_us = 0.0;
            double ior_win_ms = 0.0;
            int meas_cbs = 0;
            m1max_ior_delta_t dlt;
            SmcBurstReading smc;
        };

        auto run_timed_and_smc = [&](double min_burst_s,
                                     void (^encode_cb)(id<MTLComputeCommandEncoder> e, int cb_idx)) -> BenchResult {
            BenchResult br;
            for (int att = 0; att < 4; ++att) {
                br = BenchResult{};
                /* 900 ms continuous target-workload warmup (1 CB at a time, zero FMA thermal spike) */
                uint64_t tw0 = read_cntvct_ser();
                int w_idx = 0;
                while ((double)(read_cntvct_ser() - tw0) / (double)cntfrq < 0.90) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_cb(e, w_idx++);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                SmcMultiTracker tr = smc_multi_start(sense);
                m1max_ior_snapshot_t s0, s1;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1));
                uint64_t tv0 = read_cntvct_ser();
                if (sense) m1max_ior_snapshot(sense, &s0);

                std::vector<double> durs;
                durs.reserve(256);
                int m_idx = 0;
                while (true) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_cb(e, w_idx + m_idx);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (!check_cb_ok(cb, "bench")) exit(1);
                    durs.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
                    m_idx++;
                    if (sense) smc_multi_poll(sense, tr);
                    double el = (double)(read_cntvct_ser() - tv0) / (double)cntfrq;
                    bool smc_ok = (!sense || tr.valid_samples >= 2);
                    if (el >= min_burst_s && smc_ok && (int)durs.size() >= 12) break;
                    if (el >= 8.0) break;
                }
                uint64_t tv1 = read_cntvct_ser();
                br.meas_cbs = (int)durs.size();
                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, (int64_t)br.meas_cbs, &br.dlt);
                    br.ior_win_ms = br.dlt.duration_s * 1e3;
                    br.smc = smc_multi_finish(tr);
                } else {
                    br.ior_win_ms = ((double)(tv1 - tv0) / (double)cntfrq) * 1e3;
                }
                std::sort(durs.begin(), durs.end());
                br.med_cb_us = durs[durs.size() / 2];
                br.min_cb_us = durs.front();
                br.p95_cb_us = durs[(size_t)std::min((int)durs.size() - 1, (int)(0.95 * (double)durs.size()))];

                bool ok_p6  = (!sense || br.dlt.gpuph_p6_locked);
                bool ok_en  = (!sense || (br.dlt.gpu_avg_watts >= 8.0 && br.dlt.gpu_avg_watts <= 65.0 && br.ior_win_ms >= 50.0));
                bool ok_smc = (!sense || (br.smc.fallback == 0 && br.smc.rejected_samples == 0 && br.smc.valid_samples >= 2));
                if (ok_p6 && ok_en && ok_smc) return br;
                fprintf(stderr, "  [retry %d] mhz=%.1f duty=%.3f p6=%d gpu_w=%.2f win=%.1fms cbs=%d med=%.2fms smc_v=%d rej=%d\n",
                        att, br.dlt.gpuph_weighted_mhz, br.dlt.gpuph_active_duty, br.dlt.gpuph_p6_locked,
                        br.dlt.gpu_avg_watts, br.ior_win_ms, br.meas_cbs, br.med_cb_us * 1e-3,
                        br.smc.valid_samples, br.smc.rejected_samples);
                if (att == 3) {
                    fprintf(stderr, "ERROR: Burst telemetry failed (mhz=%.1f duty=%.3f gpu_w=%.2f win=%.1fms)\n",
                            br.dlt.gpuph_weighted_mhz, br.dlt.gpuph_active_duty, br.dlt.gpu_avg_watts, br.ior_win_ms);
                    exit(1);
                }
            }
            return br;
        };

        double warm_tf = warm_p6(24);
        printf("[Warmup] P6 primed: %.3f TFLOPS\n", warm_tf);

        /* =====================================================================
         * MODE 3: BENCH_SHAPES (4 Spark W4 shapes x 6 arms = 24 cold-DRAM rows)
         * ===================================================================== */
        if (cmd == "bench_shapes") {
            FILE *fp = fopen(out_csv.c_str(), "w");
            if (!fp) return 1;
            fprintf(fp, "shape,M,K,arm,bpw,ring_slots,ring_total_mib,logical_wt_mib,calls_per_cb,meas_cbs,med_gpu_us,min_gpu_us,speedup_vs_bf16,eff_dram_gbps,ior_dcs_rd_mib_per_call,dcs_rd_ratio_vs_bf16,ior_window_ms,ior_gpu_avg_w,ior_gpu_mj_per_call,ior_gpuph_mhz,ior_gpuph_duty,ior_gpuph_p6_locked,smc_phpc_w,smc_pmvr_w,smc_rail_sum_w,smc_pstr_w,smc_rail_sum_mj_per_call,smc_pstr_mj_per_call,smc_valid_samples,smc_rejected_samples,smc_fallback\n");

            struct SSpec { const char *name; uint32_t M, K; uint32_t r_bf, r_2b, r_5t; uint32_t c_bf, c_ter; };
            std::vector<SSpec> specs = {
                {"q_k_v_proj",  6144u,  2560u,  8u, 32u, 40u, 128u, 400u},
                {"out_proj",    2560u,  4096u, 10u, 48u, 60u, 192u, 520u},
                {"gate_up",    10240u,  2560u,  5u, 20u, 24u,  80u, 260u},
                {"down_proj",   2560u, 10240u,  5u, 20u, 24u,  80u, 260u},
            };

            for (const auto &sp : specs) {
                @autoreleasepool {
                    uint32_t M0 = sp.M, K0 = sp.K;
                    uint32_t row_u32 = row_u32_for_k(K0);
                    size_t sz_bf   = (size_t)M0 * K0 * 2u;
                    size_t sz_5t   = (size_t)M0 * row_u32 * 4u;
                    size_t sz_2b   = (size_t)M0 * (K0 / 16u) * 4u;
                    size_t sz_sc   = (size_t)M0 * (K0 / 128u);
                    size_t sz_gn   = (size_t)M0 * (K0 / 128u) * 2u;
                    size_t sz_pi   = (size_t)M0 * 4u;
                    size_t sz_pv   = (size_t)M0 * 8u;

                    /* Initialize valid non-poison ternary pattern (byte 0..242 only!) */
                    std::vector<uint8_t> init5t(sz_5t);
                    std::vector<uint32_t> init2b(sz_2b / 4u);
                    std::vector<uint8_t> initsc(sz_sc, 132u);
                    std::vector<uint16_t> initgn(sz_gn / 2u, 0xE4E4u);
                    std::vector<uint16_t> initbf(sz_bf / 2u, 0x3C00u);
                    std::vector<uint16_t> initpi(M0 * 2u, 0u);
                    std::vector<float>    initpv(M0 * 2u, 0.01f);
                    for (size_t i = 0; i < sz_5t; ++i) init5t[i] = (uint8_t)((i * 37u + 13u) % 243u);
                    for (size_t i = 0; i < init2b.size(); ++i) init2b[i] = (uint32_t)(i * 0x9E3779B9u) & 0xFFFFFFFFu;
                    for (uint32_t r = 0; r < M0; ++r) { initpi[r*2u] = (uint16_t)(r % K0); initpi[r*2u+1u] = (uint16_t)((r * 7u + 3u) % K0); }

                    id<MTLBuffer> bRingBf = [dev newBufferWithLength:sz_bf * sp.r_bf options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRing5t = [dev newBufferWithLength:sz_5t * sp.r_5t options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRing2b = [dev newBufferWithLength:sz_2b * sp.r_2b options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRingSc = [dev newBufferWithLength:sz_sc * sp.r_5t options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRingGn = [dev newBufferWithLength:sz_gn * sp.r_5t options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRingPi = [dev newBufferWithLength:sz_pi * sp.r_5t options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRingPv = [dev newBufferWithLength:sz_pv * sp.r_5t options:MTLResourceStorageModeShared];
                    for (uint32_t s = 0; s < sp.r_bf; ++s) memcpy((uint8_t *)bRingBf.contents + (size_t)s * sz_bf, initbf.data(), sz_bf);
                    for (uint32_t s = 0; s < sp.r_2b; ++s) memcpy((uint8_t *)bRing2b.contents + (size_t)s * sz_2b, init2b.data(), sz_2b);
                    for (uint32_t s = 0; s < sp.r_5t; ++s) {
                        memcpy((uint8_t *)bRing5t.contents + (size_t)s * sz_5t, init5t.data(), sz_5t);
                        memcpy((uint8_t *)bRingSc.contents + (size_t)s * sz_sc, initsc.data(), sz_sc);
                        memcpy((uint8_t *)bRingGn.contents + (size_t)s * sz_gn, initgn.data(), sz_gn);
                        memcpy((uint8_t *)bRingPi.contents + (size_t)s * sz_pi, initpi.data(), sz_pi);
                        memcpy((uint8_t *)bRingPv.contents + (size_t)s * sz_pv, initpv.data(), sz_pv);
                    }
                    std::vector<float> hx(K0, 0.05f);
                    std::vector<int8_t> hdg(K0, 1);
                    for (uint32_t i = 0; i < K0; ++i) { hx[i] = ((i & 7u) - 3.5f) * 0.05f; hdg[i] = (i & 1u) ? 1 : -1; }
                    id<MTLBuffer> bX    = [dev newBufferWithBytes:hx.data()  length:K0 * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bXrot = [dev newBufferWithLength:K0 * 4                  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bDg   = [dev newBufferWithBytes:hdg.data() length:K0     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bY    = [dev newBufferWithLength:M0 * 4                  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPo   = [dev newBufferWithLength:4                       options:MTLResourceStorageModeShared];

                    struct ArmS { const char *name; int kind; uint32_t rslots; size_t log_b; uint32_t cpc; };
                    size_t l_5t = sz_5t + sz_sc + sz_gn;
                    size_t l_5p = l_5t + sz_pi + sz_pv;
                    size_t l_2b = sz_2b + sz_sc + sz_gn;
                    std::vector<ArmS> arms = {
                        {"bf16_dense",                  0, sp.r_bf, sz_bf, sp.c_bf},
                        {"ternary_5t_checked_reg",      1, sp.r_5t, l_5t,  sp.c_ter},
                        {"ternary_5t_checked_r8",       2, sp.r_5t, l_5t,  sp.c_ter},
                        {"ternary_5t_checked_peel2_r8", 3, sp.r_5t, l_5p,  sp.c_ter},
                        {"ternary_5t_unchecked_r8",     4, sp.r_5t, l_5t,  sp.c_ter},
                        {"ternary_2b_r8",               5, sp.r_2b, l_2b,  sp.c_ter},
                    };
                    double bf_us = 0.0, bf_dcs = 0.0;
                    uint32_t nblk = K0 / 512u;
                    for (const auto &arm : arms) {
                        int ak = arm.kind; uint32_t cpc = arm.cpc, rsl = arm.rslots;
                        memset(bPo.contents, 0, 4);
                        auto enc = ^(id<MTLComputeCommandEncoder> e, int cb_idx) {
                            for (uint32_t c = 0; c < cpc; ++c) {
                                uint32_t sl = ((uint32_t)cb_idx * cpc + c) % rsl;
                                if (ak == 0) {
                                    [e setComputePipelineState:pBf16];
                                    [e setBuffer:bRingBf offset:(size_t)sl * sz_bf atIndex:0];
                                    [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                                    [e setBytes:&M0 length:4 atIndex:3]; [e setBytes:&K0 length:4 atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                } else {
                                    if (ak == 1) {
                                        [e setComputePipelineState:pFwhtReg];
                                        [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDg offset:0 atIndex:1];
                                        [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                                        [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                    } else {
                                        [e setComputePipelineState:pFwhtR8];
                                        [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDg offset:0 atIndex:1];
                                        [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                                        [e setThreadgroupMemoryLength:2048 atIndex:0];
                                        [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                    }
                                    /* Default serial MTLComputeCommandEncoder guarantees buffer read-after-write ordering */
                                    if (ak == 5) {
                                        [e setComputePipelineState:p2bF16];
                                        [e setBuffer:bRing2b offset:(size_t)sl * sz_2b atIndex:0];
                                        [e setBuffer:bRingSc offset:(size_t)(sl % sp.r_5t) * sz_sc atIndex:1];
                                        [e setBuffer:bRingGn offset:(size_t)(sl % sp.r_5t) * sz_gn atIndex:2];
                                        [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bXrot offset:0 atIndex:4];
                                        [e setBuffer:bY offset:0 atIndex:5]; [e setBytes:&M0 length:4 atIndex:6]; [e setBytes:&K0 length:4 atIndex:7];
                                    } else {
                                        id<MTLComputePipelineState> gp = (ak == 3) ? p5tPeelChkF16 : ((ak == 4) ? p5tUnchF16 : p5tChkF16);
                                        [e setComputePipelineState:gp];
                                        [e setBuffer:bRing5t offset:(size_t)sl * sz_5t atIndex:0];
                                        [e setBuffer:bRingSc offset:(size_t)sl * sz_sc atIndex:1];
                                        [e setBuffer:bRingGn offset:(size_t)sl * sz_gn atIndex:2];
                                        [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bTritSlip offset:0 atIndex:4];
                                        [e setBuffer:bXrot offset:0 atIndex:5]; [e setBuffer:bY offset:0 atIndex:6];
                                        [e setBuffer:bPo offset:0 atIndex:7]; [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                                        [e setBuffer:bX offset:0 atIndex:10];
                                        [e setBuffer:bRingPi offset:(size_t)sl * sz_pi atIndex:11];
                                        [e setBuffer:bRingPv offset:(size_t)sl * sz_pv atIndex:12];
                                    }
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            }
                        };
                        BenchResult br = run_timed_and_smc(2.4, enc);
                        if (*(uint32_t *)bPo.contents != 0u) { fprintf(stderr, "ERROR: unexpected poison in bench_shapes!\n"); return 1; }
                        double med_us = br.med_cb_us / (double)cpc;
                        double min_us = br.min_cb_us / (double)cpc;
                        if (ak == 0) bf_us = med_us;
                        double bpw = (double)arm.log_b * 8.0 / ((double)M0 * (double)K0);
                        double log_mib = (double)arm.log_b / (1024.0 * 1024.0);
                        double ring_mib = log_mib * (double)rsl;
                        double gbps = ((double)arm.log_b / (med_us * 1e-6)) / 1e9;
                        double tot_calls = (double)br.meas_cbs * (double)cpc;
                        double dcs_mib = ((double)br.dlt.gfx_dcs_rd_bytes / tot_calls) / (1024.0 * 1024.0);
                        if (ak == 0) bf_dcs = dcs_mib;
                        double dcs_rat = (dcs_mib > 0.0 && bf_dcs > 0.0) ? (bf_dcs / dcs_mib) : 0.0;
                        double gpu_mj = ((double)br.dlt.gpu_energy_nj / 1e6) / tot_calls;
                        double rail_mj = br.smc.rail_sum_w * (med_us * 1e-3);
                        double pstr_mj = br.smc.pstr_w * (med_us * 1e-3);

                        fprintf(fp, "%s,%u,%u,%s,%.5f,%u,%.2f,%.4f,%u,%d,%.3f,%.3f,%.4f,%.2f,%.4f,%.4f,%.2f,%.3f,%.5f,%.1f,%.4f,%d,%.3f,%.3f,%.3f,%.3f,%.5f,%.5f,%d,%d,%d\n",
                                sp.name, M0, K0, arm.name, bpw, rsl, ring_mib, log_mib, cpc, br.meas_cbs,
                                med_us, min_us, bf_us / med_us, gbps, dcs_mib, dcs_rat,
                                br.ior_win_ms, br.dlt.gpu_avg_watts, gpu_mj,
                                br.dlt.gpuph_weighted_mhz, br.dlt.gpuph_active_duty, br.dlt.gpuph_p6_locked,
                                br.smc.phpc_w, br.smc.pmvr_w, br.smc.rail_sum_w, br.smc.pstr_w, rail_mj, pstr_mj,
                                br.smc.valid_samples, br.smc.rejected_samples, br.smc.fallback);
                        printf("  %-10s %-28s (%.4f bpw, ring=%5.1fM): %6.2f us (%4.2fx) | %5.1f GB/s | DCS=%5.2f MiB (%4.2fx) | GPU=%5.2fW (%.3f mJ)\n",
                               sp.name, arm.name, bpw, ring_mib, med_us, bf_us / med_us, gbps, dcs_mib, dcs_rat, br.dlt.gpu_avg_watts, gpu_mj);
                    }
                }
            }
            fclose(fp);
            if (sense) m1max_sense_destroy(sense);
            return 0;
        }

        /* =====================================================================
         * MODE 4: BENCH_36L (Full 36-layer Spark-X2.6-4B projection + tied W8 LM-head stream)
         *   180 W4 matrices + 36 BF16 g_proj + 1 tied W8 LM-head (131072x2560) per token
         *   Cold-DRAM rotating rings (6 layers x 209.6 MiB = 1.23 GiB BF16; 36 real-sized layers
         *   = 0.7856 GiB / 0.9613 GiB ternary + full 0.3223 GiB tied W8 LM head -> 1.11..1.29 GiB
         *   TOTAL UNIQUE ALLOCATED WEIGHTS > 23x M1 Max's 48 MiB SLC!!).
         * ===================================================================== */
        {
            FILE *fp = fopen(out_csv.c_str(), "w");
            if (!fp) return 1;
            fprintf(fp, "arm,w4_gib,total_logical_gib,med_ms_per_step,min_ms_per_step,p95_ms_per_step,steps_per_s,eff_gb_s,speedup_vs_bf16,dcs_rd_gib_per_step,dcs_ratio_vs_bf16,ior_window_ms,ior_gpu_avg_w,gpu_j_per_step,ior_gpuph_mhz,ior_gpuph_duty,ior_gpuph_p6_locked,smc_phpc_w,smc_pmvr_w,smc_rail_sum_w,smc_psvr_w,smc_pstr_w,smc_rail_sum_j_per_step,smc_psvr_j_per_step,smc_pstr_j_per_step,smc_valid_samples,smc_rejected_samples,smc_fallback\n");

            struct PSpec { uint32_t M, K; bool is_down; };
            std::vector<PSpec> projs = {
                { 6144u,  2560u, false},
                { 2560u,  4096u, false},
                {10240u,  2560u, false},
                {10240u,  2560u, false},
                { 2560u, 10240u, true},
            };
            const uint32_t LM_M = 131072u, LM_K = 2560u;
            const uint32_t GP_M = 16u, GP_K = 2560u;

            /* Exact byte budgets */
            size_t layer_bf_b = 0, layer_5t_b = 0, layer_2b_b = 0;
            for (int p = 0; p < 5; ++p) {
                layer_bf_b += (size_t)projs[p].M * projs[p].K * 2u;
                layer_5t_b += (size_t)projs[p].M * ternary_5t_row_bytes(projs[p].K);
                layer_2b_b += (size_t)projs[p].M * ternary_2b_row_bytes(projs[p].K);
            }
            const size_t gp_layer_b   = (size_t)GP_M * GP_K * 2u;
            const size_t lm_bf_b      = (size_t)LM_M * LM_K * 2u;
            const size_t lm_w8_q_b    = (size_t)LM_M * LM_K;
            const size_t lm_w8_s_b    = (size_t)LM_M * (LM_K / 64u) * 2u;
            const size_t lm_w8_b      = lm_w8_q_b + lm_w8_s_b;
            const size_t peel2_36d_b  = 36u * 2560u * 12u;

            const size_t tot_bf_b     = 36u * (layer_bf_b + gp_layer_b) + lm_bf_b;
            const size_t tot_5t_b     = 36u * (layer_5t_b + gp_layer_b) + lm_w8_b;
            const size_t tot_5tp_b    = tot_5t_b + peel2_36d_b;
            const size_t tot_2b_b     = 36u * (layer_2b_b + gp_layer_b) + lm_w8_b;

            /* Shared activations & buffers (<= 1.35 GiB resident at any time; allocate per-arm inside autoreleasepool!) */
            std::vector<float> hx10k(10240u, 0.03f);
            std::vector<int8_t> hdg10k(10240u, 1);
            for (uint32_t i = 0; i < 10240u; ++i) { hx10k[i] = ((i & 15u) - 7.5f) * 0.02f; hdg10k[i] = ((i * 13u) & 1u) ? 1 : -1; }
            id<MTLBuffer> bX    = [dev newBufferWithBytes:hx10k.data()  length:10240u * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXrot = [dev newBufferWithLength:10240u * 4                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDg   = [dev newBufferWithBytes:hdg10k.data() length:10240u     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY    = [dev newBufferWithLength:LM_M * 4                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPo   = [dev newBufferWithLength:4                             options:MTLResourceStorageModeShared];

            /* Shared 36-layer g_proj (2.81 MiB) + full tied W8 LM-head (330 MiB) */
            id<MTLBuffer> bGproj = [dev newBufferWithLength:36u * gp_layer_b options:MTLResourceStorageModeShared];
            memset(bGproj.contents, 0x3C, 36u * gp_layer_b);
            id<MTLBuffer> bLmW8q = [dev newBufferWithLength:lm_w8_q_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> bLmW8s = [dev newBufferWithLength:lm_w8_s_b options:MTLResourceStorageModeShared];
            memset(bLmW8q.contents, 17, lm_w8_q_b);
            {
                uint16_t h16 = f32_to_f16_rne(0.005f);
                uint16_t *ps = (uint16_t *)bLmW8s.contents;
                for (size_t i = 0; i < lm_w8_s_b / 2u; ++i) ps[i] = h16;
            }

            double bf_ms = 0.0, bf_dcs_gib = 0.0;

            /* Arm 0: bf16_dense (6 rotating cold-DRAM layers = 1,200 MiB + 640 MiB LM head = 1,840 MiB = 1.80 GiB > 38x SLC!) */
            @autoreleasepool {
                const uint32_t R_BF = 6u;
                NSMutableArray<id<MTLBuffer>> *bLyr = [NSMutableArray arrayWithCapacity:5];
                std::vector<size_t> p_sz(5);
                for (int p = 0; p < 5; ++p) {
                    p_sz[p] = (size_t)projs[p].M * projs[p].K * 2u;
                    id<MTLBuffer> buf = [dev newBufferWithLength:p_sz[p] * R_BF options:MTLResourceStorageModeShared];
                    memset(buf.contents, 0x3C, p_sz[p] * R_BF);
                    [bLyr addObject:buf];
                }
                id<MTLBuffer> bLmBf = [dev newBufferWithLength:lm_bf_b options:MTLResourceStorageModeShared];
                memset(bLmBf.contents, 0x3C, lm_bf_b);

                auto enc_bf = ^(id<MTLComputeCommandEncoder> e, int) {
                    [e setComputePipelineState:pBf16];
                    for (uint32_t l = 0; l < 36u; ++l) {
                        uint32_t sl = l % R_BF;
                        for (int p = 0; p < 5; ++p) {
                            uint32_t M0 = projs[p].M, K0 = projs[p].K;
                            [e setBuffer:bLyr[(NSUInteger)p] offset:(size_t)sl * p_sz[p] atIndex:0];
                            [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                            [e setBytes:&M0 length:4 atIndex:3]; [e setBytes:&K0 length:4 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(M0 / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        uint32_t gm = GP_M, gk = GP_K;
                        [e setBuffer:bGproj offset:(size_t)l * gp_layer_b atIndex:0];
                        [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                        [e setBytes:&gm length:4 atIndex:3]; [e setBytes:&gk length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(gm / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    uint32_t lm = LM_M, lk = LM_K;
                    [e setBuffer:bLmBf offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                    [e setBytes:&lm length:4 atIndex:3]; [e setBytes:&lk length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(lm / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                };
                BenchResult br = run_timed_and_smc(2.5, enc_bf);
                double med_ms = br.med_cb_us * 1e-3, min_ms = br.min_cb_us * 1e-3, p95_ms = br.p95_cb_us * 1e-3;
                bf_ms = med_ms;
                double w4_gib = (double)(36u * layer_bf_b) / (1024.0 * 1024.0 * 1024.0);
                double tot_gib = (double)tot_bf_b / (1024.0 * 1024.0 * 1024.0);
                double tok_s = 1000.0 / med_ms;
                double gbps = ((double)tot_bf_b / (med_ms * 1e-3)) / 1e9;
                double dcs_gib = ((double)br.dlt.gfx_dcs_rd_bytes / (double)br.meas_cbs) / (1024.0 * 1024.0 * 1024.0);
                bf_dcs_gib = dcs_gib;
                double gpu_j = ((double)br.dlt.gpu_energy_nj / 1e9) / (double)br.meas_cbs;
                double rail_j = br.smc.rail_sum_w * (med_ms * 1e-3);
                double psvr_j = br.smc.psvr_w * (med_ms * 1e-3);
                double pstr_j = br.smc.pstr_w * (med_ms * 1e-3);
                fprintf(fp, "bf16_dense,%.4f,%.4f,%.3f,%.3f,%.3f,%.2f,%.2f,1.000,%.4f,1.000,%.2f,%.3f,%.4f,%.1f,%.4f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%d,%d,%d\n",
                        w4_gib, tot_gib, med_ms, min_ms, p95_ms, tok_s, gbps, dcs_gib,
                        br.ior_win_ms, br.dlt.gpu_avg_watts, gpu_j,
                        br.dlt.gpuph_weighted_mhz, br.dlt.gpuph_active_duty, br.dlt.gpuph_p6_locked,
                        br.smc.phpc_w, br.smc.pmvr_w, br.smc.rail_sum_w, br.smc.psvr_w, br.smc.pstr_w,
                        rail_j, psvr_j, pstr_j, br.smc.valid_samples, br.smc.rejected_samples, br.smc.fallback);
                printf("  %-28s (%.4f GiB): %6.2f ms (%6.2f steps/s, 1.00x) | %5.1f GB/s | DCS=%.3f GiB | GPU=%.3f J/step\n",
                       "bf16_dense", tot_gib, med_ms, tok_s, gbps, dcs_gib, gpu_j);
            }

            /* Arms 1..5: Full 36 UNIQUE layers of 5-trits/byte (0.7856 GiB + 0.3223 GiB LM head = 1.11 GiB real footprint!) */
            @autoreleasepool {
                NSMutableArray<id<MTLBuffer>> *b5t = [NSMutableArray arrayWithCapacity:5];
                NSMutableArray<id<MTLBuffer>> *bSc = [NSMutableArray arrayWithCapacity:5];
                NSMutableArray<id<MTLBuffer>> *bGn = [NSMutableArray arrayWithCapacity:5];
                std::vector<size_t> sz5(5), szs(5), szg(5);
                for (int p = 0; p < 5; ++p) {
                    sz5[p] = (size_t)projs[p].M * row_u32_for_k(projs[p].K) * 4u;
                    szs[p] = (size_t)projs[p].M * (projs[p].K / 128u);
                    szg[p] = szs[p] * 2u;
                    id<MTLBuffer> tbuf = [dev newBufferWithLength:sz5[p] * 36u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> sbuf = [dev newBufferWithLength:szs[p] * 36u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> gbuf = [dev newBufferWithLength:szg[p] * 36u options:MTLResourceStorageModeShared];
                    /* Fill legal non-poison bytes (173 < 243) across all 36 unique layers */
                    memset(tbuf.contents, 173, sz5[p] * 36u);
                    memset(sbuf.contents, 132, szs[p] * 36u);
                    memset(gbuf.contents, 0xE4, szg[p] * 36u);
                    [b5t addObject:tbuf];
                    [bSc addObject:sbuf];
                    [bGn addObject:gbuf];
                }
                size_t dp_pi_sz = 2560u * 4u, dp_pv_sz = 2560u * 8u;
                id<MTLBuffer> bPi = [dev newBufferWithLength:dp_pi_sz * 36u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPv = [dev newBufferWithLength:dp_pv_sz * 36u options:MTLResourceStorageModeShared];
                {
                    uint16_t *pi = (uint16_t *)bPi.contents;
                    float *pv = (float *)bPv.contents;
                    for (size_t i = 0; i < 36u * 2560u * 2u; ++i) { pi[i] = (uint16_t)((i * 37u) % 10240u); pv[i] = 0.01f; }
                }

                struct T5Arm { const char *name; int fwht_mode; bool checked; bool peel_down; size_t w4_b; size_t tot_b; };
                /* fwht_mode: 0=none, 1=reg_0B, 2=radix8_2048B */
                std::vector<T5Arm> t5_arms = {
                    {"ternary_5t_checked_reg",      1, true,  false, 36u * layer_5t_b,                tot_5t_b},
                    {"ternary_5t_checked_r8",       2, true,  false, 36u * layer_5t_b,                tot_5t_b},
                    {"ternary_5t_checked_peel2_r8", 2, true,  true,  36u * layer_5t_b + peel2_36d_b,  tot_5tp_b},
                    {"ternary_5t_unchecked_r8",     2, false, false, 36u * layer_5t_b,                tot_5t_b},
                    {"ternary_5t_unchecked_norot",  0, false, false, 36u * layer_5t_b,                tot_5t_b},
                };

                for (const auto &ta : t5_arms) {
                    int fm = ta.fwht_mode; bool chk = ta.checked, pd = ta.peel_down;
                    memset(bPo.contents, 0, 4);
                    auto enc_5t = ^(id<MTLComputeCommandEncoder> e, int) {
                        for (uint32_t l = 0; l < 36u; ++l) {
                            for (int p = 0; p < 5; ++p) {
                                uint32_t M0 = projs[p].M, K0 = projs[p].K, nblk = K0 / 512u;
                                id<MTLBuffer> useX = bX;
                                if (fm == 1) {
                                    [e setComputePipelineState:pFwhtReg];
                                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDg offset:0 atIndex:1];
                                    [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                                    [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                    useX = bXrot;
                                } else if (fm == 2) {
                                    [e setComputePipelineState:pFwhtR8];
                                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDg offset:0 atIndex:1];
                                    [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                                    [e setThreadgroupMemoryLength:2048 atIndex:0];
                                    [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                    useX = bXrot;
                                }
                                bool use_p = (pd && projs[p].is_down);
                                id<MTLComputePipelineState> gp = use_p ? p5tPeelChkF16 : (chk ? p5tChkF16 : p5tUnchF16);
                                [e setComputePipelineState:gp];
                                [e setBuffer:b5t[(NSUInteger)p] offset:(size_t)l * sz5[p] atIndex:0];
                                [e setBuffer:bSc[(NSUInteger)p] offset:(size_t)l * szs[p] atIndex:1];
                                [e setBuffer:bGn[(NSUInteger)p] offset:(size_t)l * szg[p] atIndex:2];
                                [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bTritSlip offset:0 atIndex:4];
                                [e setBuffer:useX offset:0 atIndex:5]; [e setBuffer:bY offset:0 atIndex:6];
                                [e setBuffer:bPo offset:0 atIndex:7]; [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                                [e setBuffer:bX offset:0 atIndex:10];
                                [e setBuffer:bPi offset:(use_p ? (size_t)l * dp_pi_sz : 0) atIndex:11];
                                [e setBuffer:bPv offset:(use_p ? (size_t)l * dp_pv_sz : 0) atIndex:12];
                                [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            uint32_t gm = GP_M, gk = GP_K;
                            [e setComputePipelineState:pBf16];
                            [e setBuffer:bGproj offset:(size_t)l * gp_layer_b atIndex:0];
                            [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                            [e setBytes:&gm length:4 atIndex:3]; [e setBytes:&gk length:4 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(gm / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        uint32_t lm = LM_M, lk = LM_K;
                        [e setComputePipelineState:pW8];
                        [e setBuffer:bLmW8q offset:0 atIndex:0]; [e setBuffer:bLmW8s offset:0 atIndex:1];
                        [e setBuffer:bX offset:0 atIndex:2]; [e setBuffer:bY offset:0 atIndex:3];
                        [e setBytes:&lm length:4 atIndex:4]; [e setBytes:&lk length:4 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(lm / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                    BenchResult br = run_timed_and_smc(2.5, enc_5t);
                    if (*(uint32_t *)bPo.contents != 0u) { fprintf(stderr, "ERROR: unexpected poison in bench_36l!\n"); return 1; }
                    double med_ms = br.med_cb_us * 1e-3, min_ms = br.min_cb_us * 1e-3, p95_ms = br.p95_cb_us * 1e-3;
                    double w4_gib = (double)ta.w4_b / (1024.0 * 1024.0 * 1024.0);
                    double tot_gib = (double)ta.tot_b / (1024.0 * 1024.0 * 1024.0);
                    double tok_s = 1000.0 / med_ms;
                    double gbps = ((double)ta.tot_b / (med_ms * 1e-3)) / 1e9;
                    double dcs_gib = ((double)br.dlt.gfx_dcs_rd_bytes / (double)br.meas_cbs) / (1024.0 * 1024.0 * 1024.0);
                    double gpu_j = ((double)br.dlt.gpu_energy_nj / 1e9) / (double)br.meas_cbs;
                    double rail_j = br.smc.rail_sum_w * (med_ms * 1e-3);
                    double psvr_j = br.smc.psvr_w * (med_ms * 1e-3);
                    double pstr_j = br.smc.pstr_w * (med_ms * 1e-3);
                    fprintf(fp, "%s,%.4f,%.4f,%.3f,%.3f,%.3f,%.2f,%.2f,%.3f,%.4f,%.3f,%.2f,%.3f,%.4f,%.1f,%.4f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%d,%d,%d\n",
                            ta.name, w4_gib, tot_gib, med_ms, min_ms, p95_ms, tok_s, gbps, bf_ms / med_ms,
                            dcs_gib, bf_dcs_gib / dcs_gib, br.ior_win_ms, br.dlt.gpu_avg_watts, gpu_j,
                            br.dlt.gpuph_weighted_mhz, br.dlt.gpuph_active_duty, br.dlt.gpuph_p6_locked,
                            br.smc.phpc_w, br.smc.pmvr_w, br.smc.rail_sum_w, br.smc.psvr_w, br.smc.pstr_w,
                            rail_j, psvr_j, pstr_j, br.smc.valid_samples, br.smc.rejected_samples, br.smc.fallback);
                    printf("  %-28s (%.4f GiB): %6.2f ms (%6.2f steps/s, %.2fx) | %5.1f GB/s | DCS=%.3f GiB (%.2fx) | GPU=%.3f J/step\n",
                           ta.name, tot_gib, med_ms, tok_s, bf_ms / med_ms, gbps, dcs_gib, bf_dcs_gib / dcs_gib, gpu_j);
                }
            }

            /* Arm 6: Full 36 UNIQUE layers of unpacked 2-bit bit-slip (0.9613 GiB + 0.3223 GiB LM head = 1.2863 GiB) */
            @autoreleasepool {
                NSMutableArray<id<MTLBuffer>> *b2b = [NSMutableArray arrayWithCapacity:5];
                NSMutableArray<id<MTLBuffer>> *bSc = [NSMutableArray arrayWithCapacity:5];
                NSMutableArray<id<MTLBuffer>> *bGn = [NSMutableArray arrayWithCapacity:5];
                std::vector<size_t> sz2(5), szs(5), szg(5);
                for (int p = 0; p < 5; ++p) {
                    sz2[p] = (size_t)projs[p].M * (projs[p].K / 16u) * 4u;
                    szs[p] = (size_t)projs[p].M * (projs[p].K / 128u);
                    szg[p] = szs[p] * 2u;
                    id<MTLBuffer> tbuf = [dev newBufferWithLength:sz2[p] * 36u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> sbuf = [dev newBufferWithLength:szs[p] * 36u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> gbuf = [dev newBufferWithLength:szg[p] * 36u options:MTLResourceStorageModeShared];
                    memset(tbuf.contents, 0x55, sz2[p] * 36u);
                    memset(sbuf.contents, 132, szs[p] * 36u);
                    memset(gbuf.contents, 0xE4, szg[p] * 36u);
                    [b2b addObject:tbuf];
                    [bSc addObject:sbuf];
                    [bGn addObject:gbuf];
                }
                auto enc_2b = ^(id<MTLComputeCommandEncoder> e, int) {
                    for (uint32_t l = 0; l < 36u; ++l) {
                        for (int p = 0; p < 5; ++p) {
                            uint32_t M0 = projs[p].M, K0 = projs[p].K, nblk = K0 / 512u;
                            [e setComputePipelineState:pFwhtR8];
                            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDg offset:0 atIndex:1];
                            [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                            [e setThreadgroupMemoryLength:2048 atIndex:0];
                            [e dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [e setComputePipelineState:p2bF16];
                            [e setBuffer:b2b[(NSUInteger)p] offset:(size_t)l * sz2[p] atIndex:0];
                            [e setBuffer:bSc[(NSUInteger)p] offset:(size_t)l * szs[p] atIndex:1];
                            [e setBuffer:bGn[(NSUInteger)p] offset:(size_t)l * szg[p] atIndex:2];
                            [e setBuffer:bLogS offset:0 atIndex:3]; [e setBuffer:bXrot offset:0 atIndex:4];
                            [e setBuffer:bY offset:0 atIndex:5]; [e setBytes:&M0 length:4 atIndex:6]; [e setBytes:&K0 length:4 atIndex:7];
                            [e dispatchThreadgroups:MTLSizeMake(M0 / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        uint32_t gm = GP_M, gk = GP_K;
                        [e setComputePipelineState:pBf16];
                        [e setBuffer:bGproj offset:(size_t)l * gp_layer_b atIndex:0];
                        [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2];
                        [e setBytes:&gm length:4 atIndex:3]; [e setBytes:&gk length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(gm / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    uint32_t lm = LM_M, lk = LM_K;
                    [e setComputePipelineState:pW8];
                    [e setBuffer:bLmW8q offset:0 atIndex:0]; [e setBuffer:bLmW8s offset:0 atIndex:1];
                    [e setBuffer:bX offset:0 atIndex:2]; [e setBuffer:bY offset:0 atIndex:3];
                    [e setBytes:&lm length:4 atIndex:4]; [e setBytes:&lk length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(lm / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                };
                BenchResult br = run_timed_and_smc(2.5, enc_2b);
                double med_ms = br.med_cb_us * 1e-3, min_ms = br.min_cb_us * 1e-3, p95_ms = br.p95_cb_us * 1e-3;
                double w4_gib = (double)(36u * layer_2b_b) / (1024.0 * 1024.0 * 1024.0);
                double tot_gib = (double)tot_2b_b / (1024.0 * 1024.0 * 1024.0);
                double tok_s = 1000.0 / med_ms;
                double gbps = ((double)tot_2b_b / (med_ms * 1e-3)) / 1e9;
                double dcs_gib = ((double)br.dlt.gfx_dcs_rd_bytes / (double)br.meas_cbs) / (1024.0 * 1024.0 * 1024.0);
                double gpu_j = ((double)br.dlt.gpu_energy_nj / 1e9) / (double)br.meas_cbs;
                double rail_j = br.smc.rail_sum_w * (med_ms * 1e-3);
                double psvr_j = br.smc.psvr_w * (med_ms * 1e-3);
                double pstr_j = br.smc.pstr_w * (med_ms * 1e-3);
                fprintf(fp, "ternary_2b_r8,%.4f,%.4f,%.3f,%.3f,%.3f,%.2f,%.2f,%.3f,%.4f,%.3f,%.2f,%.3f,%.4f,%.1f,%.4f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%d,%d,%d\n",
                        w4_gib, tot_gib, med_ms, min_ms, p95_ms, tok_s, gbps, bf_ms / med_ms,
                        dcs_gib, bf_dcs_gib / dcs_gib, br.ior_win_ms, br.dlt.gpu_avg_watts, gpu_j,
                        br.dlt.gpuph_weighted_mhz, br.dlt.gpuph_active_duty, br.dlt.gpuph_p6_locked,
                        br.smc.phpc_w, br.smc.pmvr_w, br.smc.rail_sum_w, br.smc.psvr_w, br.smc.pstr_w,
                        rail_j, psvr_j, pstr_j, br.smc.valid_samples, br.smc.rejected_samples, br.smc.fallback);
                printf("  %-28s (%.4f GiB): %6.2f ms (%6.2f steps/s, %.2fx) | %5.1f GB/s | DCS=%.3f GiB (%.2fx) | GPU=%.3f J/step\n",
                       "ternary_2b_r8", tot_gib, med_ms, tok_s, bf_ms / med_ms, gbps, dcs_gib, bf_dcs_gib / dcs_gib, gpu_j);
            }
            fclose(fp);
            if (sense) m1max_sense_destroy(sense);
            return 0;
        }
    }
}
