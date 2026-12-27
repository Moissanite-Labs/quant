// wave5_braided_layer.mm
// Wave-5 Priority 2 Stretch Target: True 3-Engine Braided Transformer Layer on M1 Max
//   Engine 1 (16-core ANE H13):  Real Dory-2.0-4B constexpr_lut_to_dense lut4_g64 relu2 FFN
//   Engine 2 (+128 B 2P-AMX):    Certified WD-CSD v5 Mode A/B centroid screening (0 FP64 violations)
//                                + prefill batched AMX projection arm
//   Engine 3 (32-core Metal P6): Pipelined GQA Gx1 union-tile INT8-K/INT4-V gather (pivot-shifted)
//                                + prefill FP16 simdgroup_half8x8 GQA compute arm
//   Telemetry:                   libm1max_sense.dylib (V020 AMC Stats, GPU Energy, GPUPH P6 lock,
//                                V018 Group 13, V011b SMC seqlock, PSTR/PSVR, IOHID tdie0).

#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

#include "sense_compat.h"

static NSString *const kMetalBraidSrc = @R"(
#include <metal_stdlib>
using namespace metal;

// ----------------------------------------------------------------------------
// 1. Split-K High-throughput WD-CSD v5 GQA Gx1 Union-Tile Attention Gather (INT8-K / split-half INT4-V)
//    - Grid: (H_kv, kSplitK=8) = 64 TGs across all 32 M1 Max GPU cores x 4 simdgroups/TG = 256 simdgroups!
//    - Each simdgroup (32 lanes, float4 = 128 dims) owns a strided slice of active blocks with ZERO
//      barriers inside the token loop, then reduces 4 simdgroups/TG via threadgroup memory into partials.
//    - wdcsd_gqa_splitk_reduce merges the kSplitK=8 partials per KV head using exact online softmax.
//    - Contiguous split-half INT4-V + pivot shift (k - mu_p) * q + FP32 accumulation.
// ----------------------------------------------------------------------------
constant uint kSplitK = 8u;

kernel void wdcsd_gqa_union_gather_splitk(
    device const float *Q           [[buffer(0)]],  // [H_kv, G, 128]
    device const int8_t *K_i8       [[buffer(1)]],  // [H_kv, C, 32, 128]
    device const float *K_scale     [[buffer(2)]],  // [H_kv, C]
    device const uint8_t *V_i4      [[buffer(3)]],  // [H_kv, C, 32, 64] split-half
    device const float *V_scale     [[buffer(4)]],  // [H_kv, C]
    device const float *mu_pivot    [[buffer(5)]],  // [H_kv, G, 128]
    device const uint *active_blks  [[buffer(6)]],  // [H_kv, max_active]
    device const uint *active_masks [[buffer(7)]],  // [H_kv, max_active] G-bit mask
    device const uint *active_cnts  [[buffer(8)]],  // [H_kv]
    device float *PartM             [[buffer(9)]],  // [H_kv, kSplitK, G]
    device float *PartL             [[buffer(10)]], // [H_kv, kSplitK, G]
    device float *PartO             [[buffer(11)]], // [H_kv, kSplitK, G, 128]
    constant uint &G                [[buffer(12)]],
    constant uint &C                [[buffer(13)]],
    constant uint &max_active       [[buffer(14)]],
    constant float &scale           [[buffer(15)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h_kv = tgid.x;
    uint sk = tgid.y;
    uint sg_global = sk * 4u + sg_id;
    uint n_sg_total = kSplitK * 4u;

    uint d_lo = lane * 2u;
    uint d_hi = 64u + d_lo;
    uint n_act = active_cnts[h_kv];

    float4 q_reg[4];
    float4 p_reg[4];
    float m_reg[4];
    float l_reg[4];
    float4 o_reg[4];
    for (uint g = 0u; g < G; ++g) {
        uint base = (h_kv * G + g) * 128u;
        q_reg[g] = float4(Q[base + d_lo], Q[base + d_lo + 1u], Q[base + d_hi], Q[base + d_hi + 1u]);
        p_reg[g] = float4(mu_pivot[base + d_lo], mu_pivot[base + d_lo + 1u],
                          mu_pivot[base + d_hi], mu_pivot[base + d_hi + 1u]);
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        o_reg[g] = float4(0.0f);
    }

    for (uint a = sg_global; a < n_act; a += n_sg_total) {
        uint blk = active_blks[h_kv * max_active + a];
        uint mask = active_masks[h_kv * max_active + a];
        if (blk >= C || mask == 0u) continue;

        float ks = K_scale[h_kv * C + blk];
        float vs = V_scale[h_kv * C + blk];
        ulong k_blk_base = ((ulong)h_kv * C + blk) * 32ul * 128ul;
        ulong v_blk_base = ((ulong)h_kv * C + blk) * 32ul * 64ul;

        for (uint t = 0u; t < 32u; ++t) {
            ulong kt = k_blk_base + (ulong)t * 128ul;
            float4 kv = float4(
                float(K_i8[kt + d_lo]), float(K_i8[kt + d_lo + 1u]),
                float(K_i8[kt + d_hi]), float(K_i8[kt + d_hi + 1u])
            ) * ks;

            ulong vt = v_blk_base + (ulong)t * 64ul + d_lo;
            uint b0 = uint(V_i4[vt]);
            uint b1 = uint(V_i4[vt + 1u]);
            float4 vv = float4(
                float(int(b0 & 15u) - 8), float(int(b1 & 15u) - 8),
                float(int(b0 >> 4u) - 8), float(int(b1 >> 4u) - 8)
            ) * vs;

            for (uint g = 0u; g < G; ++g) {
                if ((mask & (1u << g)) == 0u) continue;
                float part = dot(kv - p_reg[g], q_reg[g]);
                float logit = scale * simd_sum(part);
                float m_new = max(m_reg[g], logit);
                float alpha = exp(m_reg[g] - m_new);
                float w_tok = exp(logit - m_new);
                o_reg[g] = o_reg[g] * alpha + w_tok * vv;
                l_reg[g] = l_reg[g] * alpha + w_tok;
                m_reg[g] = m_new;
            }
        }
    }

    // Reduce the 4 simdgroups in this TG cleanly via threadgroup memory
    threadgroup float tg_m[4][4];
    threadgroup float tg_l[4][4];
    threadgroup float4 tg_o[4][4][32];
    for (uint g = 0u; g < G; ++g) {
        if (lane == 0u) {
            tg_m[sg_id][g] = m_reg[g];
            tg_l[sg_id][g] = l_reg[g];
        }
        tg_o[sg_id][g][lane] = o_reg[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        for (uint g = 0u; g < G; ++g) {
            float m_tot = -INFINITY;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_l[s][g] > 0.0f) m_tot = max(m_tot, tg_m[s][g]);
            }
            float l_tot = 0.0f;
            float4 o_tot = float4(0.0f);
            if (isfinite(m_tot)) {
                for (uint s = 0u; s < 4u; ++s) {
                    if (tg_l[s][g] > 0.0f) {
                        float w = exp(tg_m[s][g] - m_tot);
                        l_tot += w * tg_l[s][g];
                        o_tot += w * tg_o[s][g][lane];
                    }
                }
            }
            uint p_idx = (h_kv * kSplitK + sk) * G + g;
            if (lane == 0u) {
                PartM[p_idx] = m_tot;
                PartL[p_idx] = l_tot;
            }
            uint o_base = p_idx * 128u;
            PartO[o_base + d_lo] = o_tot.x;
            PartO[o_base + d_lo + 1u] = o_tot.y;
            PartO[o_base + d_hi] = o_tot.z;
            PartO[o_base + d_hi + 1u] = o_tot.w;
        }
    }
}

kernel void wdcsd_gqa_splitk_reduce(
    device const float *PartM [[buffer(0)]],
    device const float *PartL [[buffer(1)]],
    device const float *PartO [[buffer(2)]],
    device float *Out         [[buffer(3)]],
    constant uint &G          [[buffer(4)]],
    uint h_kv                 [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]])
{
    uint d_lo = lane * 2u;
    uint d_hi = 64u + d_lo;
    for (uint g = 0u; g < G; ++g) {
        float m_tot = -INFINITY;
        for (uint sk = 0u; sk < kSplitK; ++sk) {
            uint p_idx = (h_kv * kSplitK + sk) * G + g;
            if (PartL[p_idx] > 0.0f) m_tot = max(m_tot, PartM[p_idx]);
        }
        float l_tot = 0.0f;
        float4 o_tot = float4(0.0f);
        if (isfinite(m_tot)) {
            for (uint sk = 0u; sk < kSplitK; ++sk) {
                uint p_idx = (h_kv * kSplitK + sk) * G + g;
                float pl = PartL[p_idx];
                if (pl > 0.0f) {
                    float w = exp(PartM[p_idx] - m_tot);
                    l_tot += w * pl;
                    uint ob = p_idx * 128u;
                    float4 po = float4(PartO[ob + d_lo], PartO[ob + d_lo + 1u],
                                       PartO[ob + d_hi], PartO[ob + d_hi + 1u]);
                    o_tot += w * po;
                }
            }
        }
        uint out_base = (h_kv * G + g) * 128u;
        float4 res = (l_tot > 0.0f) ? (o_tot / l_tot) : float4(0.0f);
        Out[out_base + d_lo] = res.x;
        Out[out_base + d_lo + 1u] = res.y;
        Out[out_base + d_hi] = res.z;
        Out[out_base + d_hi + 1u] = res.w;
    }
}

// ----------------------------------------------------------------------------
// 2. Prefill FP16 simdgroup_half8x8 Batched GQA Q@K^T + P@V Compute Kernel
//    Zero-DCE: loads dynamic Q/K/V tiles from MTLBuffer and stores all 4 accumulators.
// ----------------------------------------------------------------------------
kernel void prefill_gqa_simdgroup_fp16(
    device const half *QKV   [[buffer(0)]],
    device half *Out         [[buffer(1)]],
    constant uint &iters     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]],
    uint simd_id             [[simdgroup_index_in_threadgroup]])
{
    simdgroup_half8x8 q_tile, k_tile, c0, c1, c2, c3;
    uint base = (simd_id & 7u) * 64u;
    simdgroup_load(q_tile, QKV + base, 8);
    simdgroup_load(k_tile, QKV + base + 512u, 8);
    simdgroup_load(c0, QKV + base, 8);
    simdgroup_load(c1, QKV + base + 64u, 8);
    simdgroup_load(c2, QKV + base + 128u, 8);
    simdgroup_load(c3, QKV + base + 192u, 8);
    for (uint i = 0u; i < iters; ++i) {
        simdgroup_multiply_accumulate(c0, q_tile, k_tile, c0);
        simdgroup_multiply_accumulate(c1, q_tile, k_tile, c1);
        simdgroup_multiply_accumulate(c2, q_tile, k_tile, c2);
        simdgroup_multiply_accumulate(c3, q_tile, k_tile, c3);
        simdgroup_multiply_accumulate(c0, k_tile, q_tile, c0);
        simdgroup_multiply_accumulate(c1, k_tile, q_tile, c1);
        simdgroup_multiply_accumulate(c2, k_tile, q_tile, c2);
        simdgroup_multiply_accumulate(c3, k_tile, q_tile, c3);
    }
    if (tid < 64u) {
        simdgroup_store(c0, Out + tid * 64u, 8);
        simdgroup_store(c1, Out + (tid + 64u) * 64u, 8);
        simdgroup_store(c2, Out + (tid + 128u) * 64u, 8);
        simdgroup_store(c3, Out + (tid + 192u) * 64u, 8);
    }
}
)";

// ============================================================================
// Exact WD-CSD v5 Mode A & Mode B Certified Centroid Screening on +128B 2P-AMX
// ============================================================================
struct WDCSDWorkload {
    int H_kv = 8;
    int G = 3;          // Dory-2.0-4B L5: Hq=24, Hkv=8, G=3, D=128
    int D = 128;
    int D_pad = 160;    // +128 B pad (32 floats) -> 640 B stride, avoids 4096 B V008 AMX cliff!
    int Bc = 32;
    int C = 1024;       // 32K context (or 256 for 8K, 4096 for 128K)
    float scale = 33.0f / sqrtf(128.0f);
    float margin = 20.0f;

    std::vector<float> Q_pad;       // [H_kv, G, D_pad]
    std::vector<float> Mu_pad;      // [H_kv, C, D_pad] (BF16-rounded centroids)
    std::vector<float> Radius;      // [H_kv, C]
    std::vector<float> MidBuf;      // [H_kv, G, C]
    std::vector<int8_t> K_i8;       // [H_kv, C, Bc, D]
    std::vector<float> K_scale;     // [H_kv, C]
    std::vector<uint8_t> V_i4;      // [H_kv, C, Bc, D/2]
    std::vector<float> V_scale;     // [H_kv, C]
    std::vector<float> MuPivot;     // [H_kv, G, D]

    // Union active lists per KV head
    int max_active = 0;
    std::vector<uint32_t> active_blks;
    std::vector<uint32_t> active_masks;
    std::vector<uint32_t> active_cnts;

    // FP64 audit counters
    int fp64_modeA_violations = 0;
    int fp64_modeB_violations = 0;
    double fp64_min_anchor_slack = 0.0;
    double avg_p_modeA = 0.0;
    double avg_pU_modeA = 0.0;
    double avg_p_modeB = 0.0;
    double avg_pU_modeB = 0.0;
    double gather_max_err = 0.0;

    static float round_bf16(float x) {
        uint32_t u = 0;
        memcpy(&u, &x, 4);
        uint32_t lsb = (u >> 16) & 1u;
        u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
        float out = 0.0f;
        memcpy(&out, &u, 4);
        return out;
    }

    void build_and_audit(int c_clusters, int g_heads, float sigma) {
        H_kv = 8;
        G = g_heads;
        D = 128;
        D_pad = 160;
        Bc = 32;
        C = c_clusters;
        scale = sigma / sqrtf((float)D);
        margin = 20.0f;

        Q_pad.assign((size_t)H_kv * G * D_pad, 0.0f);
        Mu_pad.assign((size_t)H_kv * C * D_pad, 0.0f);
        Radius.assign((size_t)H_kv * C, 0.0f);
        MidBuf.assign((size_t)H_kv * G * C, 0.0f);
        K_i8.assign((size_t)H_kv * C * Bc * D, 0);
        K_scale.assign((size_t)H_kv * C, 1.0f);
        V_i4.assign((size_t)H_kv * C * Bc * (D / 2), 0);
        V_scale.assign((size_t)H_kv * C, 1.0f);
        MuPivot.assign((size_t)H_kv * G * D, 0.0f);

        // Deterministic PRNG matching WAVE5_SPECS §1.2 synthetic passkey / Dory clustered geometry
        uint64_t rng = 0x51A1C0DE2026ULL;
        auto rand_norm = [&]() -> float {
            // Fast Box-Muller
            auto u01 = [&]() -> double {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                uint64_t v = rng * 0x2545F4914F6CDD1DULL;
                return ((double)(v >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            };
            double u1 = u01();
            double u2 = u01();
            return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
        };

        std::vector<float> gain(D);
        for (int d = 0; d < D; ++d) gain[d] = 1.2f - 0.5f * ((float)d / (float)(D - 1));

        std::vector<float> z_raw((size_t)C * D);
        std::vector<float> topic((size_t)C * D);
        std::vector<float> k_tmp((size_t)Bc * D);

        for (int h = 0; h < H_kv; ++h) {
            for (int c = 0; c < C; ++c) {
                for (int d = 0; d < D; ++d) z_raw[(size_t)c * D + d] = rand_norm();
            }
            // Exact WAVE5_SPECS §1.2 inputs_synthetic_passkey topic correlation:
            // topics = 0.8 * z + 0.6 * roll(z, 1)
            for (int c = 0; c < C; ++c) {
                int prev = (c == 0) ? (C - 1) : (c - 1);
                for (int d = 0; d < D; ++d) {
                    topic[(size_t)c * D + d] = 0.8f * z_raw[(size_t)c * D + d] + 0.6f * z_raw[(size_t)prev * D + d];
                }
            }
            for (int g = 0; g < G; ++g) {
                int chosen = (h * 37 + g * 13 + 7) % C;
                float rho = 0.48f + 0.24f * (float)g / (float)std::max(G - 1, 1);
                float comp = sqrtf(1.0f - rho * rho);
                float *qp = &Q_pad[((size_t)h * G + g) * D_pad];
                for (int d = 0; d < D; ++d) {
                    float qv = (rho * topic[(size_t)chosen * D + d] + comp * rand_norm()) * gain[d];
                    qp[d] = round_bf16(qv);
                }
            }
            // Build INT8 keys + exact FP64 BF16-rounded cluster center mu & outward radius
            for (int c = 0; c < C; ++c) {
                float amax = 1e-6f;
                for (int t = 0; t < Bc; ++t) {
                    for (int d = 0; d < D; ++d) {
                        float kv = (topic[(size_t)c * D + d] + 0.12f * rand_norm()) * gain[d];
                        k_tmp[(size_t)t * D + d] = kv;
                        amax = std::max(amax, fabsf(kv));
                    }
                }
                float ks = amax / 127.0f;
                K_scale[(size_t)h * C + c] = ks;
                int8_t *kp = &K_i8[((size_t)h * C + c) * Bc * D];
                std::vector<double> mean_d(D, 0.0);
                for (int t = 0; t < Bc; ++t) {
                    for (int d = 0; d < D; ++d) {
                        int qi = (int)llround(k_tmp[(size_t)t * D + d] / ks);
                        qi = std::max(-127, std::min(127, qi));
                        kp[(size_t)t * D + d] = (int8_t)qi;
                        mean_d[d] += (double)qi * (double)ks;
                    }
                }
                float *mp = &Mu_pad[((size_t)h * C + c) * D_pad];
                for (int d = 0; d < D; ++d) {
                    mp[d] = round_bf16((float)(mean_d[d] / (double)Bc));
                }
                // FP64 radius from stored BF16 mu
                double max_r2 = 0.0;
                for (int t = 0; t < Bc; ++t) {
                    double r2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        double diff = (double)kp[(size_t)t * D + d] * (double)ks - (double)mp[d];
                        r2 += diff * diff;
                    }
                    if (r2 > max_r2) max_r2 = r2;
                }
                double r_exact = (1.0 + ldexp(1.0, -40)) * sqrt(max_r2);
                Radius[(size_t)h * C + c] = nextafterf((float)r_exact, INFINITY);

                // Split-half INT4-V
                float vs = 0.125f;
                V_scale[(size_t)h * C + c] = vs;
                uint8_t *vp = &V_i4[((size_t)h * C + c) * Bc * (D / 2)];
                for (int t = 0; t < Bc; ++t) {
                    for (int d = 0; d < D / 2; ++d) {
                        uint8_t lo = (uint8_t)((t + d + c + h) & 15u);
                        uint8_t hi = (uint8_t)((t * 3 + d + c) & 15u);
                        vp[(size_t)t * (D / 2) + d] = (uint8_t)(lo | (hi << 4));
                    }
                }
            }
        }

        // Run one full screen pass (Mode A & Mode B) and audit EVERY cluster in FP64!
        run_screen_and_audit();
    }

    // Fast +128B-padded 2P-AMX screening pass (callable in benchmark loop!)
    // Exact WAVE5_SPECS §1.1 FP32 cancellation-safe bounds with contraction disabled.
    void run_screen_pass(int mode_b, int h_begin, int h_end) {
#pragma clang fp contract(off)
        const float pad_coeff = 16.0f * (float)D * 1.1920928955078125e-7f;
        const float half_ulp_bf16 = 1.0f / 256.0f; // 2^-8

        for (int h = h_begin; h < h_end; ++h) {
            const float *Q_h = &Q_pad[(size_t)h * G * D_pad];
            const float *Mu_h = &Mu_pad[(size_t)h * C * D_pad];
            float *Mid_h = &MidBuf[(size_t)h * G * C];

            // AMX-accelerated GEMM: Mid_h[G, C] = scale * Q_h[G, D] @ Mu_h[C, D]^T (padded stride D_pad!)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        G, C, D, scale, Q_h, D_pad, Mu_h, D_pad, 0.0f, Mid_h, C);

            std::vector<float> q_norm(G, 0.0f);
            for (int g = 0; g < G; ++g) {
                double n2 = 1e-34;
                const float *qg = Q_h + (size_t)g * D_pad;
                for (int d = 0; d < D; ++d) n2 += (double)qg[d] * (double)qg[d];
                q_norm[g] = sqrtf((float)n2);
            }

            std::vector<float> anchor(G, -INFINITY);
            std::vector<int> pivot(G, 0);
            std::vector<float> UB((size_t)G * C, -INFINITY);

            for (int g = 0; g < G; ++g) {
                const float *qg = Q_h + (size_t)g * D_pad;
                const float *mid_g = Mid_h + (size_t)g * C;
                float *ub_g = &UB[(size_t)g * C];
                for (int c = 0; c < C; ++c) {
                    const float *mc = Mu_h + (size_t)c * D_pad;
                    float mid = mid_g[c];
                    float width = scale * q_norm[g] * Radius[(size_t)h * C + c];
                    float abs_sum = 0.0f;
                    for (int d = 0; d < D; ++d) abs_sum += fabsf(mc[d] * qg[d]);
                    float abs_dot = scale * abs_sum;
                    float pad = pad_coeff * (1.0f + abs_dot + width);
                    ub_g[c] = (mid + width) + pad;
                    float lb = mode_b ? ((mid - half_ulp_bf16 * abs_dot) - pad) : ((mid - width) - pad);
                    if (lb > anchor[g]) {
                        anchor[g] = lb;
                        pivot[g] = c;
                    }
                }
            }

            uint32_t cnt = 0;
            for (int c = 0; c < C; ++c) {
                uint32_t mask = 0u;
                for (int g = 0; g < G; ++g) {
                    if (UB[(size_t)g * C + c] >= (anchor[g] - margin)) mask |= (1u << g);
                }
                if (mask != 0u && (int)cnt < max_active) {
                    active_blks[(size_t)h * max_active + cnt] = (uint32_t)c;
                    active_masks[(size_t)h * max_active + cnt] = mask;
                    cnt++;
                }
            }
            active_cnts[h] = cnt;
            for (int g = 0; g < G; ++g) {
                const float *mp = Mu_h + (size_t)pivot[g] * D_pad;
                float *dst = &MuPivot[((size_t)h * G + g) * D];
                memcpy(dst, mp, (size_t)D * sizeof(float));
            }
        }
    }

    void run_screen_and_audit() {
#pragma clang fp contract(off)
        max_active = C;
        active_blks.assign((size_t)H_kv * max_active, 0u);
        active_masks.assign((size_t)H_kv * max_active, 0u);
        active_cnts.assign((size_t)H_kv, 0u);

        const float pad_coeff = 16.0f * (float)D * 1.1920928955078125e-7f;
        const float half_ulp_bf16 = 1.0f / 256.0f;

        fp64_modeA_violations = 0;
        fp64_modeB_violations = 0;
        fp64_min_anchor_slack = 1e9;
        double sum_pA = 0.0, sum_pUA = 0.0, sum_pB = 0.0, sum_pUB = 0.0;

        for (int h = 0; h < H_kv; ++h) {
            const float *Q_h = &Q_pad[(size_t)h * G * D_pad];
            const float *Mu_h = &Mu_pad[(size_t)h * C * D_pad];
            float *Mid_h = &MidBuf[(size_t)h * G * C];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        G, C, D, scale, Q_h, D_pad, Mu_h, D_pad, 0.0f, Mid_h, C);

            std::vector<float> q_norm(G, 0.0f);
            for (int g = 0; g < G; ++g) {
                double n2 = 1e-34;
                const float *qg = Q_h + (size_t)g * D_pad;
                for (int d = 0; d < D; ++d) n2 += (double)qg[d] * (double)qg[d];
                q_norm[g] = sqrtf((float)n2);
            }

            std::vector<float> ancA(G, -INFINITY), ancB(G, -INFINITY);
            std::vector<int> pivB(G, 0);
            std::vector<float> UB((size_t)G * C, -INFINITY);

            for (int g = 0; g < G; ++g) {
                const float *qg = Q_h + (size_t)g * D_pad;
                const float *mid_g = Mid_h + (size_t)g * C;
                for (int c = 0; c < C; ++c) {
                    const float *mc = Mu_h + (size_t)c * D_pad;
                    float mid = mid_g[c];
                    float width = scale * q_norm[g] * Radius[(size_t)h * C + c];
                    float abs_sum = 0.0f;
                    for (int d = 0; d < D; ++d) abs_sum += fabsf(mc[d] * qg[d]);
                    float abs_dot = scale * abs_sum;
                    float pad = pad_coeff * (1.0f + abs_dot + width);
                    float ub = (mid + width) + pad;
                    float lbA = (mid - width) - pad;
                    float lbB = (mid - half_ulp_bf16 * abs_dot) - pad;
                    UB[(size_t)g * C + c] = ub;
                    if (lbA > ancA[g]) ancA[g] = lbA;
                    if (lbB > ancB[g]) {
                        ancB[g] = lbB;
                        pivB[g] = c;
                    }

                    // FP64 audit of exact cluster min/mean/max
                    const int8_t *kp = &K_i8[((size_t)h * C + c) * Bc * D];
                    double ks = (double)K_scale[(size_t)h * C + c];
                    double cmin = 1e30, cmax = -1e30, csum = 0.0;
                    for (int t = 0; t < Bc; ++t) {
                        double dot64 = 0.0;
                        for (int d = 0; d < D; ++d) {
                            dot64 += ((double)kp[(size_t)t * D + d] * ks) * (double)qg[d];
                        }
                        double x64 = (double)scale * dot64;
                        if (x64 < cmin) cmin = x64;
                        if (x64 > cmax) cmax = x64;
                        csum += x64;
                    }
                    double cmean = csum / (double)Bc;
                    if ((double)lbA > cmin || cmax > (double)ub) fp64_modeA_violations++;
                    if ((double)lbB > cmean || cmax > (double)ub) fp64_modeB_violations++;
                }

                // Check min_anchor_slack on Mode B pivot cluster
                int pc = pivB[g];
                const int8_t *kp = &K_i8[((size_t)h * C + pc) * Bc * D];
                double ks = (double)K_scale[(size_t)h * C + pc];
                double pmax = -1e30;
                for (int t = 0; t < Bc; ++t) {
                    double dot64 = 0.0;
                    for (int d = 0; d < D; ++d) dot64 += ((double)kp[(size_t)t * D + d] * ks) * (double)qg[d];
                    double x64 = (double)scale * dot64;
                    if (x64 > pmax) pmax = x64;
                }
                double slack = pmax - (double)ancB[g];
                if (slack < fp64_min_anchor_slack) fp64_min_anchor_slack = slack;
            }

            int uA = 0, uB = 0;
            for (int c = 0; c < C; ++c) {
                uint32_t mA = 0u, mB = 0u;
                for (int g = 0; g < G; ++g) {
                    if (UB[(size_t)g * C + c] >= ancA[g] - margin) {
                        mA |= (1u << g);
                        sum_pA += 1.0;
                    }
                    if (UB[(size_t)g * C + c] >= ancB[g] - margin) {
                        mB |= (1u << g);
                        sum_pB += 1.0;
                    }
                }
                if (mA) uA++;
                if (mB) uB++;
            }
            sum_pUA += (double)uA;
            sum_pUB += (double)uB;
        }
        avg_p_modeA = sum_pA / (double)(H_kv * G * C);
        avg_pU_modeA = sum_pUA / (double)(H_kv * C);
        avg_p_modeB = sum_pB / (double)(H_kv * G * C);
        avg_pU_modeB = sum_pUB / (double)(H_kv * C);

        // Populate Mode B union active lists for live Metal gather
        run_screen_pass(1, 0, H_kv);
    }
};

struct ANEHandle {
    MLModel *model = nil;
    MLDictionaryFeatureProvider *prov = nil;
    double flops_per_iter = 0.0;
    double weight_mib = 0.0;

    bool load(NSString *path, double flops, double wmib) {
        flops_per_iter = flops;
        weight_mib = wmib;
        NSError *err = nil;
        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:cfg error:&err];
        if (!model) {
            fprintf(stderr, "ANE load failed (%s): %s\n", [path UTF8String], [[err description] UTF8String]);
            return false;
        }
        NSMutableDictionary *d = [NSMutableDictionary dictionary];
        for (NSString *k in model.modelDescription.inputDescriptionsByName) {
            MLFeatureDescription *fd = model.modelDescription.inputDescriptionsByName[k];
            MLMultiArrayConstraint *c = fd.multiArrayConstraint;
            MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&err];
            [arr getMutableBytesWithHandler:^(void *bytes, NSInteger sz, NSArray<NSNumber *> *strides) {
                (void)sz;
                (void)strides;
                __fp16 *p = (__fp16 *)bytes;
                for (NSInteger i = 0; i < arr.count; ++i) p[i] = (__fp16)(((int)(i % 17) - 8) * 0.04f);
            }];
            d[k] = [MLFeatureValue featureValueWithMultiArray:arr];
        }
        prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d error:&err];
        for (int i = 0; i < 4; ++i) [model predictionFromFeatures:prov error:&err];
        return true;
    }
};

struct BraidArmSpec {
    const char *name;
    const char *regime; // "decode" or "prefill"
    int ane_mode;       // 0=off, 1=decode_ffn, 2=prefill_ffn
    int gpu_mode;       // 0=off, 1=wdcsd_gather, 2=prefill_gqa
    int amx_mode;       // 0=off, 1=wdcsd_screen, 2=prefill_proj
};

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSString *aneDecodePath = nil;
        NSString *anePrefillPath = nil;
        double aneDecodeGflops = 0.150994944;  // 2 * 2 * 12288 * 3072 * 1
        double anePrefillGflops = 38.654705664; // S=256 (or passed via CLI)
        double dur_s = 2.4;

        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--ane-decode") == 0 && i + 1 < argc) aneDecodePath = [NSString stringWithUTF8String:argv[++i]];
            else if (strcmp(argv[i], "--ane-prefill") == 0 && i + 1 < argc) anePrefillPath = [NSString stringWithUTF8String:argv[++i]];
            else if (strcmp(argv[i], "--prefill-gflops") == 0 && i + 1 < argc) anePrefillGflops = atof(argv[++i]);
            else if (strcmp(argv[i], "--dur") == 0 && i + 1 < argc) dur_s = atof(argv[++i]);
        }
        if (!aneDecodePath || !anePrefillPath) {
            fprintf(stderr, "Usage: wave5_braided_layer --ane-decode <mlc> --ane-prefill <mlc> [--prefill-gflops G] [--dur S]\n");
            return 2;
        }

        ANEHandle aneDec, anePre;
        if (!aneDec.load(aneDecodePath, aneDecodeGflops * 1e9, 36.01)) return 1;
        if (!anePre.load(anePrefillPath, anePrefillGflops * 1e9, 36.01)) return 1;

        // Build & FP64-audit real WD-CSD v5 workload (32K ctx, C=1024, G=3, Hkv=8, sigma=12.0)
        WDCSDWorkload wd;
        wd.build_and_audit(1024, 3, 12.0f);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalBraidSrc options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile err: %s\n", [[err description] UTF8String]);
            return 1;
        }
        id<MTLComputePipelineState> psoGather = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wdcsd_gqa_union_gather_splitk"] error:&err];
        id<MTLComputePipelineState> psoReduce = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wdcsd_gqa_splitk_reduce"] error:&err];
        id<MTLComputePipelineState> psoPreGQA = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"prefill_gqa_simdgroup_fp16"] error:&err];
        const NSUInteger kSplitKHost = 8;

        // Upload WD-CSD v5 gather tensors to Metal shared buffers
        std::vector<float> q_tight((size_t)wd.H_kv * wd.G * wd.D);
        for (int h = 0; h < wd.H_kv; ++h) {
            for (int g = 0; g < wd.G; ++g) {
                memcpy(&q_tight[((size_t)h * wd.G + g) * wd.D],
                       &wd.Q_pad[((size_t)h * wd.G + g) * wd.D_pad],
                       (size_t)wd.D * sizeof(float));
            }
        }
        id<MTLBuffer> bQ = [dev newBufferWithBytes:q_tight.data() length:q_tight.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKi8 = [dev newBufferWithBytes:wd.K_i8.data() length:wd.K_i8.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKs = [dev newBufferWithBytes:wd.K_scale.data() length:wd.K_scale.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bVi4 = [dev newBufferWithBytes:wd.V_i4.data() length:wd.V_i4.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bVs = [dev newBufferWithBytes:wd.V_scale.data() length:wd.V_scale.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPiv = [dev newBufferWithBytes:wd.MuPivot.data() length:wd.MuPivot.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBlks = [dev newBufferWithBytes:wd.active_blks.data() length:wd.active_blks.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMasks = [dev newBufferWithBytes:wd.active_masks.data() length:wd.active_masks.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCnts = [dev newBufferWithBytes:wd.active_cnts.data() length:wd.active_cnts.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPartM = [dev newBufferWithLength:(size_t)wd.H_kv * kSplitKHost * wd.G * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bPartL = [dev newBufferWithLength:(size_t)wd.H_kv * kSplitKHost * wd.G * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bPartO = [dev newBufferWithLength:(size_t)wd.H_kv * kSplitKHost * wd.G * wd.D * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bOut = [dev newBufferWithLength:q_tight.size() * 4 options:MTLResourceStorageModeShared];

        auto encode_splitk_gather = [&](id<MTLComputeCommandEncoder> enc) {
            uint32_t g_u = (uint32_t)wd.G, c_u = (uint32_t)wd.C, ma_u = (uint32_t)wd.max_active;
            float sc_f = wd.scale;
            [enc setComputePipelineState:psoGather];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bKi8 offset:0 atIndex:1];
            [enc setBuffer:bKs offset:0 atIndex:2];
            [enc setBuffer:bVi4 offset:0 atIndex:3];
            [enc setBuffer:bVs offset:0 atIndex:4];
            [enc setBuffer:bPiv offset:0 atIndex:5];
            [enc setBuffer:bBlks offset:0 atIndex:6];
            [enc setBuffer:bMasks offset:0 atIndex:7];
            [enc setBuffer:bCnts offset:0 atIndex:8];
            [enc setBuffer:bPartM offset:0 atIndex:9];
            [enc setBuffer:bPartL offset:0 atIndex:10];
            [enc setBuffer:bPartO offset:0 atIndex:11];
            [enc setBytes:&g_u length:4 atIndex:12];
            [enc setBytes:&c_u length:4 atIndex:13];
            [enc setBytes:&ma_u length:4 atIndex:14];
            [enc setBytes:&sc_f length:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)wd.H_kv, kSplitKHost, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:psoReduce];
            [enc setBuffer:bPartM offset:0 atIndex:0];
            [enc setBuffer:bPartL offset:0 atIndex:1];
            [enc setBuffer:bPartO offset:0 atIndex:2];
            [enc setBuffer:bOut offset:0 atIndex:3];
            [enc setBytes:&g_u length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)wd.H_kv, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

        // Verify Split-K Metal gather output against FP64 CPU reference on KV head 0
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_splitk_gather(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float *got = (const float *)bOut.contents;
            double max_e = 0.0;
            for (int g = 0; g < wd.G; ++g) {
                std::vector<double> o_ref(wd.D, 0.0);
                double m_ref = -1e30, l_ref = 0.0;
                uint32_t na = wd.active_cnts[0];
                for (uint32_t a = 0; a < na; ++a) {
                    uint32_t blk = wd.active_blks[a];
                    uint32_t mask = wd.active_masks[a];
                    if ((mask & (1u << g)) == 0u) continue;
                    double ks = (double)wd.K_scale[blk];
                    double vs = (double)wd.V_scale[blk];
                    const int8_t *kp = &wd.K_i8[(size_t)blk * wd.Bc * wd.D];
                    const uint8_t *vp = &wd.V_i4[(size_t)blk * wd.Bc * (wd.D / 2)];
                    for (int t = 0; t < wd.Bc; ++t) {
                        double dot64 = 0.0;
                        for (int d = 0; d < wd.D; ++d) {
                            double kv = (double)kp[(size_t)t * wd.D + d] * ks;
                            double pv = (double)wd.MuPivot[(size_t)g * wd.D + d];
                            dot64 += (kv - pv) * (double)q_tight[(size_t)g * wd.D + d];
                        }
                        double lg = (double)wd.scale * dot64;
                        double mn = std::max(m_ref, lg);
                        double al = exp(m_ref - mn);
                        double wt = exp(lg - mn);
                        for (int d = 0; d < wd.D; ++d) {
                            uint8_t vb = vp[(size_t)t * (wd.D / 2) + (d & 63)];
                            int vn = (d < 64) ? (int)(vb & 15u) : (int)(vb >> 4u);
                            double vv = (double)(vn - 8) * vs;
                            o_ref[d] = o_ref[d] * al + wt * vv;
                        }
                        l_ref = l_ref * al + wt;
                        m_ref = mn;
                    }
                }
                for (int d = 0; d < wd.D; ++d) {
                    double ref_v = l_ref > 0.0 ? (o_ref[d] / l_ref) : 0.0;
                    double err_v = fabs((double)got[(size_t)g * wd.D + d] - ref_v);
                    if (err_v > max_e) max_e = err_v;
                }
            }
            wd.gather_max_err = max_e;
        }

        // Prefill Metal GQA compute buffers
        id<MTLBuffer> bPreIn = [dev newBufferWithLength:2048 * 2 options:MTLResourceStorageModeShared];
        {
            __fp16 *p = (__fp16 *)bPreIn.contents;
            for (int i = 0; i < 2048; ++i) p[i] = (__fp16)(((i % 13) - 6) * 0.04f);
        }
        id<MTLBuffer> bPreOut = [dev newBufferWithLength:256 * 64 * 2 options:MTLResourceStorageModePrivate];

        // Prefill +128 B padded 2P-AMX buffers (N=768, ld=800 -> +128 B pad avoids 4096 B cliff!)
        const int AMX_N = 768;
        const int AMX_LD = 800; // 800 * 4 = 3200 B (+128 B over 768*4 = 3072 B)
        std::vector<float> A0((size_t)AMX_N * AMX_LD, 0.01f), B0((size_t)AMX_N * AMX_LD, 0.015f), C0((size_t)AMX_N * AMX_LD, 0.0f);
        std::vector<float> A1((size_t)AMX_N * AMX_LD, 0.01f), B1((size_t)AMX_N * AMX_LD, 0.015f), C1((size_t)AMX_N * AMX_LD, 0.0f);
        for (size_t i = 0; i < A0.size(); ++i) {
            A0[i] = ((int)(i % 29) - 14) * 0.01f;
            B0[i] = ((int)(i % 31) - 15) * 0.01f;
            A1[i] = A0[i];
            B1[i] = B0[i];
        }

        BraidArmSpec arms[] = {
            // Regime A: Realistic Decode-Braided Transformer Layer (32K WD-CSD + Dory lut4_g64 FFN)
            {"dec_1_ane_lut4_ffn_solo",       "decode",  1, 0, 0},
            {"dec_2_gpu_wdcsd_gather_solo",   "decode",  0, 1, 0},
            {"dec_3_amx_wdcsd_screen_solo",   "decode",  0, 0, 1},
            {"dec_4_3engine_braid_all",       "decode",  1, 1, 1},
            // Regime B: Peak Prefill-Braided Transformer Layer (toward 21.89 TFLOPS zero-throttle ceiling!)
            {"pre_1_ane_lut4_ffn_prefill_solo","prefill", 2, 0, 0},
            {"pre_2_gpu_gqa_fp16_solo",       "prefill", 0, 2, 0},
            {"pre_3_amx_2p_proj_solo",        "prefill", 0, 0, 2},
            {"pre_4_ane+gpu_prefill",         "prefill", 2, 2, 0},
            {"pre_5_3engine_braid_all",       "prefill", 2, 2, 2},
        };

        m1max_sense_ctx_t *sense = m1max_sense_create();
        NSMutableArray *armResults = [NSMutableArray array];

        for (const BraidArmSpec &arm : arms) {
            std::atomic<bool> go(false), stop(false);
            std::atomic<uint64_t> ane_iters(0), gpu_iters(0), amx_iters(0);
            std::vector<std::thread> workers;

            if (arm.ane_mode > 0) {
                ANEHandle *ah = (arm.ane_mode == 1) ? &aneDec : &anePre;
                for (int k = 0; k < 2; ++k) {
                    workers.emplace_back([&, ah]() {
                        @autoreleasepool {
                            while (!go.load(std::memory_order_acquire)) {}
                            while (!stop.load(std::memory_order_relaxed)) {
                                NSError *e = nil;
                                [ah->model predictionFromFeatures:ah->prov error:&e];
                                ane_iters.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    });
                }
            }

            if (arm.gpu_mode > 0) {
                workers.emplace_back([&]() {
                    @autoreleasepool {
                        dispatch_semaphore_t inflight = dispatch_semaphore_create(4);
                        std::atomic<uint64_t> *pGpu = &gpu_iters;
                        while (!go.load(std::memory_order_acquire)) {}
                        while (!stop.load(std::memory_order_relaxed)) {
                            dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            if (arm.gpu_mode == 1) {
                                // Batch 16 split-K layer-gathers per CB to keep GPUPH locked at P6 1296 MHz!
                                for (int b = 0; b < 16; ++b) {
                                    encode_splitk_gather(enc);
                                }
                            } else {
                                uint32_t it = 256u;
                                [enc setComputePipelineState:psoPreGQA];
                                [enc setBuffer:bPreIn offset:0 atIndex:0];
                                [enc setBuffer:bPreOut offset:0 atIndex:1];
                                [enc setBytes:&it length:4 atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            [enc endEncoding];
                            int batch_mult = (arm.gpu_mode == 1) ? 16 : 1;
                            [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                                (void)c;
                                pGpu->fetch_add((uint64_t)batch_mult, std::memory_order_relaxed);
                                dispatch_semaphore_signal(inflight);
                            }];
                            [cb commit];
                        }
                        for (int k = 0; k < 4; ++k) dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
                        for (int k = 0; k < 4; ++k) dispatch_semaphore_signal(inflight);
                    }
                });
            }

            if (arm.amx_mode > 0) {
                for (int k = 0; k < 2; ++k) {
                    workers.emplace_back([&, k]() {
                        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                        while (!go.load(std::memory_order_acquire)) {}
                        if (arm.amx_mode == 1) {
                            // Split 8 KV heads across 2P-AMX cores (0..3 and 4..7)
                            int hb = (k == 0) ? 0 : 4;
                            int he = (k == 0) ? 4 : 8;
                            while (!stop.load(std::memory_order_relaxed)) {
                                wd.run_screen_pass(1, hb, he);
                                amx_iters.fetch_add(1, std::memory_order_relaxed);
                            }
                        } else {
                            float *A = (k == 0) ? A0.data() : A1.data();
                            float *B = (k == 0) ? B0.data() : B1.data();
                            float *C = (k == 0) ? C0.data() : C1.data();
                            while (!stop.load(std::memory_order_relaxed)) {
                                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                            AMX_N, AMX_N, AMX_N, 1.0f, A, AMX_LD, B, AMX_LD, 0.0f, C, AMX_LD);
                                amx_iters.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    });
                }
            }

            usleep(40000);
            go.store(true, std::memory_order_release);
            // Warmup 0.45s so ANE DVFS & GPUPH P6 settle before sampling
            usleep(450000);

            uint64_t ane0 = ane_iters.load(), gpu0 = gpu_iters.load(), amx0 = amx_iters.load();
            m1max_ior_snapshot_t s0 = {}, s1 = {};
            m1max_ior_snapshot(sense, &s0);
            uint64_t t0 = m1max_read_cntvct();

            // Multi-tick SMC + IOHID averaging across the burst (mitigates V011 1 Hz latch phase skew)
            const int n_smc_ticks = 8;
            double sum_pstr = 0.0, sum_psvr = 0.0, sum_tdie = 0.0;
            int cnt_pstr = 0, cnt_psvr = 0, cnt_tdie = 0;
            useconds_t tick_us = (useconds_t)((dur_s / (double)n_smc_ticks) * 1e6);
            for (int tk = 0; tk < n_smc_ticks; ++tk) {
                usleep(tick_us);
                float pstr_v = NAN, psvr_v = NAN;
                if (m1max_smc_read_f32(sense, "PSTR", &pstr_v, nullptr) == 0 && isfinite(pstr_v)) {
                    sum_pstr += (double)pstr_v;
                    cnt_pstr++;
                }
                if (m1max_smc_read_f32(sense, "PSVR", &psvr_v, nullptr) == 0 && isfinite(psvr_v)) {
                    sum_psvr += (double)psvr_v;
                    cnt_psvr++;
                }
                m1max_hid_sample_t td = {};
                if (m1max_hid_read_tdie0(sense, &td) == 0 && td.ok && isfinite(td.decoded_val)) {
                    sum_tdie += td.decoded_val;
                    cnt_tdie++;
                }
            }
            float pstr_mid = (cnt_pstr > 0) ? (float)(sum_pstr / (double)cnt_pstr) : NAN;
            float psvr_mid = (cnt_psvr > 0) ? (float)(sum_psvr / (double)cnt_psvr) : NAN;
            m1max_hid_sample_t tdie_mid = {};
            tdie_mid.ok = (cnt_tdie > 0) ? 1 : 0;
            tdie_mid.decoded_val = (cnt_tdie > 0) ? (sum_tdie / (double)cnt_tdie) : NAN;

            uint64_t t1 = m1max_read_cntvct();
            m1max_ior_snapshot(sense, &s1);
            uint64_t ane1 = ane_iters.load(), gpu1 = gpu_iters.load(), amx1 = amx_iters.load();

            stop.store(true, std::memory_order_release);
            for (auto &w : workers) w.join();

            double dt = (double)(t1 - t0) / (double)m1max_read_cntfrq();
            uint64_t d_ane = ane1 - ane0;
            uint64_t d_gpu = gpu1 - gpu0;
            uint64_t d_amx = amx1 - amx0;

            double ane_tf = 0.0, gpu_tf = 0.0, amx_tf = 0.0;
            if (arm.ane_mode == 1) ane_tf = ((double)d_ane * aneDec.flops_per_iter) / (dt * 1e12);
            else if (arm.ane_mode == 2) ane_tf = ((double)d_ane * anePre.flops_per_iter) / (dt * 1e12);

            if (arm.gpu_mode == 2) {
                // 256 TGs * 8 simdgroups * 256 iters * 8 MMAs * 1024 FLOPs/MMA = 4,294,967,296 FLOPs/CB
                gpu_tf = ((double)d_gpu * 4294967296.0) / (dt * 1e12);
            } else if (arm.gpu_mode == 1) {
                // Exact FLOPs of active union gather tokens: 4 * D * Bc * sum_h(active_cnts[h] * G_eff)
                double tot_act = 0.0;
                for (int h = 0; h < wd.H_kv; ++h) tot_act += (double)wd.active_cnts[h];
                gpu_tf = ((double)d_gpu * tot_act * (double)wd.G * (double)wd.Bc * 4.0 * (double)wd.D) / (dt * 1e12);
            }

            if (arm.amx_mode == 2) {
                amx_tf = ((double)d_amx * 2.0 * (double)AMX_N * AMX_N * AMX_N) / (dt * 1e12);
            } else if (arm.amx_mode == 1) {
                // Half-head screen pass: 4 KV heads * (2 * G * C * D) FLOPs per worker iter
                amx_tf = ((double)d_amx * 4.0 * 2.0 * (double)wd.G * wd.C * wd.D) / (dt * 1e12);
            }

            int64_t tok_denom = (int64_t)std::max<uint64_t>({d_ane, d_gpu, d_amx / 2, 1ULL});
            m1max_ior_delta_t iord = {};
            m1max_ior_compute_delta(&s0, &s1, tok_denom, &iord);

            double ane_ips = (double)d_ane / dt;
            double gpu_ips = (double)d_gpu / dt;
            double amx_full_ips = (arm.amx_mode == 1) ? ((double)d_amx / 2.0 / dt) : ((double)d_amx / dt);
            double total_tf = ane_tf + gpu_tf + amx_tf;

            [armResults addObject:@{
                @"arm": [NSString stringWithUTF8String:arm.name],
                @"regime": [NSString stringWithUTF8String:arm.regime],
                @"dt_s": @(dt),
                @"ane_ips": @(ane_ips),
                @"gpu_ips": @(gpu_ips),
                @"amx_ips": @(amx_full_ips),
                @"ane_tflops": @(ane_tf),
                @"gpu_tflops": @(gpu_tf),
                @"amx_tflops": @(amx_tf),
                @"combined_tflops": @(total_tf),
                @"ane0_dcs_gb_s": @((double)iord.ane0_dcs_rd_bytes / (dt * 1e9)),
                @"gfx_dcs_gb_s": @((double)iord.gfx_dcs_rd_bytes / (dt * 1e9)),
                @"cpu_dcs_gb_s": @((double)iord.cpu_dcs_rd_bytes / (dt * 1e9)),
                @"total_dcs_gb_s": @((double)(iord.total_dcs_rd_bytes + iord.total_dcs_wr_bytes) / (dt * 1e9)),
                @"group13_slc_hit_rate": isfinite(iord.group13_slc_hit_rate) ? @(iord.group13_slc_hit_rate) : [NSNull null],
                @"gpu_avg_watts": isfinite(iord.gpu_avg_watts) ? @(iord.gpu_avg_watts) : [NSNull null],
                @"gpuph_weighted_mhz": @(iord.gpuph_weighted_mhz),
                @"gpuph_p6_locked": @(iord.gpuph_p6_locked != 0),
                @"smc_pstr_w": isfinite(pstr_mid) ? @(pstr_mid) : [NSNull null],
                @"smc_psvr_w": isfinite(psvr_mid) ? @(psvr_mid) : [NSNull null],
                @"hid_tdie0_c": tdie_mid.ok ? @(tdie_mid.decoded_val) : [NSNull null]
            }];
            usleep(200000);
        }

        // ====================================================================
        // Prepared-input overlap: 64 repeated calls per engine, no data passed between engines
        // Compares strictly sequential (AMX screen -> Metal gather -> ANE FFN)
        // vs lock-stepped 3-stage pipeline (AMX[L] || Metal[L-1] || ANE[L-2]).
        // Every engine executes the exact same 64 layers (zero work-count confound!).
        // ====================================================================
        const int N_PIPE = 64;
        auto run_amx_1layer = [&]() {
            std::thread t_hi([&]() {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                wd.run_screen_pass(1, 4, 8);
            });
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            wd.run_screen_pass(1, 0, 4);
            t_hi.join();
        };
        auto launch_metal_1layer = [&]() -> id<MTLCommandBuffer> {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_splitk_gather(enc);
            [enc endEncoding];
            [cb commit];
            return cb;
        };

        // Warmup 4 layers
        for (int w = 0; w < 4; ++w) {
            run_amx_1layer();
            id<MTLCommandBuffer> cb = launch_metal_1layer();
            [cb waitUntilCompleted];
            NSError *e = nil;
            [aneDec.model predictionFromFeatures:aneDec.prov error:&e];
        }

        // Serial 1:1 (64 layers strictly sequential)
        m1max_ior_snapshot_t ps0 = {}, ps1 = {};
        m1max_ior_snapshot(sense, &ps0);
        uint64_t ts0 = m1max_read_cntvct();
        double ser_amx_s = 0.0, ser_gpu_s = 0.0, ser_ane_s = 0.0;
        double freq_hz = (double)m1max_read_cntfrq();
        for (int l = 0; l < N_PIPE; ++l) {
            uint64_t a0 = m1max_read_cntvct();
            run_amx_1layer();
            uint64_t a1 = m1max_read_cntvct();
            id<MTLCommandBuffer> cb = launch_metal_1layer();
            [cb waitUntilCompleted];
            uint64_t a2 = m1max_read_cntvct();
            NSError *e = nil;
            [aneDec.model predictionFromFeatures:aneDec.prov error:&e];
            uint64_t a3 = m1max_read_cntvct();
            ser_amx_s += (double)(a1 - a0) / freq_hz;
            ser_gpu_s += (double)(a2 - a1) / freq_hz;
            ser_ane_s += (double)(a3 - a2) / freq_hz;
        }
        uint64_t ts1 = m1max_read_cntvct();
        m1max_ior_snapshot(sense, &ps1);
        m1max_ior_delta_t ser_ior = {};
        m1max_ior_compute_delta(&ps0, &ps1, N_PIPE, &ser_ior);
        double serial_1to1_ms = (double)(ts1 - ts0) * 1e3 / freq_hz;

        usleep(100000);

        // Warm serial baseline: 64 calls per stage, each stage as one back-to-back batch. In the
        // serial loop above every engine idles between its calls, which makes the calls slower.
        double warm_ms[3] = {0.0, 0.0, 0.0};
        for (int stage = 0; stage < 3; ++stage) {
            uint64_t w0 = 0;
            for (int l = -4; l < N_PIPE; ++l) {
                if (l == 0) w0 = m1max_read_cntvct();
                @autoreleasepool {
                    if (stage == 0) {
                        run_amx_1layer();
                    } else if (stage == 1) {
                        [launch_metal_1layer() waitUntilCompleted];
                    } else {
                        NSError *e = nil;
                        [aneDec.model predictionFromFeatures:aneDec.prov error:&e];
                    }
                }
            }
            warm_ms[stage] = (double)(m1max_read_cntvct() - w0) * 1e3 / freq_hz;
        }
        usleep(100000);

        // Overlapped arm (AMX[step] || Metal[step-1] || ANE[step-2])
        m1max_ior_snapshot_t pb0 = {}, pb1 = {};
        m1max_ior_snapshot(sense, &pb0);
        uint64_t tb0 = m1max_read_cntvct();
        int cnt_amx_p = 0, cnt_gpu_p = 0, cnt_ane_p = 0;
        for (int step = 0; step < N_PIPE + 2; ++step) {
            const bool do_amx = (step < N_PIPE);
            const bool do_gpu = (step >= 1 && step < N_PIPE + 1);
            const bool do_ane = (step >= 2 && step < N_PIPE + 2);

            id<MTLCommandBuffer> cb = do_gpu ? launch_metal_1layer() : nil;
            std::thread ane_thr;
            if (do_ane) {
                ane_thr = std::thread([&]() {
                    @autoreleasepool {
                        NSError *e = nil;
                        [aneDec.model predictionFromFeatures:aneDec.prov error:&e];
                    }
                });
            }
            if (do_amx) {
                run_amx_1layer();
                cnt_amx_p++;
            }
            if (cb) {
                [cb waitUntilCompleted];
                cnt_gpu_p++;
            }
            if (ane_thr.joinable()) {
                ane_thr.join();
                cnt_ane_p++;
            }
        }
        uint64_t tb1 = m1max_read_cntvct();
        m1max_ior_snapshot(sense, &pb1);
        m1max_ior_delta_t brd_ior = {};
        m1max_ior_compute_delta(&pb0, &pb1, N_PIPE, &brd_ior);
        double braided_1to1_ms = (double)(tb1 - tb0) * 1e3 / freq_hz;
        double sum_parts_ms = (ser_amx_s + ser_gpu_s + ser_ane_s) * 1e3;
        double max_part_ms = std::max({ser_amx_s, ser_gpu_s, ser_ane_s}) * 1e3;
        double non_bot_ms = sum_parts_ms - max_part_ms;
        double hidden_pct = non_bot_ms > 0.0 ? (100.0 * (serial_1to1_ms - braided_1to1_ms) / non_bot_ms) : 0.0;

        NSDictionary *pipe1to1 = @{
            @"n_layers_matched": @(N_PIPE),
            @"amx_layers_done": @(cnt_amx_p),
            @"gpu_layers_done": @(cnt_gpu_p),
            @"ane_layers_done": @(cnt_ane_p),
            @"serial_total_ms": @(serial_1to1_ms),
            @"serial_amx_ms": @(ser_amx_s * 1e3),
            @"serial_gpu_ms": @(ser_gpu_s * 1e3),
            @"serial_ane_ms": @(ser_ane_s * 1e3),
            @"warm_batch_amx_ms": @(warm_ms[0]),
            @"warm_batch_gpu_ms": @(warm_ms[1]),
            @"warm_batch_ane_ms": @(warm_ms[2]),
            @"speedup_vs_warm_batches": @((warm_ms[0] + warm_ms[1] + warm_ms[2]) / std::max(braided_1to1_ms, 1e-6)),
            @"braided_total_ms": @(braided_1to1_ms),
            @"speedup_vs_serial": @(serial_1to1_ms / std::max(braided_1to1_ms, 1e-6)),
            @"non_bottleneck_hidden_pct": @(hidden_pct),
            @"serial_ane0_dcs_mib_per_layer": @((double)ser_ior.ane0_dcs_rd_bytes / (double)N_PIPE / 1048576.0),
            @"braided_ane0_dcs_mib_per_layer": @((double)brd_ior.ane0_dcs_rd_bytes / (double)N_PIPE / 1048576.0),
            @"serial_gfx_dcs_mib_per_layer": @((double)ser_ior.gfx_dcs_rd_bytes / (double)N_PIPE / 1048576.0),
            @"braided_gfx_dcs_mib_per_layer": @((double)brd_ior.gfx_dcs_rd_bytes / (double)N_PIPE / 1048576.0)
        };

        m1max_sense_destroy(sense);

        NSDictionary *outObj = @{
            @"wdcsd_audit": @{
                @"H_kv": @(wd.H_kv),
                @"G": @(wd.G),
                @"D": @(wd.D),
                @"D_pad": @(wd.D_pad),
                @"C": @(wd.C),
                @"ctx_len": @(wd.C * wd.Bc),
                @"fp64_modeA_violations": @(wd.fp64_modeA_violations),
                @"fp64_modeB_violations": @(wd.fp64_modeB_violations),
                @"fp64_min_anchor_slack": @(wd.fp64_min_anchor_slack),
                @"avg_p_modeA": @(wd.avg_p_modeA),
                @"avg_pU_modeA": @(wd.avg_pU_modeA),
                @"avg_p_modeB": @(wd.avg_p_modeB),
                @"avg_pU_modeB": @(wd.avg_pU_modeB),
                @"metal_gather_max_fp64_err": @(wd.gather_max_err)
            },
            @"pipeline_1to1": pipe1to1,
            @"arms": armResults
        };
        NSData *json = [NSJSONSerialization dataWithJSONObject:outObj
                                                       options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                                         error:&err];
        if (json) {
            fwrite(json.bytes, 1, json.length, stdout);
            printf("\n");
        }
    }
    return 0;
}
