// dory_loop_and_gpu_bench.mm
// Wave-5 Priority 2 Part 2 & Arm 4:
//   1. Honest full-bandwidth pipelined Metal GPU Dory-2.0-4B relu2 MLP baselines
//      (FP16, packed W4 lut4_g64_out, packed W2 lut2_g64_out) locked at GPUPH P6 (1296 MHz).
//   2. Ring-buffered cold-DRAM (R=1 non-looped) vs 4x-looped (R=4 recurrent core L15..L36)
//      SLC residency tomography comparing Metal/SLC vs 16-core ANE constexpr_lut_to_dense!
//   3. Full V020 IOReport AMC Stats (GFX/ANE0 DCS RD), GPU Energy (mJ/tok, tok/J),
//      GPUPH P6 lock, V018 Group 13 SLC hit rate, V011b SMC seqlock, PSTR/PSVR, IOHID tdie0.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <string>
#include <vector>

#include "sense_compat.h"

// Dory-2.0-4B exact MLP geometry: hidden=3072, intermediate=12288, relu2(x)=max(x,0)^2.
static constexpr uint32_t kHidden = 3072;
static constexpr uint32_t kInter = 12288;
static constexpr uint32_t kGroup = 64;

static NSString *const kMetalMLPSrc = @R"(
#include <metal_stdlib>
using namespace metal;

// ----------------------------------------------------------------------------
// 1. Full-bandwidth FP16 GEMV (one simdgroup = 32 lanes computes 1 output row,
//    using 16-byte uint4 vectorized loads = 8 halfs/lane = 256 halfs/wave).
// ----------------------------------------------------------------------------
kernel void gemv_fp16_relu2(
    device const half *W       [[buffer(0)]], // [M, K] row-major
    device const half *x       [[buffer(1)]], // [K]
    device half *y             [[buffer(2)]], // [M]
    constant uint &M           [[buffer(3)]],
    constant uint &K           [[buffer(4)]],
    constant uint &apply_relu2 [[buffer(5)]],
    constant uint &add_res     [[buffer(6)]],
    device const half *res_in  [[buffer(7)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    // 8 simdgroups per TG -> 8 rows per TG
    uint row = tgid * 8u + sg_id;
    if (row >= M) return;

    device const uint4 *w_row = reinterpret_cast<device const uint4 *>(W + (ulong)row * K);
    device const uint4 *x_vec = reinterpret_cast<device const uint4 *>(x);
    uint k_vec = K >> 3; // 8 halfs per uint4

    float acc = 0.0f;
    for (uint i = lane; i < k_vec; i += 32u) {
        uint4 wq = w_row[i];
        uint4 xq = x_vec[i];
        half4 w0 = as_type<half4>(wq.xy);
        half4 w1 = as_type<half4>(wq.zw);
        half4 x0 = as_type<half4>(xq.xy);
        half4 x1 = as_type<half4>(xq.zw);
        acc += dot(float4(w0), float4(x0)) + dot(float4(w1), float4(x1));
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (apply_relu2 != 0u) {
            float r = max(acc, 0.0f);
            acc = r * r;
        }
        if (add_res != 0u) {
            acc = float(res_in[row]) + 0.01f * acc;
        }
        y[row] = half(clamp(acc, -65000.0f, 65000.0f));
    }
}

// ----------------------------------------------------------------------------
// 2. Full-bandwidth W4 lut4_g64_out GEMV:
//    W_idx is [M, K/2] uint8 packed (2 nibbles/byte).
//    Each lane loads uint4 (16 bytes = 32 nibbles = 32 weights) per step!
//    LUT is [M/64, 16] half (shared across 64 output rows -> cached in registers!).
// ----------------------------------------------------------------------------
kernel void gemv_lut4_g64_relu2(
    device const uint4 *W_idx  [[buffer(0)]], // [M, K/32] uint4
    device const half *lut     [[buffer(1)]], // [M/64, 16]
    device const half *x       [[buffer(2)]], // [K]
    device half *y             [[buffer(3)]], // [M]
    constant uint &M           [[buffer(4)]],
    constant uint &K           [[buffer(5)]],
    constant uint &apply_relu2 [[buffer(6)]],
    constant uint &add_res     [[buffer(7)]],
    device const half *res_in  [[buffer(8)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    uint row = tgid * 8u + sg_id;
    if (row >= M) return;

    // Stage 16-entry FP16 LUT for each of the 8 simdgroups in threadgroup SRAM (avoids private scratchpad spill!)
    threadgroup half tg_lut[8][16];
    uint g = row >> 6;
    device const half *g_lut = lut + g * 16u;
    if (lane < 16u) {
        tg_lut[sg_id][lane] = g_lut[lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint k_chunks = K >> 5; // 32 weights per uint4
    device const uint4 *w_row = W_idx + (ulong)row * k_chunks;
    device const half4 *x_h4 = reinterpret_cast<device const half4 *>(x);

    float acc = 0.0f;
    for (uint i = lane; i < k_chunks; i += 32u) {
        uint4 pack = w_row[i];
        uint base_h4 = i << 3; // 8 half4s = 32 weights

        uint words[4] = { pack.x, pack.y, pack.z, pack.w };
        for (uint w = 0u; w < 4u; ++w) {
            uint u = words[w];
            half4 wlo = half4(tg_lut[sg_id][u & 15u], tg_lut[sg_id][(u >> 4u) & 15u],
                              tg_lut[sg_id][(u >> 8u) & 15u], tg_lut[sg_id][(u >> 12u) & 15u]);
            half4 whi = half4(tg_lut[sg_id][(u >> 16u) & 15u], tg_lut[sg_id][(u >> 20u) & 15u],
                              tg_lut[sg_id][(u >> 24u) & 15u], tg_lut[sg_id][(u >> 28u) & 15u]);
            half4 xlo = x_h4[base_h4 + (w << 1)];
            half4 xhi = x_h4[base_h4 + (w << 1) + 1u];
            acc += dot(float4(wlo), float4(xlo)) + dot(float4(whi), float4(xhi));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (apply_relu2 != 0u) {
            float r = max(acc, 0.0f);
            acc = r * r;
        }
        if (add_res != 0u) {
            acc = float(res_in[row]) + 0.01f * acc;
        }
        y[row] = half(clamp(acc, -65000.0f, 65000.0f));
    }
}

// ----------------------------------------------------------------------------
// 3. Full-bandwidth W2 lut2_g64_out GEMV:
//    Each lane loads uint4 (16 bytes = 64 2-bit indices = 64 weights) per step!
//    LUT is [M/64, 4] half (4 centroids fit in a single half4 register!).
// ----------------------------------------------------------------------------
kernel void gemv_lut2_g64_relu2(
    device const uint4 *W_idx  [[buffer(0)]], // [M, K/64] uint4
    device const half4 *lut4   [[buffer(1)]], // [M/64]
    device const half *x       [[buffer(2)]], // [K]
    device half *y             [[buffer(3)]], // [M]
    constant uint &M           [[buffer(4)]],
    constant uint &K           [[buffer(5)]],
    constant uint &apply_relu2 [[buffer(6)]],
    constant uint &add_res     [[buffer(7)]],
    device const half *res_in  [[buffer(8)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    uint row = tgid * 8u + sg_id;
    if (row >= M) return;

    half4 tbl = lut4[row >> 6];
    half table[4] = { tbl.x, tbl.y, tbl.z, tbl.w };

    uint k_chunks = K >> 6; // 64 weights per uint4
    device const uint4 *w_row = W_idx + (ulong)row * k_chunks;
    device const half4 *x_h4 = reinterpret_cast<device const half4 *>(x);

    float acc = 0.0f;
    for (uint i = lane; i < k_chunks; i += 32u) {
        uint4 pack = w_row[i];
        uint base_h4 = i << 4; // 16 half4s = 64 weights
        uint words[4] = { pack.x, pack.y, pack.z, pack.w };
        for (uint w = 0u; w < 4u; ++w) {
            uint u = words[w];
            for (uint q = 0u; q < 4u; ++q) {
                uint b = (u >> (q << 3)) & 0xFFu;
                half4 wv = half4(table[b & 3u], table[(b >> 2u) & 3u],
                                 table[(b >> 4u) & 3u], table[(b >> 6u) & 3u]);
                half4 xv = x_h4[base_h4 + (w << 2) + q];
                acc += dot(float4(wv), float4(xv));
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (apply_relu2 != 0u) {
            float r = max(acc, 0.0f);
            acc = r * r;
        }
        if (add_res != 0u) {
            acc = float(res_in[row]) + 0.01f * acc;
        }
        y[row] = half(clamp(acc, -65000.0f, 65000.0f));
    }
}
)";

struct MetalLayerSlot {
    id<MTLBuffer> up_w = nil;
    id<MTLBuffer> up_lut = nil;
    id<MTLBuffer> dn_w = nil;
    id<MTLBuffer> dn_lut = nil;
    size_t logical_bytes = 0;
};

static uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static MetalLayerSlot alloc_slot(id<MTLDevice> dev, int bits, uint32_t seed) {
    MetalLayerSlot slot;
    uint32_t s = seed;
    const size_t n_up = (size_t)kInter * kHidden;
    const size_t n_dn = (size_t)kHidden * kInter;

    if (bits == 16) {
        slot.up_w = [dev newBufferWithLength:n_up * 2 options:MTLResourceStorageModeShared];
        slot.dn_w = [dev newBufferWithLength:n_dn * 2 options:MTLResourceStorageModeShared];
        __fp16 *pu = (__fp16 *)slot.up_w.contents;
        __fp16 *pd = (__fp16 *)slot.dn_w.contents;
        for (size_t i = 0; i < n_up; ++i) {
            int v = (int)(xorshift32(s) & 255u) - 128;
            pu[i] = (__fp16)(v * 0.00025f);
        }
        for (size_t i = 0; i < n_dn; ++i) {
            int v = (int)(xorshift32(s) & 255u) - 128;
            pd[i] = (__fp16)(v * 0.00012f);
        }
        slot.logical_bytes = (n_up + n_dn) * 2;
    } else if (bits == 4) {
        slot.up_w = [dev newBufferWithLength:n_up / 2 options:MTLResourceStorageModeShared];
        slot.dn_w = [dev newBufferWithLength:n_dn / 2 options:MTLResourceStorageModeShared];
        slot.up_lut = [dev newBufferWithLength:(kInter / kGroup) * 16 * 2 options:MTLResourceStorageModeShared];
        slot.dn_lut = [dev newBufferWithLength:(kHidden / kGroup) * 16 * 2 options:MTLResourceStorageModeShared];
        uint32_t *pu = (uint32_t *)slot.up_w.contents;
        uint32_t *pd = (uint32_t *)slot.dn_w.contents;
        for (size_t i = 0; i < n_up / 8; ++i) pu[i] = xorshift32(s);
        for (size_t i = 0; i < n_dn / 8; ++i) pd[i] = xorshift32(s);
        __fp16 *lu = (__fp16 *)slot.up_lut.contents;
        __fp16 *ld = (__fp16 *)slot.dn_lut.contents;
        for (size_t i = 0; i < (kInter / kGroup) * 16; ++i)
            lu[i] = (__fp16)((((int)(i % 16) - 7.5f) / 7.5f) * 0.03f);
        for (size_t i = 0; i < (kHidden / kGroup) * 16; ++i)
            ld[i] = (__fp16)((((int)(i % 16) - 7.5f) / 7.5f) * 0.015f);
        slot.logical_bytes = (n_up + n_dn) / 2 + ((kInter + kHidden) / kGroup) * 16 * 2;
    } else {
        slot.up_w = [dev newBufferWithLength:n_up / 4 options:MTLResourceStorageModeShared];
        slot.dn_w = [dev newBufferWithLength:n_dn / 4 options:MTLResourceStorageModeShared];
        slot.up_lut = [dev newBufferWithLength:(kInter / kGroup) * 4 * 2 options:MTLResourceStorageModeShared];
        slot.dn_lut = [dev newBufferWithLength:(kHidden / kGroup) * 4 * 2 options:MTLResourceStorageModeShared];
        uint32_t *pu = (uint32_t *)slot.up_w.contents;
        uint32_t *pd = (uint32_t *)slot.dn_w.contents;
        for (size_t i = 0; i < n_up / 16; ++i) pu[i] = xorshift32(s);
        for (size_t i = 0; i < n_dn / 16; ++i) pd[i] = xorshift32(s);
        __fp16 *lu = (__fp16 *)slot.up_lut.contents;
        __fp16 *ld = (__fp16 *)slot.dn_lut.contents;
        const float c4[4] = {-1.51f, -0.45f, 0.45f, 1.51f};
        for (size_t i = 0; i < (kInter / kGroup) * 4; ++i) lu[i] = (__fp16)(c4[i & 3] * 0.02f);
        for (size_t i = 0; i < (kHidden / kGroup) * 4; ++i) ld[i] = (__fp16)(c4[i & 3] * 0.01f);
        slot.logical_bytes = (n_up + n_dn) / 4 + ((kInter + kHidden) / kGroup) * 4 * 2;
    }
    return slot;
}

static void encode_mlp_pass(id<MTLComputeCommandEncoder> enc,
                            id<MTLComputePipelineState> pso,
                            int bits,
                            const MetalLayerSlot &slot,
                            id<MTLBuffer> buf_x,
                            id<MTLBuffer> buf_h,
                            id<MTLBuffer> buf_y) {
    uint32_t m_up = kInter, k_up = kHidden, relu_on = 1, res_off = 0;
    uint32_t m_dn = kHidden, k_dn = kInter, relu_off = 0, res_on = 1;

    [enc setComputePipelineState:pso];
    if (bits == 16) {
        [enc setBuffer:slot.up_w offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_h offset:0 atIndex:2];
        [enc setBytes:&m_up length:4 atIndex:3];
        [enc setBytes:&k_up length:4 atIndex:4];
        [enc setBytes:&relu_on length:4 atIndex:5];
        [enc setBytes:&res_off length:4 atIndex:6];
        [enc setBuffer:buf_x offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(m_up / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setBuffer:slot.dn_w offset:0 atIndex:0];
        [enc setBuffer:buf_h offset:0 atIndex:1];
        [enc setBuffer:buf_y offset:0 atIndex:2];
        [enc setBytes:&m_dn length:4 atIndex:3];
        [enc setBytes:&k_dn length:4 atIndex:4];
        [enc setBytes:&relu_off length:4 atIndex:5];
        [enc setBytes:&res_on length:4 atIndex:6];
        [enc setBuffer:buf_x offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(m_dn / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setBuffer:slot.up_w offset:0 atIndex:0];
        [enc setBuffer:slot.up_lut offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_h offset:0 atIndex:3];
        [enc setBytes:&m_up length:4 atIndex:4];
        [enc setBytes:&k_up length:4 atIndex:5];
        [enc setBytes:&relu_on length:4 atIndex:6];
        [enc setBytes:&res_off length:4 atIndex:7];
        [enc setBuffer:buf_x offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(m_up / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setBuffer:slot.dn_w offset:0 atIndex:0];
        [enc setBuffer:slot.dn_lut offset:0 atIndex:1];
        [enc setBuffer:buf_h offset:0 atIndex:2];
        [enc setBuffer:buf_y offset:0 atIndex:3];
        [enc setBytes:&m_dn length:4 atIndex:4];
        [enc setBytes:&k_dn length:4 atIndex:5];
        [enc setBytes:&relu_off length:4 atIndex:6];
        [enc setBytes:&res_on length:4 atIndex:7];
        [enc setBuffer:buf_x offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(m_dn / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// Verify Metal kernel exactness against FP64 CPU reference on first 16 rows
static double verify_metal_correctness(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q,
                                       id<MTLComputePipelineState> pso,
                                       int bits,
                                       const MetalLayerSlot &slot) {
    id<MTLBuffer> bx = [dev newBufferWithLength:kHidden * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bh = [dev newBufferWithLength:kInter * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:kHidden * 2 options:MTLResourceStorageModeShared];
    __fp16 *px = (__fp16 *)bx.contents;
    for (uint32_t i = 0; i < kHidden; ++i) px[i] = (__fp16)(((int)(i % 19) - 9) * 0.08f);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_mlp_pass(enc, pso, bits, slot, bx, bh, by);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    __fp16 *ph = (__fp16 *)bh.contents;
    double max_err = 0.0;
    for (uint32_t row = 0; row < 16; ++row) {
        double acc = 0.0;
        if (bits == 16) {
            const __fp16 *w = (const __fp16 *)slot.up_w.contents + (size_t)row * kHidden;
            for (uint32_t k = 0; k < kHidden; ++k) acc += (double)w[k] * (double)px[k];
        } else if (bits == 4) {
            const uint8_t *w = (const uint8_t *)slot.up_w.contents + (size_t)row * (kHidden / 2);
            const __fp16 *lut = (const __fp16 *)slot.up_lut.contents + (row / kGroup) * 16;
            for (uint32_t k = 0; k < kHidden; k += 2) {
                uint8_t b = w[k >> 1];
                acc += (double)lut[b & 15u] * (double)px[k];
                acc += (double)lut[(b >> 4u) & 15u] * (double)px[k + 1];
            }
        } else {
            const uint8_t *w = (const uint8_t *)slot.up_w.contents + (size_t)row * (kHidden / 4);
            const __fp16 *lut = (const __fp16 *)slot.up_lut.contents + (row / kGroup) * 4;
            for (uint32_t k = 0; k < kHidden; k += 4) {
                uint8_t b = w[k >> 2];
                for (uint32_t q2 = 0; q2 < 4; ++q2) {
                    acc += (double)lut[(b >> (q2 * 2)) & 3u] * (double)px[k + q2];
                }
            }
        }
        double r = acc > 0.0 ? acc : 0.0;
        double ref = r * r;
        double got = (double)ph[row];
        double err = fabs(got - ref);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

static NSDictionary *run_metal_arm(const char *arm_name,
                                   id<MTLDevice> dev,
                                   id<MTLCommandQueue> q,
                                   id<MTLComputePipelineState> pso,
                                   int bits,
                                   const std::vector<MetalLayerSlot> &ring,
                                   int layers_per_block,
                                   int loops_r,
                                   int n_blocks,
                                   m1max_sense_ctx_t *sense) {
    id<MTLBuffer> bx = [dev newBufferWithLength:kHidden * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bh = [dev newBufferWithLength:kInter * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:kHidden * 2 options:MTLResourceStorageModeShared];
    __fp16 *px = (__fp16 *)bx.contents;
    for (uint32_t i = 0; i < kHidden; ++i) px[i] = (__fp16)(((int)(i % 19) - 9) * 0.08f);

    double max_ref_err = verify_metal_correctness(dev, q, pso, bits, ring[0]);

    // Warmup 24 blocks so GPUPH locks cleanly at P6 (1296 MHz) from arm 1 onward.
    const int inflight_depth = (loops_r > 1) ? 2 : 4;
    dispatch_semaphore_t inflight = dispatch_semaphore_create(inflight_depth);
    for (int w = 0; w < 24; ++w) {
        dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        int base = (w * layers_per_block) % (int)ring.size();
        for (int r = 0; r < loops_r; ++r) {
            for (int l = 0; l < layers_per_block; ++l) {
                int idx = (base + l) % (int)ring.size();
                encode_mlp_pass(enc, pso, bits, ring[idx], (r & 1) ? by : bx, bh, (r & 1) ? bx : by);
            }
        }
        [enc endEncoding];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
            (void)c;
            dispatch_semaphore_signal(inflight);
        }];
        [cb commit];
    }
    for (int k = 0; k < inflight_depth; ++k) dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < inflight_depth; ++k) dispatch_semaphore_signal(inflight);

    // Timed burst with V020 IOReport + SMC seqlock + IOHID tdie0
    float pstr_before = NAN, psvr_before = NAN;
    m1max_smc_read_f32(sense, "PSTR", &pstr_before, nullptr);
    m1max_smc_read_f32(sense, "PSVR", &psvr_before, nullptr);
    m1max_hid_sample_t tdie_before = {};
    m1max_hid_read_tdie0(sense, &tdie_before);

    m1max_ior_snapshot_t s0 = {}, s1 = {};
    m1max_ior_snapshot(sense, &s0);
    uint64_t t0 = m1max_read_cntvct();

    // Pack 4 blocks per CB on looped arms so GPUPH stays strictly locked at P6 (1296 MHz)
    // while each 1-slot R=4 loop executes cleanly without cross-CB SLC eviction!
    const int blks_per_cb = (loops_r > 1) ? 4 : 1;
    for (int b0 = 0; b0 < n_blocks; b0 += blks_per_cb) {
        int b_end = std::min(b0 + blks_per_cb, n_blocks);
        dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int b = b0; b < b_end; ++b) {
            int base = (b * layers_per_block) % (int)ring.size();
            for (int r = 0; r < loops_r; ++r) {
                for (int l = 0; l < layers_per_block; ++l) {
                    int idx = (base + l) % (int)ring.size();
                    encode_mlp_pass(enc, pso, bits, ring[idx], ((r + l) & 1) ? by : bx, bh, ((r + l) & 1) ? bx : by);
                }
            }
        }
        [enc endEncoding];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
            (void)c;
            dispatch_semaphore_signal(inflight);
        }];
        [cb commit];
    }
    for (int k = 0; k < inflight_depth; ++k) dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < inflight_depth; ++k) dispatch_semaphore_signal(inflight);

    uint64_t t1 = m1max_read_cntvct();
    m1max_ior_snapshot(sense, &s1);

    float pstr_after = NAN, psvr_after = NAN;
    m1max_smc_read_f32(sense, "PSTR", &pstr_after, nullptr);
    m1max_smc_read_f32(sense, "PSVR", &psvr_after, nullptr);
    m1max_smc_pair_t tp_pair = {};
    m1max_smc_read_pair_seqlock(sense, "Tp00", "Tp01", 8, &tp_pair);
    m1max_hid_sample_t tdie_after = {};
    m1max_hid_read_tdie0(sense, &tdie_after);

    const int64_t total_layer_passes = (int64_t)n_blocks * layers_per_block * loops_r;
    m1max_ior_delta_t d = {};
    m1max_ior_compute_delta(&s0, &s1, total_layer_passes, &d);

    double freq = (double)m1max_read_cntfrq();
    double wall_s = (double)(t1 - t0) / freq;
    double us_per_pass = (wall_s * 1e6) / (double)total_layer_passes;
    double us_per_block = (wall_s * 1e6) / (double)n_blocks;
    double logical_mib_per_pass = (double)ring[0].logical_bytes / 1048576.0;
    double eff_gb_s = ((double)ring[0].logical_bytes * (double)total_layer_passes) / (wall_s * 1e9);
    double gfx_dcs_mib_per_pass = (double)d.gfx_dcs_rd_bytes / (double)total_layer_passes / 1048576.0;
    double gfx_fab_mib_per_pass = (double)d.gfx_fabric_rd_bytes / (double)total_layer_passes / 1048576.0;
    double dcs_per_unique_block_mib = (double)d.gfx_dcs_rd_bytes / (double)(n_blocks * layers_per_block) / 1048576.0;
    double unique_w_mib = logical_mib_per_pass * (double)layers_per_block;

    // Check sink value non-NaN
    __fp16 *py = (__fp16 *)by.contents;
    double sink_sum = 0.0;
    for (uint32_t i = 0; i < 64; ++i) sink_sum += fabs((double)py[i]);

    return @{
        @"arm": [NSString stringWithUTF8String:arm_name],
        @"engine": @"Metal_GPU_32c",
        @"bits": @(bits),
        @"layers_per_block": @(layers_per_block),
        @"loops_r": @(loops_r),
        @"ring_slots": @((int)ring.size()),
        @"n_blocks": @(n_blocks),
        @"total_layer_passes": @(total_layer_passes),
        @"wall_s": @(wall_s),
        @"us_per_layer_pass": @(us_per_pass),
        @"us_per_looped_block": @(us_per_block),
        @"logical_mib_per_layer": @(logical_mib_per_pass),
        @"working_set_mib": @(unique_w_mib),
        @"effective_bw_gb_s": @(eff_gb_s),
        @"gfx_fabric_rd_mib_per_pass": @(gfx_fab_mib_per_pass),
        @"gfx_dcs_rd_mib_per_pass": @(gfx_dcs_mib_per_pass),
        @"gfx_dcs_rd_mib_per_unique_layer": @(dcs_per_unique_block_mib),
        @"dcs_x_unique_w": @(dcs_per_unique_block_mib / logical_mib_per_pass),
        @"dcs_x_pass_w": @(gfx_dcs_mib_per_pass / logical_mib_per_pass),
        @"ane0_dcs_rd_mib_per_pass": @((double)d.ane0_dcs_rd_bytes / (double)total_layer_passes / 1048576.0),
        @"group13_slc_hit_rate": isfinite(d.group13_slc_hit_rate) ? @(d.group13_slc_hit_rate) : [NSNull null],
        @"gfx_dcs_slc_hit_rate": isfinite(d.gfx_dcs_slc_hit_rate) ? @(d.gfx_dcs_slc_hit_rate) : [NSNull null],
        @"gpu_energy_nj": @(d.gpu_energy_nj),
        @"gpu_avg_watts": isfinite(d.gpu_avg_watts) ? @(d.gpu_avg_watts) : [NSNull null],
        @"gpu_mj_per_layer_pass": isfinite(d.gpu_mj_per_decode) ? @(d.gpu_mj_per_decode) : [NSNull null],
        @"gpu_passes_per_joule": isfinite(d.gpu_tok_per_joule) ? @(d.gpu_tok_per_joule) : [NSNull null],
        @"gpuph_active_duty": isfinite(d.gpuph_active_duty) ? @(d.gpuph_active_duty) : [NSNull null],
        @"gpuph_p6_frac": isfinite(d.gpuph_p6_active_fraction) ? @(d.gpuph_p6_active_fraction) : [NSNull null],
        @"gpuph_weighted_mhz": @(d.gpuph_weighted_mhz),
        @"gpuph_p6_locked": @(d.gpuph_p6_locked != 0),
        @"smc_pstr_w_after": isfinite(pstr_after) ? @(pstr_after) : [NSNull null],
        @"smc_psvr_w_after": isfinite(psvr_after) ? @(psvr_after) : [NSNull null],
        @"smc_tp00_c": tp_pair.ok ? @(tp_pair.val_a) : [NSNull null],
        @"hid_tdie0_c_after": tdie_after.ok ? @(tdie_after.decoded_val) : [NSNull null],
        @"max_fp64_ref_err": @(max_ref_err),
        @"sink_l1_64": @(sink_sum)
    };
}

static NSDictionary *run_ane_model_arm(const char *arm_name,
                                       NSString *mlcPath,
                                       int bits,
                                       int loops_r,
                                       double logical_mib_per_layer,
                                       int n_iters,
                                       m1max_sense_ctx_t *sense) {
    NSError *err = nil;
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel *model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:mlcPath] configuration:cfg error:&err];
    if (!model) {
        fprintf(stderr, "Failed loading %s: %s\n", [mlcPath UTF8String], [[err description] UTF8String]);
        return @{@"arm": [NSString stringWithUTF8String:arm_name], @"error": @"load_failed"};
    }
    NSMutableDictionary *inDict = [NSMutableDictionary dictionary];
    for (NSString *k in model.modelDescription.inputDescriptionsByName) {
        MLFeatureDescription *fd = model.modelDescription.inputDescriptionsByName[k];
        MLMultiArrayConstraint *c = fd.multiArrayConstraint;
        MLMultiArray *arr = [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&err];
        [arr getMutableBytesWithHandler:^(void *bytes, NSInteger sz, NSArray<NSNumber *> *strides) {
            (void)sz;
            (void)strides;
            __fp16 *p = (__fp16 *)bytes;
            for (NSInteger i = 0; i < arr.count; ++i) p[i] = (__fp16)(((int)(i % 19) - 9) * 0.08f);
        }];
        inDict[k] = [MLFeatureValue featureValueWithMultiArray:arr];
    }
    MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&err];

    for (int w = 0; w < 6; ++w) {
        [model predictionFromFeatures:prov error:&err];
    }

    float pstr_before = NAN, psvr_before = NAN;
    m1max_smc_read_f32(sense, "PSTR", &pstr_before, nullptr);
    m1max_smc_read_f32(sense, "PSVR", &psvr_before, nullptr);

    m1max_ior_snapshot_t s0 = {}, s1 = {};
    m1max_ior_snapshot(sense, &s0);
    uint64_t t0 = m1max_read_cntvct();
    std::vector<double> lats;
    lats.reserve((size_t)n_iters);
    double freq = (double)m1max_read_cntfrq();

    // Run at least n_iters AND >= 1.3s so SMC's 1 Hz power latch captures true steady-state ANE PSVR/PSTR.
    for (int i = 0; i < n_iters || ((double)(m1max_read_cntvct() - t0) / freq) < 1.35; ++i) {
        uint64_t a = m1max_read_cntvct();
        id<MLFeatureProvider> out = [model predictionFromFeatures:prov error:&err];
        uint64_t b = m1max_read_cntvct();
        if (!out) {
            fprintf(stderr, "ANE predict failed on %s: %s\n", arm_name, [[err description] UTF8String]);
            break;
        }
        lats.push_back((double)(b - a) * 1e6 / freq);
        if (i > 4000) break;
    }

    uint64_t t1 = m1max_read_cntvct();
    m1max_ior_snapshot(sense, &s1);

    float pstr_after = NAN, psvr_after = NAN;
    m1max_smc_read_f32(sense, "PSTR", &pstr_after, nullptr);
    m1max_smc_read_f32(sense, "PSVR", &psvr_after, nullptr);
    m1max_hid_sample_t tdie_after = {};
    m1max_hid_read_tdie0(sense, &tdie_after);

    int64_t total_passes = (int64_t)lats.size() * loops_r;
    m1max_ior_delta_t d = {};
    m1max_ior_compute_delta(&s0, &s1, total_passes > 0 ? total_passes : 1, &d);

    double wall_s = (double)(t1 - t0) / freq;
    double us_per_pass = total_passes > 0 ? (wall_s * 1e6) / (double)total_passes : -1.0;
    double us_per_call = lats.empty() ? -1.0 : (wall_s * 1e6) / (double)lats.size();
    double ane_dcs_per_pass = total_passes > 0 ? (double)d.ane0_dcs_rd_bytes / (double)total_passes / 1048576.0 : 0.0;
    double ane_fab_per_pass = total_passes > 0 ? (double)d.ane0_fabric_rd_bytes / (double)total_passes / 1048576.0 : 0.0;
    double ane_dcs_per_call = lats.empty() ? 0.0 : (double)d.ane0_dcs_rd_bytes / (double)lats.size() / 1048576.0;
    double eff_gb_s = (logical_mib_per_layer * 1048576.0 * (double)total_passes) / (wall_s * 1e9);

    return @{
        @"arm": [NSString stringWithUTF8String:arm_name],
        @"engine": @"ANE_H13_16c",
        @"bits": @(bits),
        @"layers_per_block": @(1),
        @"loops_r": @(loops_r),
        @"n_blocks": @((int)lats.size()),
        @"total_layer_passes": @(total_passes),
        @"wall_s": @(wall_s),
        @"us_per_layer_pass": @(us_per_pass),
        @"us_per_looped_block": @(us_per_call),
        @"logical_mib_per_layer": @(logical_mib_per_layer),
        @"working_set_mib": @(logical_mib_per_layer),
        @"effective_bw_gb_s": @(eff_gb_s),
        @"ane0_fabric_rd_mib_per_pass": @(ane_fab_per_pass),
        @"ane0_dcs_rd_mib_per_pass": @(ane_dcs_per_pass),
        @"ane0_dcs_rd_mib_per_unique_layer": @(ane_dcs_per_call),
        @"dcs_x_unique_w": @(ane_dcs_per_call / logical_mib_per_layer),
        @"dcs_x_pass_w": @(ane_dcs_per_pass / logical_mib_per_layer),
        @"gfx_dcs_rd_mib_per_pass": @((double)d.gfx_dcs_rd_bytes / (double)std::max<int64_t>(total_passes, 1) / 1048576.0),
        @"ane0_dcs_slc_hit_rate": isfinite(d.ane0_dcs_slc_hit_rate) ? @(d.ane0_dcs_slc_hit_rate) : [NSNull null],
        @"smc_pstr_w_after": isfinite(pstr_after) ? @(pstr_after) : [NSNull null],
        @"smc_psvr_w_after": isfinite(psvr_after) ? @(psvr_after) : [NSNull null],
        @"hid_tdie0_c_after": tdie_after.ok ? @(tdie_after.decoded_val) : [NSNull null],
        @"group11_hits": @(d.group11_hits),
        @"group11_misses": @(d.group11_misses)
    };
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSString *aneLut4R1 = nil;
        NSString *aneLut4R4 = nil;
        NSString *aneLut2R1 = nil;
        NSString *aneLut2R4 = nil;
        NSString *aneFp16R1 = nil;

        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--ane-lut4-r1") == 0 && i + 1 < argc) aneLut4R1 = [NSString stringWithUTF8String:argv[++i]];
            else if (strcmp(argv[i], "--ane-lut4-r4") == 0 && i + 1 < argc) aneLut4R4 = [NSString stringWithUTF8String:argv[++i]];
            else if (strcmp(argv[i], "--ane-lut2-r1") == 0 && i + 1 < argc) aneLut2R1 = [NSString stringWithUTF8String:argv[++i]];
            else if (strcmp(argv[i], "--ane-lut2-r4") == 0 && i + 1 < argc) aneLut2R4 = [NSString stringWithUTF8String:argv[++i]];
            else if (strcmp(argv[i], "--ane-fp16-r1") == 0 && i + 1 < argc) aneFp16R1 = [NSString stringWithUTF8String:argv[++i]];
        }

        m1max_sense_ctx_t *sense = m1max_sense_create();
        if (!sense) {
            fprintf(stderr, "m1max_sense_create failed\n");
            return 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalMLPSrc options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile err: %s\n", [[err description] UTF8String]);
            m1max_sense_destroy(sense);
            return 1;
        }
        id<MTLComputePipelineState> pso16 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_fp16_relu2"] error:&err];
        id<MTLComputePipelineState> pso4 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_lut4_g64_relu2"] error:&err];
        id<MTLComputePipelineState> pso2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_lut2_g64_relu2"] error:&err];

        NSMutableArray *results = [NSMutableArray array];

        // 1. Metal FP16 (144 MiB/layer -> ring of 2 = 288 MiB >> 48 MiB SLC)
        {
            std::vector<MetalLayerSlot> ring16;
            ring16.push_back(alloc_slot(dev, 16, 101u));
            ring16.push_back(alloc_slot(dev, 16, 102u));
            [results addObject:run_metal_arm("metal_fp16_1L_r1_cold", dev, q, pso16, 16, ring16, 1, 1, 200, sense)];
            [results addObject:run_metal_arm("metal_fp16_1L_r4_loop", dev, q, pso16, 16, ring16, 1, 4, 60, sense)];
        }

        // 2. Metal W4 lut4_g64_out (36.0 MiB/layer -> ring of 4 = 144 MiB >> 48 MiB SLC)
        //    - 1L R=1 cold: streams 36 MiB from DRAM each layer (simulates 13 non-looped MLPs)
        //    - 1L R=4 loop: pass 0 loads 36 MiB into 48 MiB SLC; passes 1..3 HIT SLC!
        //    - 2L R=4 loop: 72 MiB > 48 MiB SLC -> spills SLC (proves exact capacity knee!)
        {
            std::vector<MetalLayerSlot> ring4;
            for (uint32_t k = 0; k < 4; ++k) ring4.push_back(alloc_slot(dev, 4, 201u + k));
            [results addObject:run_metal_arm("metal_lut4_g64_1L_r1_cold", dev, q, pso4, 4, ring4, 1, 1, 600, sense)];
            [results addObject:run_metal_arm("metal_lut4_g64_1L_r4_loop_slc", dev, q, pso4, 4, ring4, 1, 4, 220, sense)];
            [results addObject:run_metal_arm("metal_lut4_g64_2L_r4_loop_spill", dev, q, pso4, 4, ring4, 2, 4, 100, sense)];
        }

        // 3. Metal W2 lut2_g64_out (18.0 MiB/layer -> ring of 6 = 108 MiB >> 48 MiB SLC)
        //    - 1L R=1 cold: 18 MiB DRAM
        //    - 1L R=4 loop: 18 MiB fits SLC easily
        //    - 2L R=4 loop: 36 MiB ALSO FITS 48 MiB SLC!
        //    - 4L R=4 loop: 72 MiB spills SLC!
        {
            std::vector<MetalLayerSlot> ring2;
            for (uint32_t k = 0; k < 6; ++k) ring2.push_back(alloc_slot(dev, 2, 301u + k));
            [results addObject:run_metal_arm("metal_lut2_g64_1L_r1_cold", dev, q, pso2, 2, ring2, 1, 1, 900, sense)];
            [results addObject:run_metal_arm("metal_lut2_g64_1L_r4_loop_slc", dev, q, pso2, 2, ring2, 1, 4, 360, sense)];
            [results addObject:run_metal_arm("metal_lut2_g64_2L_r4_loop_slc", dev, q, pso2, 2, ring2, 2, 4, 200, sense)];
            [results addObject:run_metal_arm("metal_lut2_g64_4L_r4_loop_spill", dev, q, pso2, 2, ring2, 4, 4, 80, sense)];
        }

        // 4. Cool down 1.3s so SMC 1 Hz power latch clears Metal GPU power before ANE arms!
        usleep(1300000);
        if (aneFp16R1) [results addObject:run_ane_model_arm("ane_fp16_1L_r1", aneFp16R1, 16, 1, 144.0, 40, sense)];
        if (aneLut4R1) [results addObject:run_ane_model_arm("ane_lut4_g64_1L_r1", aneLut4R1, 4, 1, 36.01, 120, sense)];
        if (aneLut4R4) [results addObject:run_ane_model_arm("ane_lut4_g64_1L_r4_loop", aneLut4R4, 4, 4, 36.01, 40, sense)];
        if (aneLut2R1) [results addObject:run_ane_model_arm("ane_lut2_g64_1L_r1", aneLut2R1, 2, 1, 18.00, 160, sense)];
        if (aneLut2R4) [results addObject:run_ane_model_arm("ane_lut2_g64_1L_r4_loop", aneLut2R4, 2, 4, 18.00, 60, sense)];

        m1max_sense_destroy(sense);

        NSData *json = [NSJSONSerialization dataWithJSONObject:@{@"arms": results}
                                                       options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                                         error:&err];
        if (json) {
            fwrite(json.bytes, 1, json.length, stdout);
            printf("\n");
        }
    }
    return 0;
}
