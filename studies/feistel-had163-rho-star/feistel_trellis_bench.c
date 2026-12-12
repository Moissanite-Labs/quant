/* SPDX-License-Identifier: Apache-2.0
 * C11 exact verification + LUT-free Feistel Trellis x Had.16.3 micro-kernel.
 * Clean-room C11 reference matching trymirai/uzu (MIT) trellis.h & moe_trellis.h
 * composed with Sloane Hall Class-III Had.16.3.
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint32_t UZU_WEIGHT_BIAS = 54u;
static const uint32_t UZU_BF16_OFFSET = 128u;
static const uint32_t UZU_HASH_MUL = 0xCFCCB83Fu;
static const uint32_t UZU_HASH_MUL_INV = 0x321337BFu;
static const uint32_t UZU_HASH_INC = 0x584B4AA3u;
static const uint32_t UZU_HASH_AVALANCHE = 0x85EBCA6Bu;
static const uint32_t UZU_HASH_AVALANCHE_INV = 0xA5CB9243u;
static const uint32_t UZU_TWO_BIT_MASK = 0x33333333u;
static const uint32_t UZU_NIBBLE_MASK = 0x0F0F0F0Fu;
static const uint32_t UZU_BF16_EVEN_MASK = 0x00FF00FFu;
static const uint32_t UZU_BF16_BIAS_OR = 0x43004300u;

/* Sloane Hall Class-III Had.16.3 row negation masks (bit c == 1 => -1, else +1) */
static const uint16_t HAD163_MASKS[16] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u,
    0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x17E8u, 0x8B74u, 0x639Cu,
    0x2DD2u, 0xC53Au, 0x59A6u, 0xB14Eu
};

static inline uint32_t feistel_fold(uint32_t x) {
    return x ^ (x >> 16u);
}

static inline uint32_t hash_without_final_fold(uint32_t code_state) {
    uint32_t h = code_state * UZU_HASH_MUL + UZU_HASH_INC;
    h ^= h >> 16u;
    return h * UZU_HASH_AVALANCHE;
}

static inline uint32_t full_feistel_hash(uint32_t code_state) {
    return feistel_fold(hash_without_final_fold(code_state));
}

static inline uint32_t full_feistel_hash_inv(uint32_t y) {
    uint32_t h = feistel_fold(y) * UZU_HASH_AVALANCHE_INV;
    h = feistel_fold(h);
    return (h - UZU_HASH_INC) * UZU_HASH_MUL_INV;
}

static inline uint32_t biased_weights_swar(uint32_t hash_bytes) {
    uint32_t nibble_field_sums =
        hash_bytes - 3u * ((hash_bytes >> 2u) & UZU_TWO_BIT_MASK);
    uint32_t byte_field_sums =
        (nibble_field_sums + (nibble_field_sums >> 4u)) & UZU_NIBBLE_MASK;
    uint32_t low_nibble_dither =
        ((hash_bytes & UZU_NIBBLE_MASK) * 3u) & UZU_NIBBLE_MASK;
    return (byte_field_sums << 3u) + low_nibble_dither;
}

static inline uint32_t biased_weight_scalar(uint8_t b) {
    uint32_t s = (uint32_t)(b & 3u) + (uint32_t)((b >> 2u) & 3u) +
                 (uint32_t)((b >> 4u) & 3u) + (uint32_t)((b >> 6u) & 3u);
    uint32_t dither = (3u * (uint32_t)(b & 15u)) & 15u;
    return (s << 3u) + dither;
}

static inline uint32_t insert_bits_hi16(uint32_t base, uint32_t ins) {
    return (base & 0x0000FFFFu) | ((ins & 0x0000FFFFu) << 16u);
}

static inline uint32_t insert_bits_lo16(uint32_t base, uint32_t ins) {
    return (base & 0xFFFF0000u) | (ins & 0x0000FFFFu);
}

static inline uint32_t state_pair_weights(uint32_t s0, uint32_t s1) {
    uint32_t h0 = hash_without_final_fold(s0);
    uint32_t h1 = hash_without_final_fold(s1);
    uint32_t low_halves = insert_bits_hi16(h0, h1);
    uint32_t high_halves = insert_bits_lo16(h1, h0 >> 16u);
    return biased_weights_swar(low_halves ^ high_halves);
}

static inline float bf16_bits_to_f32(uint16_t bf16) {
    uint32_t u = ((uint32_t)bf16) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t trellis_store_permuted(uint32_t lane) {
    return (lane & ~3u) | ((lane & 1u) << 1u) | ((lane >> 1u) & 1u);
}

static inline uint32_t load_u32_le(const uint8_t *p) {
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Exact normalized Had.16.3 row transform: y = (1/4) * Had.16.3 * (diag(signs) * x) per 16-block */
static void had163_transform_f32(const float *x, float *y, size_t k, const float *signs) {
    for (size_t blk = 0; blk < k; blk += 16u) {
        float tmp[16];
        for (size_t c = 0; c < 16u; ++c) {
            tmp[c] = x[blk + c] * signs[blk + c];
        }
        for (size_t r = 0; r < 16u; ++r) {
            uint16_t mask = HAD163_MASKS[r];
            float acc = 0.0f;
            for (size_t c = 0; c < 16u; ++c) {
                float sgn = ((mask >> c) & 1u) ? -1.0f : 1.0f;
                acc += sgn * tmp[c];
            }
            y[blk + r] = acc * 0.25f;
        }
    }
}

/* Exact inverse Had.16.3 unrotation: x = diag(signs) * ((1/4) * Had.16.3^T * y) per 16-block.
 * Had.16.3 is non-symmetric, so exact unrotation uses the transpose Had.16.3^T.
 */
static void had163_transpose_unrot_f32(const float *y, float *x, size_t k, const float *signs) {
    for (size_t blk = 0; blk < k; blk += 16u) {
        for (size_t c = 0; c < 16u; ++c) {
            float acc = 0.0f;
            for (size_t r = 0; r < 16u; ++r) {
                float sgn = ((HAD163_MASKS[r] >> c) & 1u) ? -1.0f : 1.0f;
                acc += sgn * y[blk + r];
            }
            x[blk + c] = acc * 0.25f * signs[blk + c];
        }
    }
}

/* Exact fused FMA over 4 weights packed in one uint32_t (store_permuted order:
 * even bytes -> cols (0, 2), odd bytes -> cols (1, 3)).
 */
static inline float fma4_bf16_shifted(uint32_t wbytes, const float *x_perm, float acc) {
    uint32_t even = (wbytes & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
    uint32_t odd = ((wbytes >> 8u) & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
    float w0 = bf16_bits_to_f32((uint16_t)(even & 0xFFFFu));
    float w2 = bf16_bits_to_f32((uint16_t)(even >> 16u));
    float w1 = bf16_bits_to_f32((uint16_t)(odd & 0xFFFFu));
    float w3 = bf16_bits_to_f32((uint16_t)(odd >> 16u));
    acc += w0 * x_perm[0] + w2 * x_perm[1] + w1 * x_perm[2] + w3 * x_perm[3];
    return acc;
}

static double now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        fprintf(stderr, "clock_gettime failed\n");
        exit(3);
    }
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int run_exact_self_tests(
    int *max_biased_out,
    int *bf16_exact_count_out,
    int *bf16_first_break_out,
    double *dot_max_abs_err_out,
    int *negctrl_bad_had_caught_out,
    int *negctrl_bad_shift_caught_out,
    int *negctrl_bad_const_caught_out
) {
    /* 1. Exhaustive 256-byte biased_weights SWAR vs scalar and range [0, 109] */
    int max_w = -1;
    for (uint32_t b = 0; b < 256u; ++b) {
        uint32_t w_sc = biased_weight_scalar((uint8_t)b);
        uint32_t packed = b | (b << 8u) | (b << 16u) | (b << 24u);
        uint32_t sw = biased_weights_swar(packed);
        for (uint32_t lane = 0; lane < 4u; ++lane) {
            uint32_t wl = (sw >> (lane * 8u)) & 0xFFu;
            if (wl != w_sc) {
                return 1;
            }
        }
        if ((int)w_sc > max_w) {
            max_w = (int)w_sc;
        }
    }
    if (max_w != 109) {
        return 2;
    }
    *max_biased_out = max_w;

    /* 2. Exhaustive 256-byte BF16 | 0x4300 exact domain & boundary test */
    int exact_cnt = 0;
    int first_break = -1;
    for (uint32_t x = 0; x < 256u; ++x) {
        uint16_t bits = (uint16_t)(x | 0x4300u);
        float val = bf16_bits_to_f32(bits);
        double decoded = (double)val - 128.0;
        if (x <= 128u) {
            if (decoded != (double)x) {
                return 3;
            }
            exact_cnt++;
        } else {
            double expected_broken = (double)(2u * x) - 128.0;
            if (decoded != expected_broken || decoded == (double)x) {
                return 4;
            }
            if (first_break < 0) {
                first_break = (int)x;
            }
        }
    }
    if (exact_cnt != 129 || first_break != 129) {
        return 5;
    }
    *bf16_exact_count_out = exact_cnt;
    *bf16_first_break_out = first_break;

    /* 3. Exhaustive 65,536 16-bit states: bijection inverse + lane factorization + BF16 exactness */
    for (uint32_t s = 0; s < 65536u; ++s) {
        uint32_t h = full_feistel_hash(s);
        if (full_feistel_hash_inv(h) != s) {
            return 6;
        }
        uint32_t s_other = (s * 2654435761u + 17u) & 0xFFFFu;
        uint32_t pair_w = state_pair_weights(s, s_other);
        uint32_t expected_b = (full_feistel_hash(s) & 0xFFFFu) |
                              ((full_feistel_hash(s_other) & 0xFFFFu) << 16u);
        if (pair_w != biased_weights_swar(expected_b)) {
            return 7;
        }
        uint32_t even = (pair_w & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
        uint32_t odd = ((pair_w >> 8u) & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
        float e0 = bf16_bits_to_f32((uint16_t)(even & 0xFFFFu)) - 128.0f;
        float e1 = bf16_bits_to_f32((uint16_t)(even >> 16u)) - 128.0f;
        float o0 = bf16_bits_to_f32((uint16_t)(odd & 0xFFFFu)) - 128.0f;
        float o1 = bf16_bits_to_f32((uint16_t)(odd >> 16u)) - 128.0f;
        if (e0 != (float)(pair_w & 0xFFu) ||
            o0 != (float)((pair_w >> 8u) & 0xFFu) ||
            e1 != (float)((pair_w >> 16u) & 0xFFu) ||
            o1 != (float)((pair_w >> 24u) & 0xFFu)) {
            return 8;
        }
    }

    /* 4. Exact Had.16.3 orthogonality & end-to-end BF16 + column_sums dot-product check */
    int had_gram_err = 0;
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            int acc = 0;
            for (int k = 0; k < 16; ++k) {
                int hrk = ((HAD163_MASKS[r] >> k) & 1u) ? -1 : 1;
                int hck = ((HAD163_MASKS[c] >> k) & 1u) ? -1 : 1;
                acc += hrk * hck;
            }
            if (acc != (r == c ? 16 : 0)) {
                had_gram_err++;
            }
        }
    }
    if (had_gram_err != 0) {
        return 9;
    }

    /* Verify had163_transpose_unrot_f32 is the exact inverse of had163_transform_f32 */
    {
        float test_in[16];
        float test_rot[16];
        float test_rec[16];
        float test_sgn[16];
        for (uint32_t j = 0; j < 16u; ++j) {
            test_in[j] = (float)(((int)(j * 5u + 1u) % 9) - 4);
            test_sgn[j] = ((0x7888u >> j) & 1u) ? -1.0f : 1.0f;
        }
        had163_transform_f32(test_in, test_rot, 16u, test_sgn);
        had163_transpose_unrot_f32(test_rot, test_rec, 16u, test_sgn);
        for (uint32_t j = 0; j < 16u; ++j) {
            if (test_rec[j] != test_in[j]) {
                return 12;
            }
        }
    }

    /* Exact integer-activation dot-product identity with | 0x43004300u + 4-phase col sums */
    float x_rot[64];
    float x_perm[64];
    double col_sums[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t j = 0; j < 64u; ++j) {
        int val = ((int)((j * 7u + 3u) % 11u)) - 5;
        x_rot[j] = (float)val;
        col_sums[j & 3u] += (double)val;
    }
    for (uint32_t j = 0; j < 64u; ++j) {
        x_perm[trellis_store_permuted(j)] = x_rot[j];
    }
    double offsets[4] = {-0.75, 0.25, -0.5, 1.0};
    double cb_scale = 0.5;
    double row_scale = 0.25;
    double max_err = 0.0;
    for (uint32_t trial = 0; trial < 32u; ++trial) {
        double ref_dot = 0.0;
        float bf16_acc = 0.0f;
        for (uint32_t g = 0; g < 16u; ++g) {
            uint32_t s0 = ((trial * 131u + g * 17u + 5u) & 0xFFFFu);
            uint32_t s1 = ((trial * 97u + g * 29u + 11u) & 0xFFFFu);
            uint32_t w4 = state_pair_weights(s0, s1);
            bf16_acc = fma4_bf16_shifted(w4, x_perm + g * 4u, bf16_acc);
            for (uint32_t b = 0; b < 4u; ++b) {
                int lvl = (int)((w4 >> (b * 8u)) & 0xFFu) - (int)UZU_WEIGHT_BIAS;
                double w_exact = row_scale * (cb_scale * (double)lvl + offsets[b]);
                ref_dot += w_exact * (double)x_rot[g * 4u + b];
            }
        }
        double corr = 0.0;
        for (uint32_t p = 0; p < 4u; ++p) {
            double bias_p = offsets[p] / cb_scale - (double)UZU_WEIGHT_BIAS - (double)UZU_BF16_OFFSET;
            corr += bias_p * col_sums[p];
        }
        double bf16_dot = row_scale * cb_scale * ((double)bf16_acc + corr);
        double err = fabs(bf16_dot - ref_dot);
        if (err > max_err) {
            max_err = err;
        }
    }
    if (max_err != 0.0) {
        return 10;
    }
    *dot_max_abs_err_out = max_err;

    /* 5. Negative Controls (must ALL fail closed / detect corruption) */
    /* Negative control 1: Wrong Had.16.3 sign at (0,0) breaks H * H^T = 16 I */
    int bad_had_err = 0;
    for (int c = 1; c < 16; ++c) {
        int acc = 0;
        for (int k = 0; k < 16; ++k) {
            int h0k = (k == 0) ? -1 : (((HAD163_MASKS[0] >> k) & 1u) ? -1 : 1);
            int hck = ((HAD163_MASKS[c] >> k) & 1u) ? -1 : 1;
            acc += h0k * hck;
        }
        if (acc != 0) {
            bad_had_err++;
        }
    }
    *negctrl_bad_had_caught_out = (bad_had_err > 0) ? 1 : 0;

    /* Negative control 2: Unaligned lane shift (>> 7 instead of >> 8) breaks BF16 exactness */
    int bad_shift_mismatches = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        uint32_t w4 = state_pair_weights(s, s + 1u);
        uint32_t bad_odd = ((w4 >> 7u) & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
        float got = bf16_bits_to_f32((uint16_t)(bad_odd & 0xFFFFu)) - 128.0f;
        float want = (float)((w4 >> 8u) & 0xFFu);
        if (got != want) {
            bad_shift_mismatches++;
        }
    }
    *negctrl_bad_shift_caught_out = (bad_shift_mismatches > 0) ? 1 : 0;

    /* Negative control 3: Corrupted even Feistel constant (0xCFCCB83Eu) causes collision h(0) == h(0x80000000) */
    uint32_t bad_mul = UZU_HASH_MUL & ~1u;
    uint32_t c0 = 0u * bad_mul + UZU_HASH_INC;
    uint32_t c1 = 0x80000000u * bad_mul + UZU_HASH_INC;
    *negctrl_bad_const_caught_out = (c0 == c1) ? 1 : 0;

    if (!(*negctrl_bad_had_caught_out) || !(*negctrl_bad_shift_caught_out) || !(*negctrl_bad_const_caught_out)) {
        return 11;
    }
    return 0;
}

/* Throughput micro-benchmark: M=1024, K=512 (T=4, 2.0 bpw), comparing:
 *  - LUT-based decode GEMV (65536-entry 2-float LUT, cache-resident pressure)
 *  - Arm B: Pure MiraiS LUT-free Feistel + | 0x43004300u BF16 GEMV
 *  - Arm D: Had.16.3 activation rotation + MiraiS LUT-free Feistel + | 0x43004300u BF16 GEMV
 *  - Explicit per-row Had.16.3 weight unrotation (worst-case offline dequant)
 */
static void run_throughput_bench(
    double *lut_ns_w,
    double *arm_b_ns_w,
    double *arm_b_min_w,
    double *arm_b_max_w,
    double *arm_b_iqr_w,
    double *arm_d_gemv_ns_w,
    double *arm_d_min_w,
    double *arm_d_max_w,
    double *arm_d_iqr_w,
    double *arm_d_unrot_ns_w,
    double *overhead_ratio_out,
    double *bench_b_vs_lut_max_err_out,
    double *checksum_out
) {
    const size_t M = 1024u;
    const size_t K = 512u;
    const size_t states_per_row = K / 2u; /* 256 states */
    const size_t T = 4u;
    const size_t row_bits = 16u + (states_per_row - 1u) * T; /* 1036 bits */
    const size_t row_bytes = ((row_bits + 7u) / 8u + 3u) & ~((size_t)3u); /* 4-byte padded: 132 bytes */
    const int REPS = 40;
    const int TRIALS = 5;

    uint8_t *codes = (uint8_t *)calloc(M * row_bytes + 8u, 1u);
    float *x_in = (float *)malloc(K * sizeof(float));
    float *x_rot = (float *)malloc(K * sizeof(float));
    float *x_perm = (float *)malloc(K * sizeof(float));
    float *signs_vec = (float *)malloc(K * sizeof(float));
    float *row_scales = (float *)malloc(M * sizeof(float));
    float *out_b = (float *)malloc(M * sizeof(float));
    float *out_d = (float *)malloc(M * sizeof(float));
    float *out_lut = (float *)malloc(M * sizeof(float));
    float *lut_w = (float *)malloc(65536u * 2u * sizeof(float));

    if (!codes || !x_in || !x_rot || !x_perm || !signs_vec || !row_scales ||
        !out_b || !out_d || !out_lut || !lut_w) {
        free(lut_w);
        free(out_lut);
        free(out_d);
        free(out_b);
        free(row_scales);
        free(signs_vec);
        free(x_perm);
        free(x_rot);
        free(x_in);
        free(codes);
        fprintf(stderr, "alloc failed\n");
        exit(2);
    }

    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < M * row_bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        codes[i] = (uint8_t)(rng >> 24u);
    }
    for (size_t j = 0; j < K; ++j) {
        rng = rng * 1664525u + 1013904223u;
        x_in[j] = ((float)((int32_t)(rng >> 16u) - 32768)) * (1.0f / 32768.0f);
        /* Zero-extra-bit D1_no_diag / D0 uses pure deterministic +-1 signs (0 diag_d floats stored). */
        signs_vec[j] = (rng & 1u) ? -1.0f : 1.0f;
    }
    for (size_t r = 0; r < M; ++r) {
        row_scales[r] = 0.01f + 0.0001f * (float)(r & 31u);
    }
    for (uint32_t s = 0; s < 65536u; ++s) {
        uint32_t w4 = state_pair_weights(s, 0u);
        lut_w[2u * s] = (float)(w4 & 0xFFu) - (float)UZU_WEIGHT_BIAS;
        lut_w[2u * s + 1u] = (float)((w4 >> 8u) & 0xFFu) - (float)UZU_WEIGHT_BIAS;
    }

    /* Warmup */
    for (size_t j = 0; j < K; ++j) {
        x_perm[trellis_store_permuted((uint32_t)j)] = x_in[j];
    }

    volatile double sink = 0.0;
    double lut_trials[5], b_trials[5], d_trials[5];
    double total_w = (double)M * (double)K * (double)REPS;

    /* Interleaved trials to eliminate thermal/frequency drift between Arm B and Arm D */
    for (int tr = 0; tr < TRIALS; ++tr) {
        double t0 = now_ns();
        for (int rep = 0; rep < REPS; ++rep) {
            for (size_t r = 0; r < M; ++r) {
                const uint8_t *row = codes + r * row_bytes;
                float acc = 0.0f;
                for (size_t g = 0; g < K / 16u; ++g) {
                    size_t byte_off = ((states_per_row - g * 8u - 8u) * T) >> 3u;
                    uint32_t w0 = load_u32_le(row + byte_off);
                    uint32_t w1 = load_u32_le(row + byte_off + 4u);
                    uint32_t st[8];
                    st[0] = ((w0 >> 28u) | (w1 << 4u)) & 0xFFFFu;
                    st[1] = ((w0 >> 24u) | (w1 << 8u)) & 0xFFFFu;
                    st[2] = ((w0 >> 20u) | (w1 << 12u)) & 0xFFFFu;
                    st[3] = (w0 >> 16u) & 0xFFFFu;
                    st[4] = (w0 >> 12u) & 0xFFFFu;
                    st[5] = (w0 >> 8u) & 0xFFFFu;
                    st[6] = (w0 >> 4u) & 0xFFFFu;
                    st[7] = w0 & 0xFFFFu;
                    const float *xg = x_in + g * 16u;
                    for (size_t i = 0; i < 8u; ++i) {
                        acc += lut_w[2u * st[i]] * xg[2u * i] +
                               lut_w[2u * st[i] + 1u] * xg[2u * i + 1u];
                    }
                }
                out_lut[r] = acc * row_scales[r];
            }
            sink += out_lut[(size_t)(rep + tr) & 1023u];
        }
        double t1 = now_ns();
        lut_trials[tr] = (t1 - t0) / total_w;

        double t2 = now_ns();
        for (int rep = 0; rep < REPS; ++rep) {
            float col_sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (size_t j = 0; j < K; ++j) {
                x_perm[trellis_store_permuted((uint32_t)j)] = x_in[j];
                col_sums[j & 3u] += x_in[j];
            }
            float corr = -182.0f * (col_sums[0] + col_sums[1] + col_sums[2] + col_sums[3]);
            for (size_t r = 0; r < M; ++r) {
                const uint8_t *row = codes + r * row_bytes;
                float acc = 0.0f;
                for (size_t g = 0; g < K / 16u; ++g) {
                    size_t byte_off = ((states_per_row - g * 8u - 8u) * T) >> 3u;
                    uint32_t w0 = load_u32_le(row + byte_off);
                    uint32_t w1 = load_u32_le(row + byte_off + 4u);
                    uint32_t st0 = ((w0 >> 28u) | (w1 << 4u)) & 0xFFFFu;
                    uint32_t st1 = ((w0 >> 24u) | (w1 << 8u)) & 0xFFFFu;
                    uint32_t st2 = ((w0 >> 20u) | (w1 << 12u)) & 0xFFFFu;
                    uint32_t st3 = (w0 >> 16u) & 0xFFFFu;
                    uint32_t st4 = (w0 >> 12u) & 0xFFFFu;
                    uint32_t st5 = (w0 >> 8u) & 0xFFFFu;
                    uint32_t st6 = (w0 >> 4u) & 0xFFFFu;
                    uint32_t st7 = w0 & 0xFFFFu;
                    const float *xp = x_perm + g * 16u;
                    acc = fma4_bf16_shifted(state_pair_weights(st0, st1), xp + 0u, acc);
                    acc = fma4_bf16_shifted(state_pair_weights(st2, st3), xp + 4u, acc);
                    acc = fma4_bf16_shifted(state_pair_weights(st4, st5), xp + 8u, acc);
                    acc = fma4_bf16_shifted(state_pair_weights(st6, st7), xp + 12u, acc);
                }
                out_b[r] = (acc + corr) * row_scales[r];
            }
            sink += out_b[(size_t)(rep + tr) & 1023u];
        }
        double t3 = now_ns();
        b_trials[tr] = (t3 - t2) / total_w;

        double t4 = now_ns();
        for (int rep = 0; rep < REPS; ++rep) {
            had163_transform_f32(x_in, x_rot, K, signs_vec);
            float col_sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (size_t j = 0; j < K; ++j) {
                x_perm[trellis_store_permuted((uint32_t)j)] = x_rot[j];
                col_sums[j & 3u] += x_rot[j];
            }
            float corr = -182.0f * (col_sums[0] + col_sums[1] + col_sums[2] + col_sums[3]);
            for (size_t r = 0; r < M; ++r) {
                const uint8_t *row = codes + r * row_bytes;
                float acc = 0.0f;
                for (size_t g = 0; g < K / 16u; ++g) {
                    size_t byte_off = ((states_per_row - g * 8u - 8u) * T) >> 3u;
                    uint32_t w0 = load_u32_le(row + byte_off);
                    uint32_t w1 = load_u32_le(row + byte_off + 4u);
                    uint32_t st0 = ((w0 >> 28u) | (w1 << 4u)) & 0xFFFFu;
                    uint32_t st1 = ((w0 >> 24u) | (w1 << 8u)) & 0xFFFFu;
                    uint32_t st2 = ((w0 >> 20u) | (w1 << 12u)) & 0xFFFFu;
                    uint32_t st3 = (w0 >> 16u) & 0xFFFFu;
                    uint32_t st4 = (w0 >> 12u) & 0xFFFFu;
                    uint32_t st5 = (w0 >> 8u) & 0xFFFFu;
                    uint32_t st6 = (w0 >> 4u) & 0xFFFFu;
                    uint32_t st7 = w0 & 0xFFFFu;
                    const float *xp = x_perm + g * 16u;
                    acc = fma4_bf16_shifted(state_pair_weights(st0, st1), xp + 0u, acc);
                    acc = fma4_bf16_shifted(state_pair_weights(st2, st3), xp + 4u, acc);
                    acc = fma4_bf16_shifted(state_pair_weights(st4, st5), xp + 8u, acc);
                    acc = fma4_bf16_shifted(state_pair_weights(st6, st7), xp + 12u, acc);
                }
                out_d[r] = (acc + corr) * row_scales[r];
            }
            sink += out_d[(size_t)(rep + tr) & 1023u];
        }
        double t5 = now_ns();
        d_trials[tr] = (t5 - t4) / total_w;
    }

    /* Fail-closed numeric parity check: benchmark Arm B (Feistel BF16) vs 64K LUT across all M rows */
    double max_bench_diff = 0.0;
    for (size_t r = 0; r < M; ++r) {
        double d = fabs((double)out_b[r] - (double)out_lut[r]);
        if (d > max_bench_diff) {
            max_bench_diff = d;
        }
    }
    if (max_bench_diff > 1e-2) {
        fprintf(stderr, "benchmark Arm B vs LUT mismatch: max_abs_err=%.9f\n", max_bench_diff);
        free(lut_w);
        free(out_lut);
        free(out_d);
        free(out_b);
        free(row_scales);
        free(signs_vec);
        free(x_perm);
        free(x_rot);
        free(x_in);
        free(codes);
        exit(4);
    }

    /* Simple insertion sort for median & spread of 5 trials */
    for (int i = 1; i < TRIALS; ++i) {
        double vl = lut_trials[i], vb = b_trials[i], vd = d_trials[i];
        int j = i - 1;
        while (j >= 0 && lut_trials[j] > vl) { lut_trials[j + 1] = lut_trials[j]; --j; }
        lut_trials[j + 1] = vl;
        j = i - 1;
        while (j >= 0 && b_trials[j] > vb) { b_trials[j + 1] = b_trials[j]; --j; }
        b_trials[j + 1] = vb;
        j = i - 1;
        while (j >= 0 && d_trials[j] > vd) { d_trials[j + 1] = d_trials[j]; --j; }
        d_trials[j + 1] = vd;
    }

    /* Explicit per-row dequant + exact Had.16.3^T unrotation (offline/unamortized worst case) */
    float *tmp_row = (float *)malloc(K * sizeof(float));
    float *unrot_row = (float *)malloc(K * sizeof(float));
    if (!tmp_row || !unrot_row) {
        free(unrot_row);
        free(tmp_row);
        free(lut_w);
        free(out_lut);
        free(out_d);
        free(out_b);
        free(row_scales);
        free(signs_vec);
        free(x_perm);
        free(x_rot);
        free(x_in);
        free(codes);
        fprintf(stderr, "alloc failed\n");
        exit(2);
    }
    double t6 = now_ns();
    for (int rep = 0; rep < 5; ++rep) {
        for (size_t r = 0; r < M; ++r) {
            const uint8_t *row = codes + r * row_bytes;
            for (size_t g = 0; g < K / 16u; ++g) {
                size_t byte_off = ((states_per_row - g * 8u - 8u) * T) >> 3u;
                uint32_t w0 = load_u32_le(row + byte_off);
                uint32_t w1 = load_u32_le(row + byte_off + 4u);
                uint32_t st[8];
                st[0] = ((w0 >> 28u) | (w1 << 4u)) & 0xFFFFu;
                st[1] = ((w0 >> 24u) | (w1 << 8u)) & 0xFFFFu;
                st[2] = ((w0 >> 20u) | (w1 << 12u)) & 0xFFFFu;
                st[3] = (w0 >> 16u) & 0xFFFFu;
                st[4] = (w0 >> 12u) & 0xFFFFu;
                st[5] = (w0 >> 8u) & 0xFFFFu;
                st[6] = (w0 >> 4u) & 0xFFFFu;
                st[7] = w0 & 0xFFFFu;
                for (size_t p = 0; p < 4u; ++p) {
                    uint32_t wb = state_pair_weights(st[2u * p], st[2u * p + 1u]);
                    uint32_t ev = (wb & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
                    uint32_t od = ((wb >> 8u) & UZU_BF16_EVEN_MASK) | UZU_BF16_BIAS_OR;
                    tmp_row[g * 16u + p * 4u + 0u] = bf16_bits_to_f32((uint16_t)(ev & 0xFFFFu)) - 182.0f;
                    tmp_row[g * 16u + p * 4u + 1u] = bf16_bits_to_f32((uint16_t)(od & 0xFFFFu)) - 182.0f;
                    tmp_row[g * 16u + p * 4u + 2u] = bf16_bits_to_f32((uint16_t)(ev >> 16u)) - 182.0f;
                    tmp_row[g * 16u + p * 4u + 3u] = bf16_bits_to_f32((uint16_t)(od >> 16u)) - 182.0f;
                }
            }
            had163_transpose_unrot_f32(tmp_row, unrot_row, K, signs_vec);
            sink += unrot_row[r & 511u];
        }
    }
    double t7 = now_ns();

    *lut_ns_w = lut_trials[TRIALS / 2];
    *arm_b_ns_w = b_trials[TRIALS / 2];
    *arm_b_min_w = b_trials[0];
    *arm_b_max_w = b_trials[TRIALS - 1];
    *arm_b_iqr_w = b_trials[3] - b_trials[1];
    *arm_d_gemv_ns_w = d_trials[TRIALS / 2];
    *arm_d_min_w = d_trials[0];
    *arm_d_max_w = d_trials[TRIALS - 1];
    *arm_d_iqr_w = d_trials[3] - d_trials[1];
    *arm_d_unrot_ns_w = (t7 - t6) / ((double)M * (double)K * 5.0);
    *overhead_ratio_out = (*arm_d_gemv_ns_w) / (*arm_b_ns_w);
    *bench_b_vs_lut_max_err_out = max_bench_diff;
    *checksum_out = (double)sink;

    free(tmp_row);
    free(unrot_row);
    free(lut_w);
    free(out_lut);
    free(out_d);
    free(out_b);
    free(row_scales);
    free(signs_vec);
    free(x_perm);
    free(x_rot);
    free(x_in);
    free(codes);
}

int main(void) {
    int max_biased = 0;
    int bf16_exact_cnt = 0;
    int bf16_first_break = 0;
    double dot_max_err = -1.0;
    int neg_had = 0, neg_shift = 0, neg_const = 0;

    int rc = run_exact_self_tests(
        &max_biased, &bf16_exact_cnt, &bf16_first_break,
        &dot_max_err, &neg_had, &neg_shift, &neg_const
    );
    if (rc != 0) {
        fprintf(stderr, "self_test failed with code %d\n", rc);
        return rc;
    }

    double lut_ns = 0.0, arm_b_ns = 0.0, arm_b_min = 0.0, arm_b_max = 0.0, arm_b_iqr = 0.0;
    double arm_d_gemv_ns = 0.0, arm_d_min = 0.0, arm_d_max = 0.0, arm_d_iqr = 0.0;
    double arm_d_unrot_ns = 0.0, overhead_ratio = 0.0, bench_diff = 0.0, checksum = 0.0;
    run_throughput_bench(
        &lut_ns, &arm_b_ns, &arm_b_min, &arm_b_max, &arm_b_iqr,
        &arm_d_gemv_ns, &arm_d_min, &arm_d_max, &arm_d_iqr,
        &arm_d_unrot_ns, &overhead_ratio, &bench_diff, &checksum
    );

    printf("{\n");
    printf("  \"self_tests_passed\": true,\n");
    printf("  \"biased_weights_exact_max\": %d,\n", max_biased);
    printf("  \"bf16_or_4300_exact_domain_count\": %d,\n", bf16_exact_cnt);
    printf("  \"bf16_or_4300_first_break\": %d,\n", bf16_first_break);
    printf("  \"bf16_colsum_dot_max_abs_err\": %.12f,\n", dot_max_err);
    printf("  \"bench_arm_b_vs_lut_max_abs_err\": %.9f,\n", bench_diff);
    printf("  \"negctrl_wrong_had163_sign_caught\": %s,\n", neg_had ? "true" : "false");
    printf("  \"negctrl_unaligned_lane_shift_caught\": %s,\n", neg_shift ? "true" : "false");
    printf("  \"negctrl_corrupted_even_feistel_const_caught\": %s,\n", neg_const ? "true" : "false");
    printf("  \"gemv_shape\": [1024, 512],\n");
    printf("  \"lut_65536_gemv_ns_per_weight\": %.4f,\n", lut_ns);
    printf("  \"arm_b_feistel_bf16_gemv_ns_per_weight\": %.4f,\n", arm_b_ns);
    printf("  \"arm_b_trial_min_max_iqr_ns_per_weight\": [%.4f, %.4f, %.4f],\n", arm_b_min, arm_b_max, arm_b_iqr);
    printf("  \"arm_d_had163_feistel_bf16_gemv_ns_per_weight\": %.4f,\n", arm_d_gemv_ns);
    printf("  \"arm_d_trial_min_max_iqr_ns_per_weight\": [%.4f, %.4f, %.4f],\n", arm_d_min, arm_d_max, arm_d_iqr);
    printf("  \"arm_d_explicit_per_row_unrot_ns_per_weight\": %.4f,\n", arm_d_unrot_ns);
    printf("  \"arm_d_vs_arm_b_gemv_overhead_ratio\": %.6f,\n", overhead_ratio);
    printf("  \"lut_free_speedup_vs_64k_lut\": %.4f,\n", lut_ns / arm_b_ns);
    printf("  \"sink_checksum\": %.6f\n", checksum);
    printf("}\n");
    return 0;
}
