/*
 * Exact ISO C11 implementation of NVFP4 micro-block quantization arms:
 *   - plain_nvfp4 (static max=6, E4M3 max=448, 4.5000 bpw)
 *   - fouroversix_4_6 (mit-han-lab/fouroversix arXiv:2512.02010 MSE adaptive 4/6,
 *     E4M3 max=256 with 1.5x expansion embedded in scale, 4.5000 bpw)
 *   - fwht16_uncentered (iso-4.5000 bpw uncentered FWHT-16 + NVFP4)
 *   - braid_fwht16_unc_x_4_6 (iso-4.5000 bpw uncentered FWHT-16 + adaptive 4/6)
 *   - mcfwht16_nvfp4 (mean-centered FWHT-16 + NVFP4)
 *   - adaptive_crest_mcfwht16 (division-free 1-bit crest-gated MC-FWHT-16 + NVFP4)
 *   - braid_mcfwht16_x_4_6 (MC-FWHT-16 + adaptive 4/6)
 *   - braid_adaptive_crest_x_4_6 (1-bit division-free crest gate + embedded 4/6)
 *   - braid_adaptive_crest_x_4_6_fp16mu (same with IEEE-754 binary16 block mean)
 *   - braid_joint_1bit_mse_x_4_6 (1-bit joint MSE selector over {raw, mcfwht} x {4, 6})
 *   - random_null_1bit (3-seed matched-rate randomized bypass null)
 *
 * Strictly deterministic IEEE-754 binary32 math (-fno-fast-math -ffp-contract=off),
 * <16 MiB peak RSS, 0 external dependencies beyond C11 + libm.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK_SIZE 16
#define VEC_BLOCKS 16
#define VEC_DIM (BLOCK_SIZE * VEC_BLOCKS) /* 256 */
#define N_CLASSES 16
#define N_BLOCKS_REGIME 65536
#define N_VECS_REGIME (N_BLOCKS_REGIME / VEC_BLOCKS) /* 4096 */
#define N_BOOT 10000

/* ============================================================================
 * Deterministic SplitMix64 PRNG
 * ============================================================================ */
typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double sm64_uniform01(SplitMix64 *rng) {
    return ((double)(sm64_next(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double sm64_normal(SplitMix64 *rng) {
    double u1 = sm64_uniform01(rng);
    double u2 = sm64_uniform01(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static double sm64_exp(SplitMix64 *rng, double scale) {
    double u = sm64_uniform01(rng);
    return -scale * log(u);
}

/* ============================================================================
 * Bit-Exact E2M1 (NVFP4), UE4M3 (FP8 E4M3FN positive), and Binary16 (FP16)
 * ============================================================================ */
static uint8_t sw_float_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax <= 0.25f) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return (uint8_t)(sign | mag);
}

static float sw_e2m1_nibble_to_float(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static uint8_t sw_float_to_ue4m3(float x) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x >= 448.0f) {
        return 0x7Eu;
    }
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t frac_f32 = bits & 0x7FFFFFu;
    int exp_e4 = exp_f32 + 7;
    if (exp_e4 <= 0) {
        /* Exact round-to-nearest-even to units of 2^-9 */
        double scaled = (double)x * 512.0;
        double fl = floor(scaled);
        double frac = scaled - fl;
        int q = (int)fl;
        if (frac > 0.5 || (frac == 0.5 && (q & 1))) {
            q += 1;
        }
        if (q <= 0) {
            return 0u;
        }
        if (q >= 8) {
            return 0x08u;
        }
        return (uint8_t)q;
    }
    uint32_t mant = frac_f32 >> 20;
    uint32_t rem = frac_f32 & 0xFFFFFu;
    uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            exp_e4 += 1;
        }
    }
    if (exp_e4 > 15 || (exp_e4 == 15 && mant >= 7u)) {
        return 0x7Eu;
    }
    return (uint8_t)((exp_e4 << 3) | (mant & 7u));
}

static float sw_ue4m3_to_float(uint8_t code) {
    uint8_t c = code & 0x7Fu;
    if (c == 0u) {
        return 0.0f;
    }
    if (c == 0x7Fu) {
        return 448.0f;
    }
    int exp_e4 = (int)(c >> 3);
    int mant = (int)(c & 7u);
    if (exp_e4 == 0) {
        return ldexpf((float)mant, -9);
    }
    return ldexpf((float)(8 + mant), exp_e4 - 10);
}

/* Exact IEEE-754 binary16 round-to-nearest-even (for realistic 1.0 bpw block mean) */
static uint16_t sw_float_to_fp16(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t frac_f32 = bits & 0x7FFFFFu;
    if (exp_f32 == 128) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    int exp_h = exp_f32 + 15;
    if (exp_h >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (exp_h <= 0) {
        if (exp_h < -10) {
            return sign;
        }
        uint32_t sig = (0x800000u | frac_f32);
        int shift = 14 - exp_h; /* 14..24 */
        uint32_t mant = sig >> shift;
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = sig & rem_mask;
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (mant & 1u))) {
            mant += 1u;
        }
        return (uint16_t)(sign | (uint16_t)mant);
    }
    uint32_t mant = frac_f32 >> 13;
    uint32_t rem = frac_f32 & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 1024u) {
            mant = 0u;
            exp_h += 1;
            if (exp_h >= 31) {
                return (uint16_t)(sign | 0x7BFFu);
            }
        }
    }
    return (uint16_t)(sign | ((uint16_t)exp_h << 10) | (uint16_t)mant);
}

static float sw_fp16_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    int exp_h = (int)((h >> 10) & 0x1Fu);
    int mant = (int)(h & 0x3FFu);
    float val = 0.0f;
    if (exp_h == 0) {
        val = ldexpf((float)mant, -24);
    } else if (exp_h == 31) {
        val = 65504.0f;
    } else {
        val = ldexpf((float)(1024 + mant), exp_h - 25);
    }
    return sign ? -val : val;
}

/* ============================================================================
 * Normalized FWHT-16 (H_16 / 4, exact involution H^2 = I) & Dual Dyadic Gate
 * ============================================================================ */
static void fwht16_inplace(float v[BLOCK_SIZE]) {
    for (int step = 1; step < BLOCK_SIZE; step <<= 1) {
        for (int i = 0; i < BLOCK_SIZE; i += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                float a = v[i + j];
                float b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        v[i] *= 0.25f;
    }
}

static int crest_gate_bypass(const float x[BLOCK_SIZE], float *mu_out) {
    float sum = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        sum += x[i];
    }
    float mu = sum * 0.0625f;
    *mu_out = mu;
    float c_amax = 0.0f;
    float c_ss = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        float c = x[i] - mu;
        float ac = fabsf(c);
        if (ac > c_amax) {
            c_amax = ac;
        }
        c_ss += c * c;
    }
    return (2.0f * c_amax * c_amax > c_ss) && (48.0f * mu * mu < c_ss);
}

/* ============================================================================
 * Block Quantization Primitives (Exact static_6 and fouroversix MSE 4/6)
 * ============================================================================ */
static void quant_dequant_block_static6(
    const float src[BLOCK_SIZE],
    float global_scale,
    uint8_t nib_out[BLOCK_SIZE],
    uint8_t *sc_out,
    float dq_out[BLOCK_SIZE]
) {
    float amax = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) {
            amax = a;
        }
    }
    float inv_g6 = (global_scale > 0.0f) ? (1.0f / (6.0f * global_scale)) : 0.0f;
    uint8_t sc_u8 = sw_float_to_ue4m3(amax * inv_g6);
    float sc = sw_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    *sc_out = sc_u8;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        uint8_t nib = sw_float_to_e2m1_nibble(src[i] * inv_sc);
        nib_out[i] = nib;
        dq_out[i] = sw_e2m1_nibble_to_float(nib) * sc;
    }
}

/* Exact mit-han-lab/fouroversix (arXiv:2512.02010) MSE 4/6 selection:
 *   global_scale_46 = x_amax / (6 * 256)
 *   cand_6: s_6 = ue4m3(amax_b / (6 * global_scale_46))
 *   cand_4: s_4 = ue4m3((amax_b / (6 * global_scale_46)) * 1.5)
 *   select 4 iff MSE(dq_4, src) < MSE(dq_6, src).
 * Returns 1 if 4 selected, 0 if 6 selected.
 */
static int quant_dequant_block_46(
    const float src[BLOCK_SIZE],
    float global_scale_46,
    uint8_t nib_out[BLOCK_SIZE],
    uint8_t *sc_out,
    float dq_out[BLOCK_SIZE],
    float *best_sse_out
) {
    float amax = 0.0f;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) {
            amax = a;
        }
    }
    float inv_g6 = (global_scale_46 > 0.0f) ? (1.0f / (6.0f * global_scale_46)) : 0.0f;
    float raw_s6 = amax * inv_g6;
    float raw_s4 = raw_s6 * 1.5f;

    uint8_t sc6_u8 = sw_float_to_ue4m3(raw_s6);
    uint8_t sc4_u8 = sw_float_to_ue4m3(raw_s4);

    float sc6 = sw_ue4m3_to_float(sc6_u8) * global_scale_46;
    float sc4 = sw_ue4m3_to_float(sc4_u8) * global_scale_46;
    float inv_sc6 = (sc6 > 0.0f) ? (1.0f / sc6) : 0.0f;
    float inv_sc4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;

    uint8_t nib6[BLOCK_SIZE], nib4[BLOCK_SIZE];
    float dq6[BLOCK_SIZE], dq4[BLOCK_SIZE];
    float sse6 = 0.0f, sse4 = 0.0f;

    for (int i = 0; i < BLOCK_SIZE; ++i) {
        nib6[i] = sw_float_to_e2m1_nibble(src[i] * inv_sc6);
        dq6[i] = sw_e2m1_nibble_to_float(nib6[i]) * sc6;
        float d6 = dq6[i] - src[i];
        sse6 += d6 * d6;

        nib4[i] = sw_float_to_e2m1_nibble(src[i] * inv_sc4);
        dq4[i] = sw_e2m1_nibble_to_float(nib4[i]) * sc4;
        float d4 = dq4[i] - src[i];
        sse4 += d4 * d4;
    }

    if (sse4 < sse6) {
        memcpy(nib_out, nib4, BLOCK_SIZE);
        memcpy(dq_out, dq4, sizeof(dq4));
        *sc_out = sc4_u8;
        if (best_sse_out) {
            *best_sse_out = sse4;
        }
        return 1;
    }
    memcpy(nib_out, nib6, BLOCK_SIZE);
    memcpy(dq_out, dq6, sizeof(dq6));
    *sc_out = sc6_u8;
    if (best_sse_out) {
        *best_sse_out = sse6;
    }
    return 0;
}

/* ============================================================================
 * Arm Definitions
 * ============================================================================ */
enum {
    ARM_PLAIN_NVFP4 = 0,
    ARM_FOUROVERSIX_4_6 = 1,
    ARM_FWHT16_UNC = 2,
    ARM_BRAID_FWHT16_UNC_4_6 = 3,
    ARM_MCFWHT16_NVFP4 = 4,
    ARM_ADAPTIVE_CREST_MCFWHT16 = 5,
    ARM_EXACT_1BIT_LOSS_MCFWHT16 = 6,
    ARM_BRAID_MCFWHT16_4_6 = 7,
    ARM_BRAID_CREST_4_6 = 8,
    ARM_BRAID_CREST_4_6_FP16MU = 9,
    ARM_BRAID_JOINT_1BIT_MSE_4_6 = 10,
    ARM_RANDOM_NULL_S0 = 11,
    ARM_RANDOM_NULL_S1 = 12,
    ARM_RANDOM_NULL_S2 = 13,
    ARM_COUNT = 14
};

static const char *ARM_NAMES[ARM_COUNT] = {
    "plain_nvfp4",
    "fouroversix_4_6",
    "fwht16_uncentered",
    "braid_fwht16_unc_x_4_6",
    "mcfwht16_nvfp4",
    "adaptive_crest_mcfwht16",
    "exact_1bit_loss_mcfwht16",
    "braid_mcfwht16_x_4_6",
    "braid_adaptive_crest_x_4_6",
    "braid_adaptive_crest_x_4_6_fp16mu",
    "braid_joint_1bit_mse_x_4_6",
    "random_null_1bit_s0",
    "random_null_1bit_s1",
    "random_null_1bit_s2"
};

/* Effective bits per element (honest accounting including E4M3 scale, metadata bit, and block mean) */
static const double ARM_BPW[ARM_COUNT] = {
    4.5000, /* plain_nvfp4: 4 + 8/16 */
    4.5000, /* fouroversix_4_6: 4 + 8/16 (4/6 embedded in E4M3 scale, E4M3_MAX=256) */
    4.5000, /* fwht16_uncentered: 4 + 8/16 */
    4.5000, /* braid_fwht16_unc_x_4_6: 4 + 8/16 */
    6.5000, /* mcfwht16_nvfp4: 4 + 8/16 + 32/16 FP32 mu (5.5000 with FP16 mu) */
    6.5625, /* adaptive_crest_mcfwht16: +1/16 bypass bit (5.5625 with FP16 mu) */
    6.5625, /* exact_1bit_loss_mcfwht16: +1/16 exact sign(L1-L0) bit, static_6 (5.5625 with FP16 mu) */
    6.5000, /* braid_mcfwht16_x_4_6: 4 + 8/16 + 32/16 FP32 mu (5.5000 with FP16 mu) */
    6.5625, /* braid_adaptive_crest_x_4_6: +1/16 bypass bit, 4/6 embedded (5.5625 with FP16 mu) */
    5.5625, /* braid_adaptive_crest_x_4_6_fp16mu: 4 + 8/16 + 16/16 FP16 mu + 1/16 bit */
    6.5625, /* braid_joint_1bit_mse_x_4_6: +1/16 joint exact sign(L1-L0) bit, 4/6 embedded (5.5625 with FP16 mu) */
    6.5625, /* random_null_1bit_s0 */
    6.5625, /* random_null_1bit_s1 */
    6.5625  /* random_null_1bit_s2 */
};

/* Quantize & dequantize an entire tensor of n_blocks blocks for one arm.
 * Also optionally records per-block scale, nibbles, bypass bit, and select_4 bit.
 */
typedef struct {
    double frac_bypass;
    double frac_select_4;
    double frac_raw_4;
    double frac_raw_6;
    double frac_mc_4;
    double frac_mc_6;
} ArmDiagnostics;

static void run_arm_tensor(
    int arm,
    const float *x_all,
    int n_blocks,
    const uint8_t *ext_bypass,
    float *dq_all,
    uint8_t *nib_all,
    uint8_t *sc_all,
    uint8_t *byp_all,
    uint8_t *sel4_all,
    ArmDiagnostics *diag
) {
    /* Pass 1: compute global tensor amax over the domain being quantized */
    float global_amax = 0.0f;
    float global_amax_raw = 0.0f;
    float global_amax_mc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const float *xb = x_all + (size_t)b * BLOCK_SIZE;
        if (arm == ARM_PLAIN_NVFP4 || arm == ARM_FOUROVERSIX_4_6) {
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                float a = fabsf(xb[i]);
                if (a > global_amax) global_amax = a;
            }
        } else if (arm == ARM_FWHT16_UNC || arm == ARM_BRAID_FWHT16_UNC_4_6) {
            float h[BLOCK_SIZE];
            memcpy(h, xb, sizeof(h));
            fwht16_inplace(h);
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                float a = fabsf(h[i]);
                if (a > global_amax) global_amax = a;
            }
        } else if (arm == ARM_MCFWHT16_NVFP4 || arm == ARM_BRAID_MCFWHT16_4_6) {
            float mu = 0.0f;
            float h[BLOCK_SIZE];
            for (int i = 0; i < BLOCK_SIZE; ++i) mu += xb[i];
            mu *= 0.0625f;
            for (int i = 0; i < BLOCK_SIZE; ++i) h[i] = xb[i] - mu;
            fwht16_inplace(h);
            h[0] = 0.0f;
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                float a = fabsf(h[i]);
                if (a > global_amax) global_amax = a;
            }
        } else if (arm == ARM_ADAPTIVE_CREST_MCFWHT16 ||
                   arm == ARM_BRAID_CREST_4_6 ||
                   arm == ARM_BRAID_CREST_4_6_FP16MU ||
                   arm == ARM_RANDOM_NULL_S0 ||
                   arm == ARM_RANDOM_NULL_S1 ||
                   arm == ARM_RANDOM_NULL_S2) {
            float mu = 0.0f;
            int bypass = 0;
            if (arm >= ARM_RANDOM_NULL_S0) {
                bypass = ext_bypass ? (int)ext_bypass[b] : 0;
                for (int i = 0; i < BLOCK_SIZE; ++i) mu += xb[i];
                mu *= 0.0625f;
            } else {
                bypass = crest_gate_bypass(xb, &mu);
            }
            if (bypass) {
                for (int i = 0; i < BLOCK_SIZE; ++i) {
                    float a = fabsf(xb[i]);
                    if (a > global_amax) global_amax = a;
                }
            } else {
                float h[BLOCK_SIZE];
                if (arm == ARM_BRAID_CREST_4_6_FP16MU) {
                    mu = sw_fp16_to_float(sw_float_to_fp16(mu));
                }
                for (int i = 0; i < BLOCK_SIZE; ++i) h[i] = xb[i] - mu;
                fwht16_inplace(h);
                h[0] = 0.0f;
                for (int i = 0; i < BLOCK_SIZE; ++i) {
                    float a = fabsf(h[i]);
                    if (a > global_amax) global_amax = a;
                }
            }
        } else if (arm == ARM_EXACT_1BIT_LOSS_MCFWHT16 || arm == ARM_BRAID_JOINT_1BIT_MSE_4_6) {
            float mu = 0.0f;
            float h[BLOCK_SIZE];
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                float a = fabsf(xb[i]);
                if (a > global_amax_raw) global_amax_raw = a;
                mu += xb[i];
            }
            mu *= 0.0625f;
            for (int i = 0; i < BLOCK_SIZE; ++i) h[i] = xb[i] - mu;
            fwht16_inplace(h);
            h[0] = 0.0f;
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                float a = fabsf(h[i]);
                if (a > global_amax_mc) global_amax_mc = a;
            }
        }
    }

    if (arm == ARM_EXACT_1BIT_LOSS_MCFWHT16 || arm == ARM_BRAID_JOINT_1BIT_MSE_4_6) {
        global_amax = (global_amax_raw > global_amax_mc) ? global_amax_raw : global_amax_mc;
    }

    int is_46 = (arm == ARM_FOUROVERSIX_4_6 ||
                 arm == ARM_BRAID_FWHT16_UNC_4_6 ||
                 arm == ARM_BRAID_MCFWHT16_4_6 ||
                 arm == ARM_BRAID_CREST_4_6 ||
                 arm == ARM_BRAID_CREST_4_6_FP16MU ||
                 arm == ARM_BRAID_JOINT_1BIT_MSE_4_6);
    float e4m3_cap = is_46 ? 256.0f : 448.0f;
    float global_scale = (global_amax > 0.0f) ? (global_amax / (6.0f * e4m3_cap)) : 1.0f;

    int cnt_byp = 0, cnt_sel4 = 0;
    int cnt_raw4 = 0, cnt_raw6 = 0, cnt_mc4 = 0, cnt_mc6 = 0;

    /* Pass 2: blockwise quantize + dequantize */
    for (int b = 0; b < n_blocks; ++b) {
        const float *xb = x_all + (size_t)b * BLOCK_SIZE;
        float *dqb = dq_all + (size_t)b * BLOCK_SIZE;
        uint8_t nib[BLOCK_SIZE];
        uint8_t sc = 0u;
        int bypass = 1;
        int sel4 = 0;

        if (arm == ARM_PLAIN_NVFP4) {
            quant_dequant_block_static6(xb, global_scale, nib, &sc, dqb);
            bypass = 1;
            sel4 = 0;
        } else if (arm == ARM_FOUROVERSIX_4_6) {
            sel4 = quant_dequant_block_46(xb, global_scale, nib, &sc, dqb, NULL);
            bypass = 1;
        } else if (arm == ARM_FWHT16_UNC || arm == ARM_BRAID_FWHT16_UNC_4_6) {
            float h[BLOCK_SIZE], dq_h[BLOCK_SIZE];
            memcpy(h, xb, sizeof(h));
            fwht16_inplace(h);
            if (arm == ARM_FWHT16_UNC) {
                quant_dequant_block_static6(h, global_scale, nib, &sc, dq_h);
                sel4 = 0;
            } else {
                sel4 = quant_dequant_block_46(h, global_scale, nib, &sc, dq_h, NULL);
            }
            fwht16_inplace(dq_h);
            memcpy(dqb, dq_h, sizeof(dq_h));
            bypass = 0;
        } else if (arm == ARM_MCFWHT16_NVFP4 || arm == ARM_BRAID_MCFWHT16_4_6) {
            float mu = 0.0f;
            float h[BLOCK_SIZE], dq_h[BLOCK_SIZE];
            for (int i = 0; i < BLOCK_SIZE; ++i) mu += xb[i];
            mu *= 0.0625f;
            for (int i = 0; i < BLOCK_SIZE; ++i) h[i] = xb[i] - mu;
            fwht16_inplace(h);
            h[0] = 0.0f;
            if (arm == ARM_MCFWHT16_NVFP4) {
                quant_dequant_block_static6(h, global_scale, nib, &sc, dq_h);
                sel4 = 0;
            } else {
                sel4 = quant_dequant_block_46(h, global_scale, nib, &sc, dq_h, NULL);
            }
            fwht16_inplace(dq_h);
            for (int i = 0; i < BLOCK_SIZE; ++i) dqb[i] = dq_h[i] + mu;
            bypass = 0;
        } else if (arm == ARM_ADAPTIVE_CREST_MCFWHT16 ||
                   arm == ARM_BRAID_CREST_4_6 ||
                   arm == ARM_BRAID_CREST_4_6_FP16MU ||
                   arm == ARM_RANDOM_NULL_S0 ||
                   arm == ARM_RANDOM_NULL_S1 ||
                   arm == ARM_RANDOM_NULL_S2) {
            float mu = 0.0f;
            if (arm >= ARM_RANDOM_NULL_S0) {
                bypass = ext_bypass ? (int)ext_bypass[b] : 0;
                for (int i = 0; i < BLOCK_SIZE; ++i) mu += xb[i];
                mu *= 0.0625f;
            } else {
                bypass = crest_gate_bypass(xb, &mu);
            }
            if (bypass) {
                if (is_46) {
                    sel4 = quant_dequant_block_46(xb, global_scale, nib, &sc, dqb, NULL);
                } else {
                    quant_dequant_block_static6(xb, global_scale, nib, &sc, dqb);
                    sel4 = 0;
                }
            } else {
                float h[BLOCK_SIZE], dq_h[BLOCK_SIZE];
                if (arm == ARM_BRAID_CREST_4_6_FP16MU) {
                    mu = sw_fp16_to_float(sw_float_to_fp16(mu));
                }
                for (int i = 0; i < BLOCK_SIZE; ++i) h[i] = xb[i] - mu;
                fwht16_inplace(h);
                h[0] = 0.0f;
                if (is_46) {
                    sel4 = quant_dequant_block_46(h, global_scale, nib, &sc, dq_h, NULL);
                } else {
                    quant_dequant_block_static6(h, global_scale, nib, &sc, dq_h);
                    sel4 = 0;
                }
                fwht16_inplace(dq_h);
                for (int i = 0; i < BLOCK_SIZE; ++i) dqb[i] = dq_h[i] + mu;
            }
        } else if (arm == ARM_EXACT_1BIT_LOSS_MCFWHT16 || arm == ARM_BRAID_JOINT_1BIT_MSE_4_6) {
            uint8_t nib_raw[BLOCK_SIZE], nib_mc[BLOCK_SIZE];
            uint8_t sc_raw = 0u, sc_mc = 0u;
            float dq_raw[BLOCK_SIZE], dq_mc_h[BLOCK_SIZE], dq_mc[BLOCK_SIZE];
            float sse_raw = 0.0f;
            int sel4_raw = 0;
            if (is_46) {
                sel4_raw = quant_dequant_block_46(xb, global_scale, nib_raw, &sc_raw, dq_raw, &sse_raw);
            } else {
                quant_dequant_block_static6(xb, global_scale, nib_raw, &sc_raw, dq_raw);
                for (int i = 0; i < BLOCK_SIZE; ++i) {
                    float d = dq_raw[i] - xb[i];
                    sse_raw += d * d;
                }
            }

            float mu = 0.0f;
            float h[BLOCK_SIZE];
            for (int i = 0; i < BLOCK_SIZE; ++i) mu += xb[i];
            mu *= 0.0625f;
            for (int i = 0; i < BLOCK_SIZE; ++i) h[i] = xb[i] - mu;
            fwht16_inplace(h);
            h[0] = 0.0f;
            int sel4_mc = 0;
            if (is_46) {
                sel4_mc = quant_dequant_block_46(h, global_scale, nib_mc, &sc_mc, dq_mc_h, NULL);
            } else {
                quant_dequant_block_static6(h, global_scale, nib_mc, &sc_mc, dq_mc_h);
            }
            fwht16_inplace(dq_mc_h);
            float sse_mc = 0.0f;
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                dq_mc[i] = dq_mc_h[i] + mu;
                float d = dq_mc[i] - xb[i];
                sse_mc += d * d;
            }
            if (sse_raw <= sse_mc) {
                bypass = 1;
                sel4 = sel4_raw;
                sc = sc_raw;
                memcpy(nib, nib_raw, BLOCK_SIZE);
                memcpy(dqb, dq_raw, sizeof(dq_raw));
            } else {
                bypass = 0;
                sel4 = sel4_mc;
                sc = sc_mc;
                memcpy(nib, nib_mc, BLOCK_SIZE);
                memcpy(dqb, dq_mc, sizeof(dq_mc));
            }
        }

        if (nib_all) memcpy(nib_all + (size_t)b * BLOCK_SIZE, nib, BLOCK_SIZE);
        if (sc_all) sc_all[b] = sc;
        if (byp_all) byp_all[b] = (uint8_t)bypass;
        if (sel4_all) sel4_all[b] = (uint8_t)sel4;

        cnt_byp += bypass;
        cnt_sel4 += sel4;
        if (bypass && sel4) cnt_raw4++;
        else if (bypass && !sel4) cnt_raw6++;
        else if (!bypass && sel4) cnt_mc4++;
        else cnt_mc6++;
    }

    if (diag) {
        double inv = 1.0 / (double)n_blocks;
        diag->frac_bypass = (double)cnt_byp * inv;
        diag->frac_select_4 = (double)cnt_sel4 * inv;
        diag->frac_raw_4 = (double)cnt_raw4 * inv;
        diag->frac_raw_6 = (double)cnt_raw6 * inv;
        diag->frac_mc_4 = (double)cnt_mc4 * inv;
        diag->frac_mc_6 = (double)cnt_mc6 * inv;
    }
}

/* ============================================================================
 * 8 Realistic & Adversarial Activation Regimes (65,536 blocks = 1,048,576 elems)
 * ============================================================================ */
static const char *REGIME_NAMES[8] = {
    "gaussian_zero_mean",
    "laplace_heavy_tail",
    "student_t3_outliers",
    "realistic_llm_dc_shifted",
    "bimodal_dc_cliff",
    "attention_sink_1sparse",
    "mixed_transformer_layer_50_50",
    "qwen4_moe_router_narrow_margin"
};

static void generate_block_for_regime(int regime, SplitMix64 *rng, float out[BLOCK_SIZE]) {
    if (regime == 0) {
        /* gaussian_zero_mean */
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            out[i] = (float)sm64_normal(rng);
        }
    } else if (regime == 1) {
        /* laplace_heavy_tail (unit variance: scale b = 1/sqrt(2)) */
        const double b_scale = 0.70710678118654752440;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            double u = sm64_uniform01(rng) - 0.5;
            double sgn = (u < 0.0) ? -1.0 : 1.0;
            double v = -b_scale * sgn * log(1.0 - 2.0 * fabs(u));
            out[i] = (float)v;
        }
    } else if (regime == 2) {
        /* student_t3_outliers: N(0,1) / sqrt(chi2_3 / 3), clamped at +-60 */
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            double z = sm64_normal(rng);
            double g1 = sm64_normal(rng);
            double g2 = sm64_normal(rng);
            double g3 = sm64_normal(rng);
            double chi2 = g1 * g1 + g2 * g2 + g3 * g3;
            double t = z / sqrt(chi2 / 3.0);
            if (t > 60.0) t = 60.0;
            if (t < -60.0) t = -60.0;
            out[i] = (float)t;
        }
    } else if (regime == 3) {
        /* realistic_llm_dc_shifted: persistent per-block DC + Gaussian + 2% 6-sigma spikes */
        double mu = 2.0 * sm64_normal(rng);
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            double v = mu + 0.7 * sm64_normal(rng);
            if (sm64_uniform01(rng) < 0.02) {
                double sgn = (sm64_uniform01(rng) < 0.5) ? -1.0 : 1.0;
                v += sgn * (4.5 + sm64_exp(rng, 1.5));
            }
            out[i] = (float)v;
        }
    } else if (regime == 4) {
        /* bimodal_dc_cliff: strong +-4 DC offset + small bipolar signal */
        double mu = (sm64_uniform01(rng) < 0.5) ? 4.0 : -4.0;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            double b = (sm64_uniform01(rng) < 0.5) ? 0.5 : -0.5;
            out[i] = (float)(mu + b + 0.35 * sm64_normal(rng));
        }
    } else if (regime == 5) {
        /* attention_sink_1sparse: 1 large spike in zero-mean tiny background */
        int spike_idx = (int)(sm64_next(rng) & 15ULL);
        double spike_sgn = (sm64_uniform01(rng) < 0.5) ? -1.0 : 1.0;
        double spike_mag = 6.0 + sm64_exp(rng, 2.0);
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            out[i] = (float)(0.15 * sm64_normal(rng));
        }
        out[spike_idx] = (float)(spike_sgn * spike_mag);
    } else if (regime == 6) {
        /* mixed_transformer_layer_50_50: 50% DC cliff, 50% 1-sparse attention sink */
        if (sm64_uniform01(rng) < 0.5) {
            generate_block_for_regime(4, rng, out);
        } else {
            generate_block_for_regime(5, rng, out);
        }
    } else {
        /* qwen4_moe_router_narrow_margin: moderate DC + Student-t4 heavy channels */
        double mu = 1.2 * sm64_normal(rng);
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            double z = sm64_normal(rng);
            double chi2 = 0.0;
            for (int k = 0; k < 4; ++k) {
                double g = sm64_normal(rng);
                chi2 += g * g;
            }
            double t4 = z / sqrt(chi2 / 4.0);
            if (t4 > 40.0) t4 = 40.0;
            if (t4 < -40.0) t4 = -40.0;
            out[i] = (float)(mu + 0.55 * t4);
        }
    }
}

static int cmp_double_asc(const void *pa, const void *pb) {
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    return (a > b) - (a < b);
}

/* Paired bootstrap two-sided p-value + 95% CI on mean(a - b) over n_vecs vectors */
static void paired_bootstrap(
    const double *a,
    const double *b,
    int n_vecs,
    uint64_t seed,
    double *mean_diff_out,
    double *ci_lo_out,
    double *ci_hi_out,
    double *p_two_sided_out
) {
    double diff_sum = 0.0;
    for (int i = 0; i < n_vecs; ++i) {
        diff_sum += (a[i] - b[i]);
    }
    double obs = diff_sum / (double)n_vecs;
    *mean_diff_out = obs;

    double *boots = (double *)malloc((size_t)N_BOOT * sizeof(double));
    if (!boots) {
        fprintf(stderr, "OOM in paired_bootstrap\n");
        exit(1);
    }
    SplitMix64 rng = {seed};
    int ge_zero = 0;
    int le_zero = 0;
    for (int r = 0; r < N_BOOT; ++r) {
        double acc = 0.0;
        for (int i = 0; i < n_vecs; ++i) {
            int idx = (int)(sm64_next(&rng) % (uint64_t)n_vecs);
            acc += (a[idx] - b[idx]);
        }
        double m = acc / (double)n_vecs;
        boots[r] = m;
        if (m >= 0.0) ge_zero++;
        if (m <= 0.0) le_zero++;
    }
    qsort(boots, (size_t)N_BOOT, sizeof(double), cmp_double_asc);
    *ci_lo_out = boots[(int)(0.025 * N_BOOT)];
    *ci_hi_out = boots[(int)(0.975 * N_BOOT)];
    int min_tail = (ge_zero < le_zero) ? ge_zero : le_zero;
    double p = 2.0 * ((double)(min_tail + 1) / (double)(N_BOOT + 1));
    if (p > 1.0) p = 1.0;
    *p_two_sided_out = p;
    free(boots);
}

/* ============================================================================
 * Mode 1: Bit-Exact Parity Dump (256 adversarial + synthetic blocks)
 * ============================================================================ */
static int run_parity_dump(const char *out_path) {
    const int n_blocks = 256;
    float *x = (float *)calloc((size_t)n_blocks * BLOCK_SIZE, sizeof(float));
    float *dq = (float *)calloc((size_t)n_blocks * BLOCK_SIZE, sizeof(float));
    uint8_t *nibs = (uint8_t *)calloc((size_t)n_blocks * BLOCK_SIZE, sizeof(uint8_t));
    uint8_t *scs = (uint8_t *)calloc((size_t)n_blocks, sizeof(uint8_t));
    uint8_t *byps = (uint8_t *)calloc((size_t)n_blocks, sizeof(uint8_t));
    uint8_t *sel4s = (uint8_t *)calloc((size_t)n_blocks, sizeof(uint8_t));
    uint8_t *null_byp = (uint8_t *)calloc((size_t)n_blocks, sizeof(uint8_t));
    if (!x || !dq || !nibs || !scs || !byps || !sel4s || !null_byp) {
        fprintf(stderr, "OOM in parity dump\n");
        return 1;
    }

    /* Block 0: exact E2M1 tie-to-even boundary stress test */
    const float edge0[16] = {
        0.0f, -0.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
        1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -6.0f
    };
    memcpy(x, edge0, sizeof(edge0));

    /* Block 1: all zeros */
    memset(x + BLOCK_SIZE, 0, sizeof(edge0));

    /* Block 2: subnormal E4M3 scale stress test */
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        x[2 * BLOCK_SIZE + i] = (float)(i - 8) * 1.0e-4f;
    }

    /* Blocks 3..255: 8 regimes interleaved deterministically */
    SplitMix64 rng = {0xA1E7E1A20261214ULL};
    for (int b = 3; b < n_blocks; ++b) {
        generate_block_for_regime((b - 3) % 8, &rng, x + (size_t)b * BLOCK_SIZE);
    }

    /* Fixed null bypass vector */
    SplitMix64 nrng = {0x517CC1B727220A95ULL};
    for (int b = 0; b < n_blocks; ++b) {
        null_byp[b] = (uint8_t)(sm64_uniform01(&nrng) < 0.35 ? 1u : 0u);
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s for writing\n", out_path);
        return 1;
    }
    fprintf(fp, "{\n  \"n_blocks\": %d,\n  \"input_hex\": [", n_blocks);
    for (int i = 0; i < n_blocks * BLOCK_SIZE; ++i) {
        uint32_t u = 0u;
        memcpy(&u, &x[i], sizeof(u));
        fprintf(fp, "%s\"%08x\"", (i == 0 ? "" : ","), u);
    }
    fprintf(fp, "],\n  \"null_bypass\": [");
    for (int b = 0; b < n_blocks; ++b) {
        fprintf(fp, "%s%u", (b == 0 ? "" : ","), (unsigned)null_byp[b]);
    }
    fprintf(fp, "],\n  \"arms\": {\n");

    const int parity_arms[12] = {
        ARM_PLAIN_NVFP4, ARM_FOUROVERSIX_4_6, ARM_FWHT16_UNC,
        ARM_BRAID_FWHT16_UNC_4_6, ARM_MCFWHT16_NVFP4,
        ARM_ADAPTIVE_CREST_MCFWHT16, ARM_EXACT_1BIT_LOSS_MCFWHT16,
        ARM_BRAID_MCFWHT16_4_6, ARM_BRAID_CREST_4_6,
        ARM_BRAID_CREST_4_6_FP16MU, ARM_BRAID_JOINT_1BIT_MSE_4_6,
        ARM_RANDOM_NULL_S0
    };
    for (int ai = 0; ai < 12; ++ai) {
        int arm = parity_arms[ai];
        ArmDiagnostics diag;
        run_arm_tensor(arm, x, n_blocks, null_byp, dq, nibs, scs, byps, sel4s, &diag);
        fprintf(fp, "    \"%s\": {\n", ARM_NAMES[arm]);
        fprintf(fp, "      \"scales\": [");
        for (int b = 0; b < n_blocks; ++b) {
            fprintf(fp, "%s%u", (b == 0 ? "" : ","), (unsigned)scs[b]);
        }
        fprintf(fp, "],\n      \"bypass\": [");
        for (int b = 0; b < n_blocks; ++b) {
            fprintf(fp, "%s%u", (b == 0 ? "" : ","), (unsigned)byps[b]);
        }
        fprintf(fp, "],\n      \"select4\": [");
        for (int b = 0; b < n_blocks; ++b) {
            fprintf(fp, "%s%u", (b == 0 ? "" : ","), (unsigned)sel4s[b]);
        }
        fprintf(fp, "],\n      \"nibbles\": [");
        for (int i = 0; i < n_blocks * BLOCK_SIZE; ++i) {
            fprintf(fp, "%s%u", (i == 0 ? "" : ","), (unsigned)nibs[i]);
        }
        fprintf(fp, "],\n      \"dq_hex\": [");
        for (int i = 0; i < n_blocks * BLOCK_SIZE; ++i) {
            uint32_t u = 0u;
            memcpy(&u, &dq[i], sizeof(u));
            fprintf(fp, "%s\"%08x\"", (i == 0 ? "" : ","), u);
        }
        fprintf(fp, "]\n    }%s\n", (ai + 1 < 12 ? "," : ""));
    }
    fprintf(fp, "  }\n}\n");
    fclose(fp);

    free(x);
    free(dq);
    free(nibs);
    free(scs);
    free(byps);
    free(sel4s);
    free(null_byp);
    return 0;
}

/* ============================================================================
 * Mode 2: Full 8-Regime x 65,536-Block Benchmark + Paired Bootstrap
 * ============================================================================ */
static int run_full_benchmark(const char *out_path) {
    float *x_all = (float *)malloc((size_t)N_BLOCKS_REGIME * BLOCK_SIZE * sizeof(float));
    float *dq_all = (float *)malloc((size_t)N_BLOCKS_REGIME * BLOCK_SIZE * sizeof(float));
    uint8_t *crest_byp = (uint8_t *)malloc((size_t)N_BLOCKS_REGIME);
    uint8_t *null_byp = (uint8_t *)malloc((size_t)N_BLOCKS_REGIME);
    float *W = (float *)malloc((size_t)N_CLASSES * VEC_DIM * sizeof(float));
    double *vec_rec_sse = (double *)malloc((size_t)ARM_COUNT * N_VECS_REGIME * sizeof(double));
    double *vec_proj_sse = (double *)malloc((size_t)ARM_COUNT * N_VECS_REGIME * sizeof(double));
    double *vec_flip = (double *)malloc((size_t)ARM_COUNT * N_VECS_REGIME * sizeof(double));
    double *ref_logits = (double *)malloc((size_t)N_VECS_REGIME * N_CLASSES * sizeof(double));
    int *ref_argmax = (int *)malloc((size_t)N_VECS_REGIME * sizeof(int));
    if (!x_all || !dq_all || !crest_byp || !null_byp || !W ||
        !vec_rec_sse || !vec_proj_sse || !vec_flip || !ref_logits || !ref_argmax) {
        fprintf(stderr, "OOM in full benchmark\n");
        return 1;
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s for writing\n", out_path);
        return 1;
    }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"config\": {\n");
    fprintf(fp, "    \"blocks_per_regime\": %d,\n", N_BLOCKS_REGIME);
    fprintf(fp, "    \"elements_per_regime\": %d,\n", N_BLOCKS_REGIME * BLOCK_SIZE);
    fprintf(fp, "    \"vectors_per_regime\": %d,\n", N_VECS_REGIME);
    fprintf(fp, "    \"vector_dim\": %d,\n", VEC_DIM);
    fprintf(fp, "    \"projection_classes\": %d,\n", N_CLASSES);
    fprintf(fp, "    \"bootstrap_resamples\": %d,\n", N_BOOT);
    fprintf(fp, "    \"fouroversix_e4m3_max\": 256,\n");
    fprintf(fp, "    \"static_e4m3_max\": 448\n");
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"regimes\": {\n");

    for (int reg = 0; reg < 8; ++reg) {
        /* Distinct held-out deterministic seed per regime */
        SplitMix64 rng = {0x9E3779B97F4A7C15ULL ^ ((uint64_t)(reg + 1) * 0xBF58476D1CE4E5B9ULL)};
        for (int b = 0; b < N_BLOCKS_REGIME; ++b) {
            generate_block_for_regime(reg, &rng, x_all + (size_t)b * BLOCK_SIZE);
        }

        /* Held-out projection head W (16 x 256); for regime 7 construct correlated narrow-margin pairs */
        SplitMix64 wrng = {0xD1B54A32D192ED03ULL ^ ((uint64_t)(reg + 1) * 0x94D049BB133111EBULL)};
        const double inv_sqrt_d = 1.0 / sqrt((double)VEC_DIM);
        for (int c = 0; c < N_CLASSES; ++c) {
            for (int j = 0; j < VEC_DIM; ++j) {
                W[(size_t)c * VEC_DIM + j] = (float)(sm64_normal(&wrng) * inv_sqrt_d);
            }
        }
        if (reg == 7) {
            /* Pairwise narrow-margin router head: W[2k+1] = 0.985*W[2k] + 0.172*noise */
            for (int c = 0; c < N_CLASSES; c += 2) {
                for (int j = 0; j < VEC_DIM; ++j) {
                    double base = (double)W[(size_t)c * VEC_DIM + j];
                    double eps = sm64_normal(&wrng) * inv_sqrt_d;
                    W[(size_t)(c + 1) * VEC_DIM + j] = (float)(0.985 * base + 0.172 * eps);
                }
            }
        }

        /* Compute reference vector norms, logits, and argmax */
        double tot_x_ss = 0.0;
        double tot_z_ss = 0.0;
        for (int v = 0; v < N_VECS_REGIME; ++v) {
            const float *xv = x_all + (size_t)v * VEC_DIM;
            for (int j = 0; j < VEC_DIM; ++j) {
                double val = (double)xv[j];
                tot_x_ss += val * val;
            }
            int best_c = 0;
            double best_z = -1e300;
            for (int c = 0; c < N_CLASSES; ++c) {
                const float *wc = W + (size_t)c * VEC_DIM;
                double acc = 0.0;
                for (int j = 0; j < VEC_DIM; ++j) {
                    acc += (double)wc[j] * (double)xv[j];
                }
                ref_logits[(size_t)v * N_CLASSES + c] = acc;
                tot_z_ss += acc * acc;
                if (acc > best_z) {
                    best_z = acc;
                    best_c = c;
                }
            }
            ref_argmax[v] = best_c;
        }

        /* First determine empirical bypass count of adaptive_crest_mcfwht16 for matched-rate null */
        int crest_bypass_count = 0;
        for (int b = 0; b < N_BLOCKS_REGIME; ++b) {
            float mu = 0.0f;
            uint8_t byp = (uint8_t)crest_gate_bypass(x_all + (size_t)b * BLOCK_SIZE, &mu);
            crest_byp[b] = byp;
            crest_bypass_count += (int)byp;
        }
        double crest_bypass_rate = (double)crest_bypass_count / (double)N_BLOCKS_REGIME;

        double arm_rec_rel_l2[ARM_COUNT];
        double arm_proj_rel_l2[ARM_COUNT];
        double arm_flip_rate[ARM_COUNT];
        ArmDiagnostics arm_diags[ARM_COUNT];

        for (int arm = 0; arm < ARM_COUNT; ++arm) {
            const uint8_t *ext_byp = NULL;
            if (arm >= ARM_RANDOM_NULL_S0) {
                int sidx = arm - ARM_RANDOM_NULL_S0;
                /* Independent hashed seed per (regime, null_seed) avoiding Weyl increment stride */
                SplitMix64 seed_gen = {0x60BEE2BEE120FC15ULL ^ ((uint64_t)(reg * 17 + sidx + 1) * 0xBF58476D1CE4E5B9ULL)};
                SplitMix64 nrng = {sm64_next(&seed_gen)};
                /* Exact Fisher-Yates matched-count random subset of blocks */
                memset(null_byp, 0, (size_t)N_BLOCKS_REGIME);
                for (int b = 0; b < crest_bypass_count; ++b) {
                    null_byp[b] = 1u;
                }
                for (int b = N_BLOCKS_REGIME - 1; b > 0; --b) {
                    int j = (int)(sm64_next(&nrng) % (uint64_t)(b + 1));
                    uint8_t tmp = null_byp[b];
                    null_byp[b] = null_byp[j];
                    null_byp[j] = tmp;
                }
                ext_byp = null_byp;
            }

            run_arm_tensor(arm, x_all, N_BLOCKS_REGIME, ext_byp, dq_all, NULL, NULL, NULL, NULL, &arm_diags[arm]);

            double tot_rec_err_ss = 0.0;
            double tot_proj_err_ss = 0.0;
            int tot_flips = 0;

            for (int v = 0; v < N_VECS_REGIME; ++v) {
                const float *xv = x_all + (size_t)v * VEC_DIM;
                const float *dqv = dq_all + (size_t)v * VEC_DIM;
                double rec_ss = 0.0;
                for (int j = 0; j < VEC_DIM; ++j) {
                    double d = (double)dqv[j] - (double)xv[j];
                    rec_ss += d * d;
                }
                tot_rec_err_ss += rec_ss;
                vec_rec_sse[(size_t)arm * N_VECS_REGIME + v] = rec_ss;

                int q_best_c = 0;
                double q_best_z = -1e300;
                double proj_ss = 0.0;
                for (int c = 0; c < N_CLASSES; ++c) {
                    const float *wc = W + (size_t)c * VEC_DIM;
                    double acc = 0.0;
                    for (int j = 0; j < VEC_DIM; ++j) {
                        acc += (double)wc[j] * (double)dqv[j];
                    }
                    double dz = acc - ref_logits[(size_t)v * N_CLASSES + c];
                    proj_ss += dz * dz;
                    if (acc > q_best_z) {
                        q_best_z = acc;
                        q_best_c = c;
                    }
                }
                tot_proj_err_ss += proj_ss;
                vec_proj_sse[(size_t)arm * N_VECS_REGIME + v] = proj_ss;
                int fl = (q_best_c != ref_argmax[v]) ? 1 : 0;
                tot_flips += fl;
                vec_flip[(size_t)arm * N_VECS_REGIME + v] = (double)fl;
            }

            arm_rec_rel_l2[arm] = sqrt(tot_rec_err_ss / tot_x_ss);
            arm_proj_rel_l2[arm] = sqrt(tot_proj_err_ss / tot_z_ss);
            arm_flip_rate[arm] = (double)tot_flips / (double)N_VECS_REGIME;
        }

        /* Compute paired bootstrap tests for key contrasts */
        struct Contrast {
            const char *name;
            int a;
            int b;
        };
        const struct Contrast contrasts[8] = {
            {"braid_mcfwht_46_vs_mcfwht", ARM_BRAID_MCFWHT16_4_6, ARM_MCFWHT16_NVFP4},
            {"braid_mcfwht_46_vs_46", ARM_BRAID_MCFWHT16_4_6, ARM_FOUROVERSIX_4_6},
            {"braid_crest_46_vs_crest", ARM_BRAID_CREST_4_6, ARM_ADAPTIVE_CREST_MCFWHT16},
            {"braid_crest_46_vs_46", ARM_BRAID_CREST_4_6, ARM_FOUROVERSIX_4_6},
            {"braid_crest_46_vs_plain", ARM_BRAID_CREST_4_6, ARM_PLAIN_NVFP4},
            {"exact_1bit_vs_crest", ARM_EXACT_1BIT_LOSS_MCFWHT16, ARM_ADAPTIVE_CREST_MCFWHT16},
            {"braid_joint_vs_crest_46", ARM_BRAID_JOINT_1BIT_MSE_4_6, ARM_BRAID_CREST_4_6},
            {"braid_joint_vs_exact_1bit", ARM_BRAID_JOINT_1BIT_MSE_4_6, ARM_EXACT_1BIT_LOSS_MCFWHT16}
        };

        /* Interaction diagnostics (Destructive Interference Check):
         *   g_46 = E(4/6) / E(plain), g_mc = E(mc) / E(plain)
         *   E_mult = E(plain) * g_46 * g_mc
         *   rho_int = E(braid) / E_mult  (<=1.0 super-multiplicative, >1.0 sub-multiplicative)
         *   beats_both_parents = E(braid) < min(E(4/6), E(mc))
         */
        double e0 = arm_rec_rel_l2[ARM_PLAIN_NVFP4];
        double e46 = arm_rec_rel_l2[ARM_FOUROVERSIX_4_6];
        double emc = arm_rec_rel_l2[ARM_MCFWHT16_NVFP4];
        double ecrest = arm_rec_rel_l2[ARM_ADAPTIVE_CREST_MCFWHT16];
        double ebm = arm_rec_rel_l2[ARM_BRAID_MCFWHT16_4_6];
        double ebc = arm_rec_rel_l2[ARM_BRAID_CREST_4_6];

        double mult_mc = (e46 * emc) / e0;
        double rho_mc = ebm / mult_mc;
        double mult_crest = (e46 * ecrest) / e0;
        double rho_crest = ebc / mult_crest;

        fprintf(fp, "    \"%s\": {\n", REGIME_NAMES[reg]);
        fprintf(fp, "      \"crest_bypass_rate\": %.8f,\n", crest_bypass_rate);
        fprintf(fp, "      \"arms\": {\n");
        for (int arm = 0; arm < ARM_COUNT; ++arm) {
            fprintf(fp, "        \"%s\": {\n", ARM_NAMES[arm]);
            fprintf(fp, "          \"bpw_fp32mu_or_native\": %.4f,\n", ARM_BPW[arm]);
            fprintf(fp, "          \"rec_rel_l2\": %.8f,\n", arm_rec_rel_l2[arm]);
            fprintf(fp, "          \"proj_rel_l2\": %.8f,\n", arm_proj_rel_l2[arm]);
            fprintf(fp, "          \"argmax_flip_rate\": %.8f,\n", arm_flip_rate[arm]);
            fprintf(fp, "          \"frac_bypass\": %.6f,\n", arm_diags[arm].frac_bypass);
            fprintf(fp, "          \"frac_select_4\": %.6f,\n", arm_diags[arm].frac_select_4);
            fprintf(fp, "          \"mode_dist\": {\"raw_4\": %.6f, \"raw_6\": %.6f, \"mc_4\": %.6f, \"mc_6\": %.6f}\n",
                    arm_diags[arm].frac_raw_4, arm_diags[arm].frac_raw_6,
                    arm_diags[arm].frac_mc_4, arm_diags[arm].frac_mc_6);
            fprintf(fp, "        }%s\n", (arm + 1 < ARM_COUNT ? "," : ""));
        }
        fprintf(fp, "      },\n");
        fprintf(fp, "      \"interaction\": {\n");
        fprintf(fp, "        \"mcfwht_x_4_6\": {\n");
        fprintf(fp, "          \"gain_46_vs_plain_pct\": %.4f,\n", (e46 / e0 - 1.0) * 100.0);
        fprintf(fp, "          \"gain_mc_vs_plain_pct\": %.4f,\n", (emc / e0 - 1.0) * 100.0);
        fprintf(fp, "          \"gain_braid_vs_plain_pct\": %.4f,\n", (ebm / e0 - 1.0) * 100.0);
        fprintf(fp, "          \"incr_46_on_mc_pct\": %.4f,\n", (ebm / emc - 1.0) * 100.0);
        fprintf(fp, "          \"expected_multiplicative_rel_l2\": %.8f,\n", mult_mc);
        fprintf(fp, "          \"interaction_ratio_rho\": %.6f,\n", rho_mc);
        fprintf(fp, "          \"beats_both_parents\": %s\n", (ebm < e46 && ebm < emc) ? "true" : "false");
        fprintf(fp, "        },\n");
        fprintf(fp, "        \"crest_x_4_6\": {\n");
        fprintf(fp, "          \"gain_46_vs_plain_pct\": %.4f,\n", (e46 / e0 - 1.0) * 100.0);
        fprintf(fp, "          \"gain_crest_vs_plain_pct\": %.4f,\n", (ecrest / e0 - 1.0) * 100.0);
        fprintf(fp, "          \"gain_braid_vs_plain_pct\": %.4f,\n", (ebc / e0 - 1.0) * 100.0);
        fprintf(fp, "          \"incr_46_on_crest_pct\": %.4f,\n", (ebc / ecrest - 1.0) * 100.0);
        fprintf(fp, "          \"expected_multiplicative_rel_l2\": %.8f,\n", mult_crest);
        fprintf(fp, "          \"interaction_ratio_rho\": %.6f,\n", rho_crest);
        fprintf(fp, "          \"beats_both_parents\": %s\n", (ebc < e46 && ebc < ecrest) ? "true" : "false");
        fprintf(fp, "        }\n");
        fprintf(fp, "      },\n");
        fprintf(fp, "      \"paired_bootstrap\": {\n");
        for (int ci = 0; ci < 8; ++ci) {
            double md_r, lo_r, hi_r, p_r;
            double md_p, lo_p, hi_p, p_p;
            double md_f, lo_f, hi_f, p_f;
            uint64_t bseed = 0xCAFEBABE00000001ULL + (uint64_t)(reg * 31 + ci * 7);
            paired_bootstrap(
                vec_rec_sse + (size_t)contrasts[ci].a * N_VECS_REGIME,
                vec_rec_sse + (size_t)contrasts[ci].b * N_VECS_REGIME,
                N_VECS_REGIME, bseed, &md_r, &lo_r, &hi_r, &p_r
            );
            paired_bootstrap(
                vec_proj_sse + (size_t)contrasts[ci].a * N_VECS_REGIME,
                vec_proj_sse + (size_t)contrasts[ci].b * N_VECS_REGIME,
                N_VECS_REGIME, bseed + 1001ULL, &md_p, &lo_p, &hi_p, &p_p
            );
            paired_bootstrap(
                vec_flip + (size_t)contrasts[ci].a * N_VECS_REGIME,
                vec_flip + (size_t)contrasts[ci].b * N_VECS_REGIME,
                N_VECS_REGIME, bseed + 2002ULL, &md_f, &lo_f, &hi_f, &p_f
            );
            fprintf(fp, "        \"%s\": {\n", contrasts[ci].name);
            fprintf(fp, "          \"rec_sse_diff\": %.8f, \"rec_ci95\": [%.8f, %.8f], \"rec_p_raw\": %.8g,\n",
                    md_r, lo_r, hi_r, p_r);
            fprintf(fp, "          \"proj_sse_diff\": %.8f, \"proj_ci95\": [%.8f, %.8f], \"proj_p_raw\": %.8g,\n",
                    md_p, lo_p, hi_p, p_p);
            fprintf(fp, "          \"flip_diff\": %.8f, \"flip_ci95\": [%.8f, %.8f], \"flip_p_raw\": %.8g\n",
                    md_f, lo_f, hi_f, p_f);
            fprintf(fp, "        }%s\n", (ci + 1 < 8 ? "," : ""));
        }
        fprintf(fp, "      }\n");
        fprintf(fp, "    }%s\n", (reg + 1 < 8 ? "," : ""));
    }

    fprintf(fp, "  }\n}\n");
    fclose(fp);

    free(x_all);
    free(dq_all);
    free(crest_byp);
    free(null_byp);
    free(W);
    free(vec_rec_sse);
    free(vec_proj_sse);
    free(vec_flip);
    free(ref_logits);
    free(ref_argmax);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--parity-dump") == 0) {
        return run_parity_dump(argv[2]);
    }
    if (argc == 3 && strcmp(argv[1], "--benchmark") == 0) {
        return run_full_benchmark(argv[2]);
    }
    fprintf(stderr, "Usage: %s --parity-dump <out.json> | --benchmark <out.json>\n", argv[0]);
    return 2;
}
