/*
 * sq_e8k_c11.c
 * Zero-dependency C11 Equal-Byte SiliQuant Gosset E8 Ball-Voronoi & Linear-RoPE k_bias Runtime
 *
 * Build:
 *   gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror \
 *       -shared -fPIC -o libsq_e8k.so sq_e8k_c11.c -lm
 */

#define _POSIX_C_SOURCE 200809L

#include "sq_e8k_c11.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__)
#include <immintrin.h>
#define SQ_HAS_AVX2 1
#else
#define SQ_HAS_AVX2 0
#endif

static int      g_initialized = 0;
static int8_t   g_lut_ball_i8[65536][8];
static int8_t   g_lut_vor_i8[65536][8];
static uint64_t g_lut_ball_u8_plus8[65536];   /* (t_i + 8) in [2..14] packed 8B */
static uint64_t g_lut_ball_4x_plus24[65536];  /* (4 * t_i + 24) in [0..48] packed 8B */
static uint64_t g_lut_vor_u8_plus8[65536];    /* (v_i + 8) in [0..16] packed 8B */

int sq_e8k_has_avx2(void) {
    return SQ_HAS_AVX2;
}

const int8_t *sq_e8k_get_lut_ball_i8(void) {
    return &g_lut_ball_i8[0][0];
}

const int8_t *sq_e8k_get_lut_vor_i8(void) {
    return &g_lut_vor_i8[0][0];
}

static inline uint64_t sq_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Exact IEEE-754 binary16 <-> binary32 conversions (zero UB, handles subnormals) */
float sq_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

uint16_t sq_fp32_to_fp16(float f) {
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(uint32_t));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;
        }
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t odd_bit  = (mant >> shift) & 1u;
        uint32_t rem_mask = half_bit - 1u;
        uint32_t rounded  = (mant >> shift) + (((mant & half_bit) && ((mant & rem_mask) || odd_bit)) ? 1u : 0u);
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t half_bit = 0x00001000u;
    uint32_t odd_bit  = (mant >> 13) & 1u;
    uint32_t rounded  = mant + (((mant & half_bit) && ((mant & 0x00000FFFu) || odd_bit)) ? half_bit : 0u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

/* ============================================================================
 * Deterministic Canonical LUT Generation (Bit-Exact Parity with Python Oracle)
 * ============================================================================ */

typedef struct {
    uint64_t key;
    int8_t   t[8];
} BallCandidate;

static uint64_t make_canonical_ball_key(const int8_t t[8]) {
    uint64_t norm4 = 0;
    uint64_t max_a = 0;
    uint64_t lex   = 0;
    for (int j = 0; j < 8; ++j) {
        int v = (int)t[j];
        int a = (v < 0) ? -v : v;
        norm4 += (uint64_t)(v * v);
        if ((uint64_t)a > max_a) {
            max_a = (uint64_t)a;
        }
        lex = (lex << 6) | ((uint64_t)(v + 16) & 0x3Fu);
    }
    return (norm4 << 56) | (max_a << 48) | lex;
}

static int cmp_ball_candidate(const void *pa, const void *pb) {
    uint64_t ka = ((const BallCandidate *)pa)->key;
    uint64_t kb = ((const BallCandidate *)pb)->key;
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

typedef struct {
    BallCandidate *buf;
    int            count;
    int            cap;
} CandVec;

static void rec_gen_d8(int idx, int rem_sq, int parity, int8_t cur[8], CandVec *cv) {
    if (idx == 7) {
        for (int k7 = -3; k7 <= 3; ++k7) {
            if (k7 * k7 <= rem_sq && ((k7 & 1) == parity)) {
                cur[7] = (int8_t)(2 * k7);
                if (cv->count < cv->cap) {
                    memcpy(cv->buf[cv->count].t, cur, 8);
                    cv->buf[cv->count].key = make_canonical_ball_key(cur);
                    cv->count += 1;
                }
            }
        }
        return;
    }
    for (int k = -3; k <= 3; ++k) {
        if (k * k <= rem_sq) {
            cur[idx] = (int8_t)(2 * k);
            rec_gen_d8(idx + 1, rem_sq - k * k, parity ^ (k & 1), cur, cv);
        }
    }
}

static void rec_gen_d8_half(int idx, int rem_t2, int mod4, int8_t cur[8], CandVec *cv) {
    static const int odds[6] = {-5, -3, -1, 1, 3, 5};
    if (idx == 7) {
        for (int i = 0; i < 6; ++i) {
            int t7 = odds[i];
            if (t7 * t7 <= rem_t2 && (((mod4 + t7) & 3) == 0)) {
                cur[7] = (int8_t)t7;
                if (cv->count < cv->cap) {
                    memcpy(cv->buf[cv->count].t, cur, 8);
                    cv->buf[cv->count].key = make_canonical_ball_key(cur);
                    cv->count += 1;
                }
            }
        }
        return;
    }
    for (int i = 0; i < 6; ++i) {
        int t = odds[i];
        if (t * t <= rem_t2) {
            cur[idx] = (int8_t)t;
            rec_gen_d8_half(idx + 1, rem_t2 - t * t, (mod4 + t) & 3, cur, cv);
        }
    }
}

/* Exact zero-float integer Conway-Sloane Voronoi coset leader modulo 4 E8 (256x integer scale) */
static int64_t sq_fdiv256(int64_t x) {
    return (x >= 0) ? (x / 256) : -(((-x) + 255) / 256);
}

static void voronoi_mod_4e8_exact_i64(uint32_t idx, int8_t out_tv[8]) {
    static const int64_t B2[8][8] = {
        { 4,  0,  0,  0,  0,  0,  0,  0},
        {-2,  2,  0,  0,  0,  0,  0,  0},
        { 0, -2,  2,  0,  0,  0,  0,  0},
        { 0,  0, -2,  2,  0,  0,  0,  0},
        { 0,  0,  0, -2,  2,  0,  0,  0},
        { 0,  0,  0,  0, -2,  2,  0,  0},
        { 0,  0,  0,  0,  0, -2,  2,  0},
        { 1,  1,  1,  1,  1,  1,  1,  1}
    };
    int64_t T[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 8; ++k) {
        int64_t uk = (int64_t)((idx >> (2 * k)) & 3u);
        for (int j = 0; j < 8; ++j) {
            T[j] += uk * B2[k][j];
        }
    }
    int64_t M[8];
    for (int j = 0; j < 8; ++j) {
        M[j] = 32 * T[j] + (int64_t)(j + 1);
    }

    /* Coset 0: q in D8 */
    int64_t k0[8];
    int64_t sum0 = 0;
    int worst0 = 0;
    int64_t max_e0 = -1;
    for (int j = 0; j < 8; ++j) {
        k0[j] = sq_fdiv256(M[j] + 128);
        sum0 += k0[j];
        int64_t diff = M[j] - 256 * k0[j];
        int64_t ad = (diff < 0) ? -diff : diff;
        if (ad > max_e0) {
            max_e0 = ad;
            worst0 = j;
        }
    }
    if ((sum0 & 1) != 0) {
        k0[worst0] += (M[worst0] >= 256 * k0[worst0]) ? 1 : -1;
    }

    /* Coset 1: q in D8 + 1/2 */
    int64_t k1[8];
    int64_t sum1 = 0;
    int worst1 = 0;
    int64_t max_e1 = -1;
    for (int j = 0; j < 8; ++j) {
        int64_t Mh = M[j] - 128;
        k1[j] = sq_fdiv256(Mh + 128);
        sum1 += k1[j];
        int64_t diff = Mh - 256 * k1[j];
        int64_t ad = (diff < 0) ? -diff : diff;
        if (ad > max_e1) {
            max_e1 = ad;
            worst1 = j;
        }
    }
    if ((sum1 & 1) != 0) {
        int64_t Mh_w = M[worst1] - 128;
        k1[worst1] += (Mh_w >= 256 * k1[worst1]) ? 1 : -1;
    }

    int64_t d0 = 0, d1 = 0;
    for (int j = 0; j < 8; ++j) {
        int64_t e0 = M[j] - 128 * (2 * k0[j]);
        int64_t e1 = M[j] - 128 * (2 * k1[j] + 1);
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    for (int j = 0; j < 8; ++j) {
        int64_t tq = (d0 <= d1) ? (2 * k0[j]) : (2 * k1[j] + 1);
        out_tv[j] = (int8_t)(T[j] - 4 * tq);
    }
}

static inline uint64_t pack_u8x8(const uint8_t b[8]) {
    uint64_t v = 0;
    memcpy(&v, b, sizeof(uint64_t));
    return v;
}

int sq_e8k_init(void) {
    if (g_initialized) {
        return 0;
    }
    /* Shells m = 0..6 of E8 have 56,881 + 60,480 = 117,361 points total */
    const int total_cap = 117361;
    BallCandidate *buf = (BallCandidate *)malloc((size_t)total_cap * sizeof(BallCandidate));
    if (buf == NULL) {
        return -1;
    }
    CandVec cv = { buf, 0, total_cap };
    int8_t cur[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    rec_gen_d8(0, 12, 0, cur, &cv);
    rec_gen_d8_half(0, 48, 0, cur, &cv);
    if (cv.count != total_cap) {
        free(buf);
        return -2;
    }
    qsort(cv.buf, (size_t)cv.count, sizeof(BallCandidate), cmp_ball_candidate);

    for (int i = 0; i < 65536; ++i) {
        uint8_t b_plus8[8];
        uint8_t b_4x24[8];
        for (int j = 0; j < 8; ++j) {
            int8_t tj = cv.buf[i].t[j];
            g_lut_ball_i8[i][j] = tj;
            b_plus8[j] = (uint8_t)((int)tj + 8);
            b_4x24[j]  = (uint8_t)(4 * (int)tj + 24);
        }
        g_lut_ball_u8_plus8[i]  = pack_u8x8(b_plus8);
        g_lut_ball_4x_plus24[i] = pack_u8x8(b_4x24);
    }
    free(buf);

    for (uint32_t idx = 0; idx < 65536u; ++idx) {
        int8_t tv[8];
        voronoi_mod_4e8_exact_i64(idx, tv);
        uint8_t v_plus8[8];
        for (int j = 0; j < 8; ++j) {
            if (tv[j] < -8 || tv[j] > 8) {
                return -3;
            }
            g_lut_vor_i8[idx][j] = tv[j];
            v_plus8[j] = (uint8_t)((int)tv[j] + 8);
        }
        g_lut_vor_u8_plus8[idx] = pack_u8x8(v_plus8);
    }

    g_initialized = 1;
    return 0;
}

/* ============================================================================
 * Once-per-token O(C) Dual Activation Turn: x_tilde = H_8 (D_a^-1 x) -> Q8_K
 * ============================================================================ */

static inline void fwht8_ortho_f32(float v[8]) {
    const float inv_sqrt8 = 0.35355339059327379f;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    v[0] = (b0 + b4) * inv_sqrt8;
    v[1] = (b1 + b5) * inv_sqrt8;
    v[2] = (b2 + b6) * inv_sqrt8;
    v[3] = (b3 + b7) * inv_sqrt8;
    v[4] = (b0 - b4) * inv_sqrt8;
    v[5] = (b1 - b5) * inv_sqrt8;
    v[6] = (b2 - b6) * inv_sqrt8;
    v[7] = (b3 - b7) * inv_sqrt8;
}

static void quantize_block_256_q8k(const float x256[256], block_q8_K_ref *out) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float a = fabsf(x256[i]);
        if (a > amax) {
            amax = a;
        }
    }
    if (amax == 0.0f) {
        out->d = 0.0f;
        memset(out->qs, 0, sizeof(out->qs));
        memset(out->bsums, 0, sizeof(out->bsums));
        return;
    }
    float id = 127.0f / amax;
    out->d = amax / 127.0f;
    for (int g = 0; g < 16; ++g) {
        int16_t bsum = 0;
        for (int j = 0; j < 16; ++j) {
            float v = x256[16 * g + j] * id;
            int   q = (int)nearbyintf(v);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out->qs[16 * g + j] = (int8_t)q;
            bsum = (int16_t)(bsum + (int16_t)q);
        }
        out->bsums[g] = bsum;
    }
}

int sq_quantize_row_q8k(const float *x, block_q8_K_ref *out_q8, int cols) {
    if (x == NULL || out_q8 == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        quantize_block_256_q8k(x + sb * SQ_QK_K, &out_q8[sb]);
    }
    return 0;
}

int sq_dual_turn_and_quantize_q8k(
    const float *x,
    const float *inv_colscale,
    block_q8_K_ref *out_q8,
    int cols
) {
    if (x == NULL || out_q8 == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    float buf[256];
    for (int sb = 0; sb < n_sb; ++sb) {
        const float *xs = x + sb * 256;
        if (inv_colscale != NULL) {
            const float *cs = inv_colscale + sb * 256;
            for (int i = 0; i < 256; ++i) {
                buf[i] = xs[i] * cs[i];
            }
        } else {
            memcpy(buf, xs, 256 * sizeof(float));
        }
        for (int b = 0; b < 256; b += 8) {
            fwht8_ortho_f32(&buf[b]);
        }
        quantize_block_256_q8k(buf, &out_q8[sb]);
    }
    return 0;
}

/* ============================================================================
 * Scale Unpacking & Reference Dequantizers
 * ============================================================================ */

/* Unpack 16x 6-bit unsigned scales packed into 12 bytes (little-endian 96-bit stream:
 * bytes 0..7 hold low 4 bits of scales 0..15; bytes 8..11 hold high 2 bits of scales 0..15) */
static inline void unpack_16x6b_scales(const uint8_t packed[12], uint8_t sc[16]) {
    for (int i = 0; i < 8; ++i) {
        sc[2 * i]     = (uint8_t)(packed[i] & 0x0Fu);
        sc[2 * i + 1] = (uint8_t)((packed[i] >> 4) & 0x0Fu);
    }
    for (int i = 0; i < 4; ++i) {
        uint8_t hi = packed[8 + i];
        sc[4 * i]     |= (uint8_t)((hi & 0x03u) << 4);
        sc[4 * i + 1] |= (uint8_t)(((hi >> 2) & 0x03u) << 4);
        sc[4 * i + 2] |= (uint8_t)(((hi >> 4) & 0x03u) << 4);
        sc[4 * i + 3] |= (uint8_t)(((hi >> 6) & 0x03u) << 4);
    }
}

/* Standard ggml Q4_K 8x 6-bit scale + 8x 6-bit min unpacker */
static inline void unpack_q4k_scales_mins(const uint8_t packed[12], uint8_t sc[8], uint8_t mn[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = (uint8_t)(packed[j] & 63u);
        mn[j] = (uint8_t)(packed[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (uint8_t)((packed[j + 4] & 0x0Fu) | ((packed[j - 4] >> 6) << 4));
        mn[j] = (uint8_t)((packed[j + 4] >> 4)     | ((packed[j]     >> 6) << 4));
    }
}

int sq_dequantize_row_q4k(const block_q4_K_ref *blocks, float *out, int cols) {
    if (blocks == NULL || out == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        const block_q4_K_ref *b = &blocks[sb];
        float d    = sq_fp16_to_fp32(b->d);
        float dmin = sq_fp16_to_fp32(b->dmin);
        uint8_t sc[8], mn[8];
        unpack_q4k_scales_mins(b->scales, sc, mn);
        float *dst = out + sb * 256;
        const uint8_t *q = b->qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            float d1 = d * (float)sc[is];
            float m1 = dmin * (float)mn[is];
            float d2 = d * (float)sc[is + 1];
            float m2 = dmin * (float)mn[is + 1];
            for (int l = 0; l < 32; ++l) {
                dst[j + l]      = d1 * (float)(q[l] & 0x0Fu) - m1;
                dst[j + 32 + l] = d2 * (float)(q[l] >> 4)    - m2;
            }
            q  += 32;
            is += 2;
        }
    }
    return 0;
}

int sq_dequantize_row_sq4_e8k(const block_sq4_e8k *blocks, float *out, int cols) {
    if (!g_initialized && sq_e8k_init() != 0) {
        return -2;
    }
    if (blocks == NULL || out == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        const block_sq4_e8k *b = &blocks[sb];
        float d0 = sq_fp16_to_fp32(b->d[0]);
        float d1 = sq_fp16_to_fp32(b->d[1]);
        uint8_t sc[16];
        unpack_16x6b_scales(b->scales, sc);
        float *dst = out + sb * 256;
        for (int g = 0; g < 16; ++g) {
            float dg = ((g < 8) ? d0 : d1) * (float)sc[g];
            for (int e = 0; e < 2; ++e) {
                uint32_t code = b->codes[2 * g + e];
                uint16_t u_lo = (uint16_t)(code & 0xFFFFu);
                uint16_t u_hi = (uint16_t)(code >> 16);
                const int8_t *tb = g_lut_ball_i8[u_hi];
                const int8_t *tv = g_lut_vor_i8[u_lo];
                float * blk_out = dst + 16 * g + 8 * e;
                for (int k = 0; k < 8; ++k) {
                    int q_i8 = 4 * (int)tb[k] + (int)tv[k];
                    blk_out[k] = dg * (float)q_i8;
                }
            }
        }
    }
    return 0;
}

int sq_dequantize_row_sq4_e8y(const block_sq4_e8y *blocks, float *out, int cols) {
    if (blocks == NULL || out == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        const block_sq4_e8y *b = &blocks[sb];
        float d = b->d;
        float *dst = out + sb * 256;
        uint32_t cosets = b->cosets;
        for (int j = 0; j < 4; ++j) {
            float d_lo = d * (float)b->scales[2 * j];
            float d_hi = d * (float)b->scales[2 * j + 1];
            const uint8_t *q = b->qs + 32 * j;
            for (int l = 0; l < 32; ++l) {
                int e_lo = 8 * j + (l >> 3);
                int e_hi = 8 * j + 4 + (l >> 3);
                int c_lo = (int)((cosets >> e_lo) & 1u);
                int c_hi = (int)((cosets >> e_hi) & 1u);
                int q_lo = 2 * (int)(q[l] & 0x0Fu) + c_lo - 16;
                int q_hi = 2 * (int)(q[l] >> 4)    + c_hi - 16;
                dst[64 * j + l]      = d_lo * (float)q_lo;
                dst[64 * j + 32 + l] = d_hi * (float)q_hi;
            }
        }
    }
    return 0;
}

int sq_dequantize_row_q2k(const block_q2_K_ref *blocks, float *out, int cols) {
    if (blocks == NULL || out == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        const block_q2_K_ref *b = &blocks[sb];
        float d    = sq_fp16_to_fp32(b->d);
        float dmin = sq_fp16_to_fp32(b->dmin);
        float *dst = out + sb * 256;
        const uint8_t *q = b->qs;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = b->scales[is++];
                float dl0 = d * (float)(sc0 & 0x0Fu);
                float ml0 = dmin * (float)(sc0 >> 4);
                for (int l = 0; l < 16; ++l) {
                    dst[n + 32 * j + l] = dl0 * (float)((q[l] >> shift) & 3u) - ml0;
                }
                uint8_t sc1 = b->scales[is++];
                float dl1 = d * (float)(sc1 & 0x0Fu);
                float ml1 = dmin * (float)(sc1 >> 4);
                for (int l = 0; l < 16; ++l) {
                    dst[n + 32 * j + 16 + l] = dl1 * (float)((q[l + 16] >> shift) & 3u) - ml1;
                }
                shift += 2;
            }
            q += 32;
        }
    }
    return 0;
}

int sq_dequantize_row_sq2_e8k(const block_sq2_e8k *blocks, float *out, int cols) {
    if (!g_initialized && sq_e8k_init() != 0) {
        return -2;
    }
    if (blocks == NULL || out == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        const block_sq2_e8k *b = &blocks[sb];
        float d0 = sq_fp16_to_fp32(b->d[0]);
        float d1 = sq_fp16_to_fp32(b->d[1]);
        float *dst = out + sb * 256;
        for (int e = 0; e < 32; ++e) {
            uint8_t sc_byte = b->scales[e >> 1];
            uint8_t sc4 = (e & 1) ? (uint8_t)(sc_byte >> 4) : (uint8_t)(sc_byte & 0x0Fu);
            float de = ((e < 16) ? d0 : d1) * (float)sc4;
            const int8_t *tb = g_lut_ball_i8[b->codes[e]];
            for (int k = 0; k < 8; ++k) {
                dst[8 * e + k] = de * (float)tb[k];
            }
        }
    }
    return 0;
}

int sq_dequantize_row_sq2_e8y(const block_sq2_e8y *blocks, float *out, int cols) {
    if (blocks == NULL || out == NULL || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int sb = 0; sb < n_sb; ++sb) {
        const block_sq2_e8y *b = &blocks[sb];
        float d = b->d;
        float *dst = out + sb * 256;
        for (int half = 0; half < 2; ++half) {
            const uint8_t *q = b->qs + 32 * half;
            for (int s = 0; s < 4; ++s) {
                int g0 = 8 * half + 2 * s;
                int g1 = g0 + 1;
                uint8_t sc0_b = b->sc_cos[g0];
                uint8_t sc1_b = b->sc_cos[g1];
                float d0 = d * (float)(sc0_b & 0x3Fu);
                float d1 = d * (float)(sc1_b & 0x3Fu);
                int c00 = (int)((sc0_b >> 6) & 1u);
                int c01 = (int)((sc0_b >> 7) & 1u);
                int c10 = (int)((sc1_b >> 6) & 1u);
                int c11 = (int)((sc1_b >> 7) & 1u);
                for (int l = 0; l < 16; ++l) {
                    int n0 = (int)((q[l]      >> (2 * s)) & 3u);
                    int n1 = (int)((q[16 + l] >> (2 * s)) & 3u);
                    int c_lo = (l < 8) ? c00 : c01;
                    int c_hi = (l < 8) ? c10 : c11;
                    dst[128 * half + 32 * s + l]      = d0 * (float)(2 * n0 + c_lo - 4);
                    dst[128 * half + 32 * s + 16 + l] = d1 * (float)(2 * n1 + c_hi - 4);
                }
            }
        }
    }
    return 0;
}

/* ============================================================================
 * Bit-Exact Integer Super-Block Dot Products (Scalar vs AVX2 SIMD)
 * ============================================================================ */

int sq_block_int_dot_sq4_e8k_scalar(const block_sq4_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]) {
    if (wb == NULL || xb == NULL || out_halves == NULL) {
        return -1;
    }
    uint8_t sc[16];
    unpack_16x6b_scales(wb->scales, sc);
    int32_t acc[2] = {0, 0};
    for (int g = 0; g < 16; ++g) {
        int32_t sub = 0;
        for (int e = 0; e < 2; ++e) {
            uint32_t code = wb->codes[2 * g + e];
            const int8_t *tb = g_lut_ball_i8[code >> 16];
            const int8_t *tv = g_lut_vor_i8[code & 0xFFFFu];
            const int8_t *xq = xb->qs + 16 * g + 8 * e;
            for (int k = 0; k < 8; ++k) {
                int32_t q_i8 = 4 * (int32_t)tb[k] + (int32_t)tv[k];
                sub += q_i8 * (int32_t)xq[k];
            }
        }
        acc[g >> 3] += (int32_t)sc[g] * sub;
    }
    out_halves[0] = acc[0];
    out_halves[1] = acc[1];
    return 0;
}

int sq_block_int_dot_sq4_e8k_simd(const block_sq4_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]) {
#if SQ_HAS_AVX2
    if (wb == NULL || xb == NULL || out_halves == NULL) {
        return -1;
    }
    uint8_t sc[16];
    unpack_16x6b_scales(wb->scales, sc);

    for (int half = 0; half < 2; ++half) {
        __m256i acc32 = _mm256_setzero_si256();
        int32_t bias_corr = 0;
        const uint32_t *codes = wb->codes + 16 * half;
        const uint8_t  *hsc   = sc + 8 * half;
        const int16_t  *hbs   = xb->bsums + 8 * half;

        /* Process 128 weights in 4 chunks of 32 weights (each chunk = 2 sub-blocks of 16 weights = 4 E8 blocks) */
        for (int c = 0; c < 4; ++c) {
            uint32_t c0 = codes[4 * c + 0];
            uint32_t c1 = codes[4 * c + 1];
            uint32_t c2 = codes[4 * c + 2];
            uint32_t c3 = codes[4 * c + 3];

            /* 1-cycle carry-free 8-byte SWAR reconstruction: (4*T_hi + 24) + (T_lo + 8) = q_i8 + 32 in [0..64] */
            uint64_t w0 = g_lut_ball_4x_plus24[c0 >> 16] + g_lut_vor_u8_plus8[c0 & 0xFFFFu];
            uint64_t w1 = g_lut_ball_4x_plus24[c1 >> 16] + g_lut_vor_u8_plus8[c1 & 0xFFFFu];
            uint64_t w2 = g_lut_ball_4x_plus24[c2 >> 16] + g_lut_vor_u8_plus8[c2 & 0xFFFFu];
            uint64_t w3 = g_lut_ball_4x_plus24[c3 >> 16] + g_lut_vor_u8_plus8[c3 & 0xFFFFu];

            __m256i wu8 = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
            __m256i xi8 = _mm256_loadu_si256((const __m256i *)(xb->qs + 128 * half + 32 * c));
            /* Max pair sum = 2 * 64 * 127 = 16,256 < 32,767: guaranteed zero int16 saturation! */
            __m256i p16 = _mm256_maddubs_epi16(wu8, xi8);

            int16_t s_lo = (int16_t)hsc[2 * c];
            int16_t s_hi = (int16_t)hsc[2 * c + 1];
            __m128i v_lo = _mm_set1_epi16(s_lo);
            __m128i v_hi = _mm_set1_epi16(s_hi);
            __m256i v_sc = _mm256_set_m128i(v_hi, v_lo);

            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p16, v_sc));
            bias_corr += (int32_t)s_lo * (int32_t)hbs[2 * c] + (int32_t)s_hi * (int32_t)hbs[2 * c + 1];
        }

        __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
        int32_t raw_dot = _mm_cvtsi128_si32(sum128);
        out_halves[half] = raw_dot - 32 * bias_corr;
    }
    return 0;
#else
    return sq_block_int_dot_sq4_e8k_scalar(wb, xb, out_halves);
#endif
}

int sq_block_int_dot_sq2_e8k_scalar(const block_sq2_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]) {
    if (wb == NULL || xb == NULL || out_halves == NULL) {
        return -1;
    }
    int32_t acc[2] = {0, 0};
    for (int e = 0; e < 32; ++e) {
        uint8_t sb = wb->scales[e >> 1];
        int32_t sc4 = (e & 1) ? (int32_t)(sb >> 4) : (int32_t)(sb & 0x0Fu);
        const int8_t *tb = g_lut_ball_i8[wb->codes[e]];
        const int8_t *xq = xb->qs + 8 * e;
        int32_t sub = 0;
        for (int k = 0; k < 8; ++k) {
            sub += (int32_t)tb[k] * (int32_t)xq[k];
        }
        acc[e >> 4] += sc4 * sub;
    }
    out_halves[0] = acc[0];
    out_halves[1] = acc[1];
    return 0;
}

int sq_block_int_dot_sq2_e8k_simd(const block_sq2_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]) {
#if SQ_HAS_AVX2
    if (wb == NULL || xb == NULL || out_halves == NULL) {
        return -1;
    }
    const __m256i eight_u8 = _mm256_set1_epi8(8);

    for (int half = 0; half < 2; ++half) {
        __m256i acc32 = _mm256_setzero_si256();
        const uint16_t *codes = wb->codes + 16 * half;
        const uint8_t  *sbytes = wb->scales + 8 * half;

        for (int c = 0; c < 4; ++c) {
            uint64_t w0 = g_lut_ball_u8_plus8[codes[4 * c + 0]];
            uint64_t w1 = g_lut_ball_u8_plus8[codes[4 * c + 1]];
            uint64_t w2 = g_lut_ball_u8_plus8[codes[4 * c + 2]];
            uint64_t w3 = g_lut_ball_u8_plus8[codes[4 * c + 3]];

            __m256i wu8 = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
            __m256i xi8 = _mm256_loadu_si256((const __m256i *)(xb->qs + 128 * half + 32 * c));
            __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(wu8, xi8), _mm256_maddubs_epi16(eight_u8, xi8));

            uint8_t sb0 = sbytes[2 * c];
            uint8_t sb1 = sbytes[2 * c + 1];
            int16_t s0 = (int16_t)(sb0 & 0x0Fu);
            int16_t s1 = (int16_t)(sb0 >> 4);
            int16_t s2 = (int16_t)(sb1 & 0x0Fu);
            int16_t s3 = (int16_t)(sb1 >> 4);
            __m256i v_sc = _mm256_set_epi16(
                s3, s3, s3, s3, s2, s2, s2, s2,
                s1, s1, s1, s1, s0, s0, s0, s0
            );
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p16, v_sc));
        }

        __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
        out_halves[half] = _mm_cvtsi128_si32(sum128);
    }
    return 0;
#else
    return sq_block_int_dot_sq2_e8k_scalar(wb, xb, out_halves);
#endif
}

static inline int32_t block_dot_sq4_e8y_scalar_inner(const block_sq4_e8y *wb, const block_q8_K_ref *xb) {
    int32_t total = 0;
    uint32_t cosets = wb->cosets;
    for (int j = 0; j < 4; ++j) {
        int32_t sub_lo = 0, sub_hi = 0;
        const uint8_t *q = wb->qs + 32 * j;
        const int8_t  *xlo = xb->qs + 64 * j;
        const int8_t  *xhi = xb->qs + 64 * j + 32;
        for (int l = 0; l < 32; ++l) {
            int c_lo = (int)((cosets >> (8 * j + (l >> 3))) & 1u);
            int c_hi = (int)((cosets >> (8 * j + 4 + (l >> 3))) & 1u);
            sub_lo += (2 * (int32_t)(q[l] & 0x0Fu) + c_lo - 16) * (int32_t)xlo[l];
            sub_hi += (2 * (int32_t)(q[l] >> 4)    + c_hi - 16) * (int32_t)xhi[l];
        }
        total += (int32_t)wb->scales[2 * j] * sub_lo + (int32_t)wb->scales[2 * j + 1] * sub_hi;
    }
    return total;
}

static const int16_t g_cos4_m16_i16[16][4] = {
    {-16,-16,-16,-16}, {-15,-16,-16,-16}, {-16,-15,-16,-16}, {-15,-15,-16,-16},
    {-16,-16,-15,-16}, {-15,-16,-15,-16}, {-16,-15,-15,-16}, {-15,-15,-15,-16},
    {-16,-16,-16,-15}, {-15,-16,-16,-15}, {-16,-15,-16,-15}, {-15,-15,-16,-15},
    {-16,-16,-15,-15}, {-15,-16,-15,-15}, {-16,-15,-15,-15}, {-15,-15,-15,-15}
};

static inline void compute_q8k_bsums8(const block_q8_K_ref *xb, int16_t bs8[32]) {
    for (int e = 0; e < 32; ++e) {
        const int8_t *p = xb->qs + 8 * e;
        bs8[e] = (int16_t)((int)p[0] + (int)p[1] + (int)p[2] + (int)p[3] + (int)p[4] + (int)p[5] + (int)p[6] + (int)p[7]);
    }
}

static inline int32_t block_dot_sq4_e8y_simd_with_bs8(const block_sq4_e8y *wb, const block_q8_K_ref *xb, const int16_t bs8[32]) {
#if SQ_HAS_AVX2
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const uint8_t *sc = wb->scales;
    uint32_t c = wb->cosets;
    uint64_t m0, m1, m2, m3, m4, m5, m6, m7;
    memcpy(&m0, g_cos4_m16_i16[(c >>  0) & 15u], 8);
    memcpy(&m1, g_cos4_m16_i16[(c >>  4) & 15u], 8);
    memcpy(&m2, g_cos4_m16_i16[(c >>  8) & 15u], 8);
    memcpy(&m3, g_cos4_m16_i16[(c >> 12) & 15u], 8);
    memcpy(&m4, g_cos4_m16_i16[(c >> 16) & 15u], 8);
    memcpy(&m5, g_cos4_m16_i16[(c >> 20) & 15u], 8);
    memcpy(&m6, g_cos4_m16_i16[(c >> 24) & 15u], 8);
    memcpy(&m7, g_cos4_m16_i16[(c >> 28) & 15u], 8);
    __m256i cm_lo = _mm256_set_epi64x((long long)m3, (long long)m2, (long long)m1, (long long)m0);
    __m256i cm_hi = _mm256_set_epi64x((long long)m7, (long long)m6, (long long)m5, (long long)m4);
    __m256i sc_lo = _mm256_set_epi64x(
        (long long)(uint16_t)sc[3] * 0x0001000100010001ULL,
        (long long)(uint16_t)sc[2] * 0x0001000100010001ULL,
        (long long)(uint16_t)sc[1] * 0x0001000100010001ULL,
        (long long)(uint16_t)sc[0] * 0x0001000100010001ULL
    );
    __m256i sc_hi = _mm256_set_epi64x(
        (long long)(uint16_t)sc[7] * 0x0001000100010001ULL,
        (long long)(uint16_t)sc[6] * 0x0001000100010001ULL,
        (long long)(uint16_t)sc[5] * 0x0001000100010001ULL,
        (long long)(uint16_t)sc[4] * 0x0001000100010001ULL
    );
    __m256i acc_cos = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_mullo_epi16(cm_lo, sc_lo), _mm256_loadu_si256((const __m256i *)(bs8 + 0))),
        _mm256_madd_epi16(_mm256_mullo_epi16(cm_hi, sc_hi), _mm256_loadu_si256((const __m256i *)(bs8 + 16)))
    );
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
        __m256i qb  = _mm256_loadu_si256((const __m256i *)(wb->qs + 32 * j));
        __m256i qlo = _mm256_and_si256(qb, low_mask);
        __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), low_mask);
        __m256i xlo = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j));
        __m256i xhi = _mm256_loadu_si256((const __m256i *)(xb->qs + 64 * j + 32));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, xlo), _mm256_set1_epi16((int16_t)sc[2 * j])));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, xhi), _mm256_set1_epi16((int16_t)sc[2 * j + 1])));
    }
    acc = _mm256_add_epi32(_mm256_add_epi32(acc, acc), acc_cos);
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s128);
#else
    (void)bs8;
    return block_dot_sq4_e8y_scalar_inner(wb, xb);
#endif
}

static inline int32_t block_dot_sq4_e8y_simd_inner(const block_sq4_e8y *wb, const block_q8_K_ref *xb) {
    int16_t bs8[32];
    compute_q8k_bsums8(xb, bs8);
    return block_dot_sq4_e8y_simd_with_bs8(wb, xb, bs8);
}

int sq_block_int_dot_sq4_e8y_scalar(const block_sq4_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot) {
    if (wb == NULL || xb == NULL || out_dot == NULL) return -1;
    *out_dot = block_dot_sq4_e8y_scalar_inner(wb, xb);
    return 0;
}

int sq_block_int_dot_sq4_e8y_simd(const block_sq4_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot) {
    if (wb == NULL || xb == NULL || out_dot == NULL) return -1;
    *out_dot = block_dot_sq4_e8y_simd_inner(wb, xb);
    return 0;
}

static inline int32_t block_dot_sq2_e8y_scalar_inner(const block_sq2_e8y *wb, const block_q8_K_ref *xb) {
    int32_t total = 0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t *q = wb->qs + 32 * half;
        for (int s = 0; s < 4; ++s) {
            int g0 = 8 * half + 2 * s;
            int g1 = g0 + 1;
            uint8_t b0 = wb->sc_cos[g0];
            uint8_t b1 = wb->sc_cos[g1];
            int32_t sc0 = (int32_t)(b0 & 0x3Fu);
            int32_t sc1 = (int32_t)(b1 & 0x3Fu);
            int c00 = (int)((b0 >> 6) & 1u), c01 = (int)((b0 >> 7) & 1u);
            int c10 = (int)((b1 >> 6) & 1u), c11 = (int)((b1 >> 7) & 1u);
            int32_t sub0 = 0, sub1 = 0;
            const int8_t *x0 = xb->qs + 128 * half + 32 * s;
            const int8_t *x1 = x0 + 16;
            for (int l = 0; l < 16; ++l) {
                int n0 = (int)((q[l]      >> (2 * s)) & 3u);
                int n1 = (int)((q[16 + l] >> (2 * s)) & 3u);
                sub0 += (2 * n0 + ((l < 8) ? c00 : c01) - 4) * (int32_t)x0[l];
                sub1 += (2 * n1 + ((l < 8) ? c10 : c11) - 4) * (int32_t)x1[l];
            }
            total += sc0 * sub0 + sc1 * sub1;
        }
    }
    return total;
}

static inline int32_t block_dot_sq2_e8y_simd_with_bs8(const block_sq2_e8y *wb, const block_q8_K_ref *xb, const int16_t bs8[32]) {
#if SQ_HAS_AVX2
    const __m256i mask2    = _mm256_set1_epi8(3);
    const __m256i mask_sc  = _mm256_set1_epi16(0x003F);
    const __m256i mask_b67 = _mm256_set1_epi32(0x00800040);
    const __m256i neg4_i16 = _mm256_set1_epi16(-4);
    const __m256i zero     = _mm256_setzero_si256();

    __m128i raw16 = _mm_loadu_si128((const __m128i *)wb->sc_cos);
    __m256i w_lo  = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(raw16, raw16));
    __m256i w_hi  = _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(raw16, raw16));
    __m256i sc_lo = _mm256_and_si256(w_lo, mask_sc);
    __m256i sc_hi = _mm256_and_si256(w_hi, mask_sc);
    __m256i cm_lo = _mm256_sub_epi16(neg4_i16, _mm256_cmpgt_epi16(_mm256_and_si256(w_lo, mask_b67), zero));
    __m256i cm_hi = _mm256_sub_epi16(neg4_i16, _mm256_cmpgt_epi16(_mm256_and_si256(w_hi, mask_b67), zero));

    __m256i acc_cos = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_mullo_epi16(sc_lo, cm_lo), _mm256_loadu_si256((const __m256i *)(bs8 + 0))),
        _mm256_madd_epi16(_mm256_mullo_epi16(sc_hi, cm_hi), _mm256_loadu_si256((const __m256i *)(bs8 + 16)))
    );
    __m256i acc = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        __m256i qb = _mm256_loadu_si256((const __m256i *)(wb->qs + 32 * half));
        const uint8_t *hsc = wb->sc_cos + 8 * half;
        for (int s = 0; s < 4; ++s) {
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(qb, 2 * s), mask2);
            __m256i x8 = _mm256_loadu_si256((const __m256i *)(xb->qs + 128 * half + 32 * s));
            __m128i slo = _mm_set1_epi16((int16_t)(hsc[2 * s] & 0x3Fu));
            __m128i shi = _mm_set1_epi16((int16_t)(hsc[2 * s + 1] & 0x3Fu));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x8), _mm256_set_m128i(shi, slo)));
        }
    }
    acc = _mm256_add_epi32(_mm256_add_epi32(acc, acc), acc_cos);
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s128);
#else
    (void)bs8;
    return block_dot_sq2_e8y_scalar_inner(wb, xb);
#endif
}

static inline int32_t block_dot_sq2_e8y_simd_inner(const block_sq2_e8y *wb, const block_q8_K_ref *xb) {
    int16_t bs8[32];
    compute_q8k_bsums8(xb, bs8);
    return block_dot_sq2_e8y_simd_with_bs8(wb, xb, bs8);
}

int sq_block_int_dot_sq2_e8y_scalar(const block_sq2_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot) {
    if (wb == NULL || xb == NULL || out_dot == NULL) return -1;
    *out_dot = block_dot_sq2_e8y_scalar_inner(wb, xb);
    return 0;
}

int sq_block_int_dot_sq2_e8y_simd(const block_sq2_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot) {
    if (wb == NULL || xb == NULL || out_dot == NULL) return -1;
    *out_dot = block_dot_sq2_e8y_simd_inner(wb, xb);
    return 0;
}

/* ============================================================================
 * Full Row-Major GEMV Kernels (Stock AVX2 Q4_K / Q2_K vs SQ4_E8K / SQ2_E8K)
 * ============================================================================ */

int sq_gemv_sq4_e8k_q8k(const block_sq4_e8k *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd) {
    if (!g_initialized && sq_e8k_init() != 0) {
        return -2;
    }
    if (W == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int r = 0; r < rows; ++r) {
        const block_sq4_e8k *row_b = W + (size_t)r * (size_t)n_sb;
        float row_sum = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            int32_t halves[2];
            if (use_simd) {
                sq_block_int_dot_sq4_e8k_simd(&row_b[sb], &x_q8[sb], halves);
            } else {
                sq_block_int_dot_sq4_e8k_scalar(&row_b[sb], &x_q8[sb], halves);
            }
            float d0 = sq_fp16_to_fp32(row_b[sb].d[0]);
            float d1 = sq_fp16_to_fp32(row_b[sb].d[1]);
            float xd = x_q8[sb].d;
            float t0 = (d0 * xd) * (float)halves[0];
            float t1 = (d1 * xd) * (float)halves[1];
            row_sum = row_sum + (t0 + t1);
        }
        y[r] = row_sum;
    }
    return 0;
}

int sq_gemv_sq2_e8k_q8k(const block_sq2_e8k *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd) {
    if (!g_initialized && sq_e8k_init() != 0) {
        return -2;
    }
    if (W == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int r = 0; r < rows; ++r) {
        const block_sq2_e8k *row_b = W + (size_t)r * (size_t)n_sb;
        float row_sum = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            int32_t halves[2];
            if (use_simd) {
                sq_block_int_dot_sq2_e8k_simd(&row_b[sb], &x_q8[sb], halves);
            } else {
                sq_block_int_dot_sq2_e8k_scalar(&row_b[sb], &x_q8[sb], halves);
            }
            float d0 = sq_fp16_to_fp32(row_b[sb].d[0]);
            float d1 = sq_fp16_to_fp32(row_b[sb].d[1]);
            float xd = x_q8[sb].d;
            float t0 = (d0 * xd) * (float)halves[0];
            float t1 = (d1 * xd) * (float)halves[1];
            row_sum = row_sum + (t0 + t1);
        }
        y[r] = row_sum;
    }
    return 0;
}

int sq_gemv_sq4_e8y_q8k(const block_sq4_e8y *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd) {
    if (W == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    if (use_simd) {
        int16_t stack_bs8[64 * 32];
        int16_t *bs8_all = (n_sb <= 64) ? stack_bs8 : (int16_t *)malloc((size_t)n_sb * 32u * sizeof(int16_t));
        if (bs8_all == NULL) return -2;
        for (int sb = 0; sb < n_sb; ++sb) {
            compute_q8k_bsums8(&x_q8[sb], bs8_all + 32 * sb);
        }
        for (int r = 0; r < rows; ++r) {
            const block_sq4_e8y *row_b = W + (size_t)r * (size_t)n_sb;
            float row_sum = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                int32_t dot = block_dot_sq4_e8y_simd_with_bs8(&row_b[sb], &x_q8[sb], bs8_all + 32 * sb);
                row_sum = row_sum + ((row_b[sb].d * x_q8[sb].d) * (float)dot);
            }
            y[r] = row_sum;
        }
        if (bs8_all != stack_bs8) free(bs8_all);
    } else {
        for (int r = 0; r < rows; ++r) {
            const block_sq4_e8y *row_b = W + (size_t)r * (size_t)n_sb;
            float row_sum = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                int32_t dot = block_dot_sq4_e8y_scalar_inner(&row_b[sb], &x_q8[sb]);
                row_sum = row_sum + ((row_b[sb].d * x_q8[sb].d) * (float)dot);
            }
            y[r] = row_sum;
        }
    }
    return 0;
}

int sq_gemv_sq2_e8y_q8k(const block_sq2_e8y *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd) {
    if (W == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    if (use_simd) {
        int16_t stack_bs8[64 * 32];
        int16_t *bs8_all = (n_sb <= 64) ? stack_bs8 : (int16_t *)malloc((size_t)n_sb * 32u * sizeof(int16_t));
        if (bs8_all == NULL) return -2;
        for (int sb = 0; sb < n_sb; ++sb) {
            compute_q8k_bsums8(&x_q8[sb], bs8_all + 32 * sb);
        }
        for (int r = 0; r < rows; ++r) {
            const block_sq2_e8y *row_b = W + (size_t)r * (size_t)n_sb;
            float row_sum = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                int32_t dot = block_dot_sq2_e8y_simd_with_bs8(&row_b[sb], &x_q8[sb], bs8_all + 32 * sb);
                row_sum = row_sum + ((row_b[sb].d * x_q8[sb].d) * (float)dot);
            }
            y[r] = row_sum;
        }
        if (bs8_all != stack_bs8) free(bs8_all);
    } else {
        for (int r = 0; r < rows; ++r) {
            const block_sq2_e8y *row_b = W + (size_t)r * (size_t)n_sb;
            float row_sum = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                int32_t dot = block_dot_sq2_e8y_scalar_inner(&row_b[sb], &x_q8[sb]);
                row_sum = row_sum + ((row_b[sb].d * x_q8[sb].d) * (float)dot);
            }
            y[r] = row_sum;
        }
    }
    return 0;
}
static void block_dot_q4k_q8k(const block_q4_K_ref *wb, const block_q8_K_ref *xb, int32_t *out_dot, int32_t *out_min_dot) {
    uint8_t sc[8], mn[8];
    unpack_q4k_scales_mins(wb->scales, sc, mn);

    int32_t min_sum = 0;
    for (int j = 0; j < 8; ++j) {
        int32_t bs32 = (int32_t)xb->bsums[2 * j] + (int32_t)xb->bsums[2 * j + 1];
        min_sum += (int32_t)mn[j] * bs32;
    }
    *out_min_dot = min_sum;

#if SQ_HAS_AVX2
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    __m256i acc32 = _mm256_setzero_si256();
    const uint8_t *q = wb->qs;
    const int8_t  *x = xb->qs;

    for (int j = 0; j < 4; ++j) {
        __m256i q_bytes = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
        __m256i q_lo    = _mm256_and_si256(q_bytes, low_mask);
        __m256i q_hi    = _mm256_and_si256(_mm256_srli_epi16(q_bytes, 4), low_mask);

        __m256i x_lo    = _mm256_loadu_si256((const __m256i *)(x + 64 * j));
        __m256i x_hi    = _mm256_loadu_si256((const __m256i *)(x + 64 * j + 32));

        __m256i p_lo    = _mm256_maddubs_epi16(q_lo, x_lo);
        __m256i p_hi    = _mm256_maddubs_epi16(q_hi, x_hi);

        __m256i s_lo    = _mm256_set1_epi16((int16_t)sc[2 * j]);
        __m256i s_hi    = _mm256_set1_epi16((int16_t)sc[2 * j + 1]);

        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_lo, s_lo));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_hi, s_hi));
    }

    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    *out_dot = _mm_cvtsi128_si32(sum128);
#else
    int32_t dot = 0;
    const uint8_t *q = wb->qs;
    const int8_t  *x = xb->qs;
    for (int j = 0; j < 4; ++j) {
        int32_t sub_lo = 0, sub_hi = 0;
        for (int l = 0; l < 32; ++l) {
            sub_lo += (int32_t)(q[32 * j + l] & 0x0Fu) * (int32_t)x[64 * j + l];
            sub_hi += (int32_t)(q[32 * j + l] >> 4)    * (int32_t)x[64 * j + 32 + l];
        }
        dot += (int32_t)sc[2 * j] * sub_lo + (int32_t)sc[2 * j + 1] * sub_hi;
    }
    *out_dot = dot;
#endif
}

int sq_gemv_q4k_q8k(const block_q4_K_ref *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols) {
    if (W == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int r = 0; r < rows; ++r) {
        const block_q4_K_ref *row_b = W + (size_t)r * (size_t)n_sb;
        float row_sum = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            int32_t dot = 0, min_dot = 0;
            block_dot_q4k_q8k(&row_b[sb], &x_q8[sb], &dot, &min_dot);
            float d    = sq_fp16_to_fp32(row_b[sb].d);
            float dmin = sq_fp16_to_fp32(row_b[sb].dmin);
            float xd   = x_q8[sb].d;
            float pos_t = (d * xd) * (float)dot;
            float min_t = (dmin * xd) * (float)min_dot;
            row_sum = row_sum + (pos_t - min_t);
        }
        y[r] = row_sum;
    }
    return 0;
}

/* Native AVX2 + Scalar Stock llama.cpp Q2_K x Q8_K GEMV Baseline (exact ggml_vec_dot_q2_K_q8_K math) */
static void block_dot_q2k_q8k(const block_q2_K_ref *wb, const block_q8_K_ref *xb, int32_t *out_dot, int32_t *out_min_dot) {
    int32_t min_sum = 0;
    for (int g = 0; g < 16; ++g) {
        min_sum += (int32_t)(wb->scales[g] >> 4) * (int32_t)xb->bsums[g];
    }
    *out_min_dot = min_sum;

#if SQ_HAS_AVX2
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    __m256i acc32 = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        __m256i q_bytes = _mm256_loadu_si256((const __m256i *)(wb->qs + 32 * half));
        const uint8_t *hsc = wb->scales + 8 * half;
        for (int s = 0; s < 4; ++s) {
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(q_bytes, 2 * s), mask2);
            __m256i x8 = _mm256_loadu_si256((const __m256i *)(xb->qs + 128 * half + 32 * s));
            __m256i p16 = _mm256_maddubs_epi16(q2, x8);
            __m128i s_lo = _mm_set1_epi16((int16_t)(hsc[2 * s] & 0x0Fu));
            __m128i s_hi = _mm_set1_epi16((int16_t)(hsc[2 * s + 1] & 0x0Fu));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p16, _mm256_set_m128i(s_hi, s_lo)));
        }
    }
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    *out_dot = _mm_cvtsi128_si32(sum128);
#else
    int32_t dot = 0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t *q = wb->qs + 32 * half;
        for (int s = 0; s < 4; ++s) {
            int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x0Fu);
            int32_t s1 = (int32_t)(wb->scales[8 * half + 2 * s + 1] & 0x0Fu);
            int32_t sub0 = 0, sub1 = 0;
            for (int l = 0; l < 16; ++l) {
                sub0 += (int32_t)((q[l]      >> (2 * s)) & 3u) * (int32_t)xb->qs[128 * half + 32 * s + l];
                sub1 += (int32_t)((q[16 + l] >> (2 * s)) & 3u) * (int32_t)xb->qs[128 * half + 32 * s + 16 + l];
            }
            dot += s0 * sub0 + s1 * sub1;
        }
    }
    *out_dot = dot;
#endif
}

int sq_gemv_q2k_q8k(const block_q2_K_ref *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols) {
    if (W == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0 || (cols % SQ_QK_K) != 0) {
        return -1;
    }
    int n_sb = cols / SQ_QK_K;
    for (int r = 0; r < rows; ++r) {
        const block_q2_K_ref *row_b = W + (size_t)r * (size_t)n_sb;
        float row_sum = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            int32_t dot = 0, min_dot = 0;
            block_dot_q2k_q8k(&row_b[sb], &x_q8[sb], &dot, &min_dot);
            float d    = sq_fp16_to_fp32(row_b[sb].d);
            float dmin = sq_fp16_to_fp32(row_b[sb].dmin);
            float xd   = x_q8[sb].d;
            float pos_t = (d * xd) * (float)dot;
            float min_t = (dmin * xd) * (float)min_dot;
            row_sum = row_sum + (pos_t - min_t);
        }
        y[r] = row_sum;
    }
    return 0;
}

/* ============================================================================
 * Zero-Bit (0.0000 bpw) Linear-RoPE Key-Bias Separation:
 *   RoPE_t(W_k h_t + b_k) == RoPE_t(W_k h_t) + RoPE_t(b_k)
 * ============================================================================ */

int sq_linear_rope_add_kbias(
    const float *k_sig,
    const float *k_bias,
    const float *cos_t,
    const float *sin_t,
    float *out_k,
    int n_kv_heads,
    int head_dim
) {
    if (k_sig == NULL || k_bias == NULL || cos_t == NULL || sin_t == NULL || out_k == NULL) {
        return -1;
    }
    if (n_kv_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return -2;
    }
    int half_d = head_dim / 2;
    for (int h = 0; h < n_kv_heads; ++h) {
        const float *ks = k_sig  + (size_t)h * (size_t)head_dim;
        const float *kb = k_bias + (size_t)h * (size_t)head_dim;
        float       *ko = out_k  + (size_t)h * (size_t)head_dim;
        for (int p = 0; p < half_d; ++p) {
            float c = cos_t[p];
            float s = sin_t[p];
            float ks0 = ks[2 * p], ks1 = ks[2 * p + 1];
            float kb0 = kb[2 * p], kb1 = kb[2 * p + 1];
            float r_sig0 = (ks0 * c) - (ks1 * s);
            float r_sig1 = (ks0 * s) + (ks1 * c);
            float r_bia0 = (kb0 * c) - (kb1 * s);
            float r_bia1 = (kb0 * s) + (kb1 * c);
            ko[2 * p]     = r_sig0 + r_bia0;
            ko[2 * p + 1] = r_sig1 + r_bia1;
        }
    }
    return 0;
}

/* ============================================================================
 * End-to-End Single-Token Decode Tile Benchmark Helpers (Includes Activation Prep!)
 * ============================================================================ */

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

double sq_bench_gemv_q4k_us(
    const block_q4_K_ref *W, const float *x, float *y, block_q8_K_ref *scratch_q8,
    int rows, int cols, int warmup, int trials
) {
    if (trials <= 0 || warmup < 0) return -1.0;
    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (samples == NULL) return -1.0;
    for (int i = 0; i < warmup; ++i) {
        sq_quantize_row_q8k(x, scratch_q8, cols);
        sq_gemv_q4k_q8k(W, scratch_q8, y, rows, cols);
    }
    for (int t = 0; t < trials; ++t) {
        uint64_t t0 = sq_now_ns();
        sq_quantize_row_q8k(x, scratch_q8, cols);
        sq_gemv_q4k_q8k(W, scratch_q8, y, rows, cols);
        uint64_t t1 = sq_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }
    qsort(samples, (size_t)trials, sizeof(double), cmp_double);
    double med = samples[trials / 2];
    free(samples);
    return med;
}

double sq_bench_gemv_sq4_us(
    const block_sq4_e8k *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8,
    int rows, int cols, int warmup, int trials
) {
    if (!g_initialized && sq_e8k_init() != 0) return -2.0;
    if (trials <= 0 || warmup < 0) return -1.0;
    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (samples == NULL) return -1.0;
    for (int i = 0; i < warmup; ++i) {
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq4_e8k_q8k(W, scratch_q8, y, rows, cols, 1);
    }
    for (int t = 0; t < trials; ++t) {
        uint64_t t0 = sq_now_ns();
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq4_e8k_q8k(W, scratch_q8, y, rows, cols, 1);
        uint64_t t1 = sq_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }
    qsort(samples, (size_t)trials, sizeof(double), cmp_double);
    double med = samples[trials / 2];
    free(samples);
    return med;
}

double sq_bench_gemv_q2k_us(
    const block_q2_K_ref *W, const float *x, float *y, block_q8_K_ref *scratch_q8,
    int rows, int cols, int warmup, int trials
) {
    if (trials <= 0 || warmup < 0) return -1.0;
    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (samples == NULL) return -1.0;
    for (int i = 0; i < warmup; ++i) {
        sq_quantize_row_q8k(x, scratch_q8, cols);
        sq_gemv_q2k_q8k(W, scratch_q8, y, rows, cols);
    }
    for (int t = 0; t < trials; ++t) {
        uint64_t t0 = sq_now_ns();
        sq_quantize_row_q8k(x, scratch_q8, cols);
        sq_gemv_q2k_q8k(W, scratch_q8, y, rows, cols);
        uint64_t t1 = sq_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }
    qsort(samples, (size_t)trials, sizeof(double), cmp_double);
    double med = samples[trials / 2];
    free(samples);
    return med;
}

double sq_bench_gemv_sq2_us(
    const block_sq2_e8k *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8,
    int rows, int cols, int warmup, int trials
) {
    if (!g_initialized && sq_e8k_init() != 0) return -2.0;
    if (trials <= 0 || warmup < 0) return -1.0;
    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (samples == NULL) return -1.0;
    for (int i = 0; i < warmup; ++i) {
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq2_e8k_q8k(W, scratch_q8, y, rows, cols, 1);
    }
    for (int t = 0; t < trials; ++t) {
        uint64_t t0 = sq_now_ns();
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq2_e8k_q8k(W, scratch_q8, y, rows, cols, 1);
        uint64_t t1 = sq_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }
    qsort(samples, (size_t)trials, sizeof(double), cmp_double);
    double med = samples[trials / 2];
    free(samples);
    return med;
}

double sq_bench_gemv_sq4y_us(
    const block_sq4_e8y *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8,
    int rows, int cols, int warmup, int trials
) {
    if (trials <= 0 || warmup < 0) return -1.0;
    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (samples == NULL) return -1.0;
    for (int i = 0; i < warmup; ++i) {
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq4_e8y_q8k(W, scratch_q8, y, rows, cols, 1);
    }
    for (int t = 0; t < trials; ++t) {
        uint64_t t0 = sq_now_ns();
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq4_e8y_q8k(W, scratch_q8, y, rows, cols, 1);
        uint64_t t1 = sq_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }
    qsort(samples, (size_t)trials, sizeof(double), cmp_double);
    double med = samples[trials / 2];
    free(samples);
    return med;
}

double sq_bench_gemv_sq2y_us(
    const block_sq2_e8y *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8,
    int rows, int cols, int warmup, int trials
) {
    if (trials <= 0 || warmup < 0) return -1.0;
    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (samples == NULL) return -1.0;
    for (int i = 0; i < warmup; ++i) {
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq2_e8y_q8k(W, scratch_q8, y, rows, cols, 1);
    }
    for (int t = 0; t < trials; ++t) {
        uint64_t t0 = sq_now_ns();
        sq_dual_turn_and_quantize_q8k(x, inv_cs, scratch_q8, cols);
        sq_gemv_sq2_e8y_q8k(W, scratch_q8, y, rows, cols, 1);
        uint64_t t1 = sq_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }
    qsort(samples, (size_t)trials, sizeof(double), cmp_double);
    double med = samples[trials / 2];
    free(samples);
    return med;
}
