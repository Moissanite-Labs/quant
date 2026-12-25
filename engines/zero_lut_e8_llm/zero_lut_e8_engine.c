/*
 * zero_lut_e8_engine.c
 * Standalone C11 Equal-Byte Zero-LUT Register-Direct Gosset E8 Transformer Runtime & LDLQ Encoder
 *
 * Compile:
 *   gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -pthread \
 *       -shared -fPIC zero_lut_e8_engine.c -o libzero_lut_e8.so -lm
 */

#define _POSIX_C_SOURCE 200809L

#include "zero_lut_e8_engine.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
#include <immintrin.h>
#define ZL_HAS_AVX512_VNNI 1
#else
#define ZL_HAS_AVX512_VNNI 0
#endif

int zl_has_avx512_vnni(void) {
    return ZL_HAS_AVX512_VNNI;
}

static inline uint64_t zl_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ============================================================================
 * Portable Bit-Exact IEEE-754 binary16 <-> binary32
 * ============================================================================ */

float zl_fp16_to_fp32(uint16_t h) {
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

uint16_t zl_fp32_to_fp16(float f) {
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
        uint32_t shift    = (uint32_t)(14 - exp);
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

size_t zl_row_stride_bytes(int fmt, int cols) {
    if (cols <= 0) return 0;
    size_t nb = (size_t)((cols + 255) / 256);
    switch (fmt) {
        case ZL_FMT_INT2_WS: return (size_t)(cols / 4) + sizeof(float);
        case ZL_FMT_Q2_K:    return nb * sizeof(block_q2_K_ref);
        case ZL_FMT_SQ2_E8Y: return nb * sizeof(block_sq2_e8y);
        case ZL_FMT_Q4_K:    return nb * sizeof(block_q4_K_ref);
        case ZL_FMT_SQ4_E8Y: return nb * sizeof(block_sq4_e8y);
        default:             return 0;
    }
}

/* ============================================================================
 * Activation Orthogonal Turns (H_8 D_a^-1 and Right H128/H64) + Q8_K Quantizer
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

static void rht128_tail64_f32(float *y, const float *x, const float *signs, int cols) {
    for (int i = 0; i < cols; ++i) {
        y[i] = (signs != NULL) ? (x[i] * signs[i]) : x[i];
    }
    /* 6 stages (1, 2, 4, 8, 16, 32) across all 64-element blocks */
    for (int base = 0; base < cols; base += 64) {
        float *blk = y + base;
        for (int d = 1; d < 64; d <<= 1) {
            for (int i = 0; i < 64; i += (d << 1)) {
                for (int j = 0; j < d; ++j) {
                    float u = blk[i + j];
                    float v = blk[i + j + d];
                    blk[i + j]     = u + v;
                    blk[i + j + d] = u - v;
                }
            }
        }
    }
    /* Final 128-wide butterfly on full 128-element pairs, 64-wide scale on odd tail */
    const float norm128 = 0.08838834764831845f; /* 1 / sqrt(128) */
    const float norm64  = 0.125f;               /* 1 / sqrt(64)  */
    int full128 = (cols / 128) * 128;
    for (int base = 0; base < full128; base += 128) {
        float *blk = y + base;
        for (int j = 0; j < 64; ++j) {
            float u = blk[j];
            float v = blk[j + 64];
            blk[j]      = (u + v) * norm128;
            blk[j + 64] = (u - v) * norm128;
        }
    }
    for (int i = full128; i < cols; ++i) {
        y[i] = y[i] * norm64;
    }
}

static void quantize_block_256_q8k(const float x256[256], block_q8_K_ref *out) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) {
        float a = fabsf(x256[i]);
        if (a > amax) {
            amax = a;
        }
    }
    if (!(amax > 0.0f)) {
        out->d = 0.0f;
        memset(out->qs, 0, sizeof(out->qs));
        memset(out->bsums, 0, sizeof(out->bsums));
        return;
    }
    double step = (double)amax / 127.0;
    out->d = amax / 127.0f;
    for (int g = 0; g < 16; ++g) {
        int16_t bsum = 0;
        for (int j = 0; j < 16; ++j) {
            double scaled = (double)x256[16 * g + j] / step;
            long   q      = lrint(scaled);
            if (q > 127L)  q = 127L;
            if (q < -127L) q = -127L;
            out->qs[16 * g + j] = (int8_t)q;
            bsum = (int16_t)(bsum + (int16_t)q);
        }
        out->bsums[g] = bsum;
    }
}

int zl_turn_and_quantize_q8k(
    const float    *x,
    const float    *aux_vec,
    int             turn_mode,
    int             cols,
    block_q8_K_ref *out_q8,
    float          *out_rotated_opt
) {
    if (x == NULL || out_q8 == NULL || cols <= 0 || (cols % 8) != 0) {
        return -1;
    }
    if (turn_mode == ZL_TURN_RHT128 && (cols % 64) != 0) {
        return -2;
    }
    int nb = (cols + 255) / 256;
    int padded = nb * 256;
    float stack_buf[4096];
    float *buf = (padded <= 4096) ? stack_buf : (float *)malloc((size_t)padded * sizeof(float));
    if (buf == NULL) return -3;

    if (turn_mode == ZL_TURN_NONE) {
        memcpy(buf, x, (size_t)cols * sizeof(float));
    } else if (turn_mode == ZL_TURN_DA_H8) {
        if (aux_vec != NULL) {
            for (int i = 0; i < cols; ++i) {
                buf[i] = x[i] * aux_vec[i];
            }
        } else {
            memcpy(buf, x, (size_t)cols * sizeof(float));
        }
        for (int b = 0; b < cols; b += 8) {
            fwht8_ortho_f32(buf + b);
        }
    } else if (turn_mode == ZL_TURN_RHT128) {
        rht128_tail64_f32(buf, x, aux_vec, cols);
    } else {
        if (buf != stack_buf) free(buf);
        return -4;
    }

    if (padded > cols) {
        memset(buf + cols, 0, (size_t)(padded - cols) * sizeof(float));
    }
    if (out_rotated_opt != NULL) {
        memcpy(out_rotated_opt, buf, (size_t)cols * sizeof(float));
    }
    for (int sb = 0; sb < nb; ++sb) {
        quantize_block_256_q8k(buf + 256 * sb, &out_q8[sb]);
    }
    if (buf != stack_buf) free(buf);
    return 0;
}

/* ============================================================================
 * Dequantizers & Strict Gosset 2E_8 Parity Audit
 * ============================================================================ */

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

static inline void pack_q4k_scales_mins(const uint8_t sc[8], const uint8_t mn[8], uint8_t packed[12]) {
    for (int j = 0; j < 4; ++j) {
        packed[j]     = (uint8_t)((sc[j] & 63u) | (((sc[j + 4] >> 4) & 3u) << 6));
        packed[j + 4] = (uint8_t)((mn[j] & 63u) | (((mn[j + 4] >> 4) & 3u) << 6));
        packed[j + 8] = (uint8_t)((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
    }
}

int zl_dequantize_matrix(
    int            fmt,
    const uint8_t *data,
    int            rows,
    int            cols,
    float         *out_f32
) {
    if (data == NULL || out_f32 == NULL || rows <= 0 || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    size_t row_b = zl_row_stride_bytes(fmt, cols);
    if (row_b == 0) return -2;

    float tmp256[256];
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rp = data + (size_t)r * row_b;
        float *dst_row = out_f32 + (size_t)r * (size_t)cols;

        if (fmt == ZL_FMT_INT2_WS) {
            if ((cols % 4) != 0) return -3;
            float sc = 0.0f;
            memcpy(&sc, rp + (cols / 4), sizeof(float));
            for (int j = 0; j < cols; ++j) {
                int q = (int)((rp[j >> 2] >> (2 * (j & 3))) & 3u);
                dst_row[j] = (float)(2 * q - 3) * sc;
            }
            continue;
        }

        for (int sb = 0; sb < nb; ++sb) {
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            float *dst = (valid == 256) ? (dst_row + 256 * sb) : tmp256;

            if (fmt == ZL_FMT_Q2_K) {
                const block_q2_K_ref *b = ((const block_q2_K_ref *)rp) + sb;
                float d    = zl_fp16_to_fp32(b->d);
                float dmin = zl_fp16_to_fp32(b->dmin);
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
            } else if (fmt == ZL_FMT_SQ2_E8Y) {
                const block_sq2_e8y *b = ((const block_sq2_e8y *)rp) + sb;
                float d = b->d;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t *q = b->qs + 32 * half;
                    for (int s = 0; s < 4; ++s) {
                        int g0 = 8 * half + 2 * s;
                        int g1 = g0 + 1;
                        uint8_t b0 = b->sc_cos[g0];
                        uint8_t b1 = b->sc_cos[g1];
                        float d0 = d * (float)(b0 & 0x3Fu);
                        float d1 = d * (float)(b1 & 0x3Fu);
                        int c00 = (int)((b0 >> 6) & 1u), c01 = (int)((b0 >> 7) & 1u);
                        int c10 = (int)((b1 >> 6) & 1u), c11 = (int)((b1 >> 7) & 1u);
                        for (int l = 0; l < 16; ++l) {
                            int n0 = (int)((q[l]      >> (2 * s)) & 3u);
                            int n1 = (int)((q[16 + l] >> (2 * s)) & 3u);
                            dst[128 * half + 32 * s + l]      = d0 * (float)(2 * n0 + ((l < 8) ? c00 : c01) - 4);
                            dst[128 * half + 32 * s + 16 + l] = d1 * (float)(2 * n1 + ((l < 8) ? c10 : c11) - 4);
                        }
                    }
                }
            } else if (fmt == ZL_FMT_Q4_K) {
                const block_q4_K_ref *b = ((const block_q4_K_ref *)rp) + sb;
                float d    = zl_fp16_to_fp32(b->d);
                float dmin = zl_fp16_to_fp32(b->dmin);
                uint8_t sc[8], mn[8];
                unpack_q4k_scales_mins(b->scales, sc, mn);
                const uint8_t *q = b->qs;
                for (int j = 0; j < 4; ++j) {
                    float d1 = d * (float)sc[2 * j],     m1 = dmin * (float)mn[2 * j];
                    float d2 = d * (float)sc[2 * j + 1], m2 = dmin * (float)mn[2 * j + 1];
                    for (int l = 0; l < 32; ++l) {
                        dst[64 * j + l]      = d1 * (float)(q[32 * j + l] & 0x0Fu) - m1;
                        dst[64 * j + 32 + l] = d2 * (float)(q[32 * j + l] >> 4)    - m2;
                    }
                }
            } else if (fmt == ZL_FMT_SQ4_E8Y) {
                const block_sq4_e8y *b = ((const block_sq4_e8y *)rp) + sb;
                float d = b->d;
                uint32_t cosets = b->cosets;
                for (int j = 0; j < 4; ++j) {
                    float d_lo = d * (float)b->scales[2 * j];
                    float d_hi = d * (float)b->scales[2 * j + 1];
                    const uint8_t *q = b->qs + 32 * j;
                    for (int l = 0; l < 32; ++l) {
                        int c_lo = (int)((cosets >> (8 * j + (l >> 3))) & 1u);
                        int c_hi = (int)((cosets >> (8 * j + 4 + (l >> 3))) & 1u);
                        dst[64 * j + l]      = d_lo * (float)(2 * (int)(q[l] & 0x0Fu) + c_lo - 16);
                        dst[64 * j + 32 + l] = d_hi * (float)(2 * (int)(q[l] >> 4)    + c_hi - 16);
                    }
                }
            }

            if (valid < 256) {
                memcpy(dst_row + 256 * sb, tmp256, (size_t)valid * sizeof(float));
            }
        }
    }
    return 0;
}

int zl_verify_e8_parity(
    int            fmt,
    const uint8_t *data,
    int            rows,
    int            cols
) {
    if (data == NULL || rows <= 0 || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    if (fmt == ZL_FMT_SQ2_E8Y) {
        const block_sq2_e8y *all = (const block_sq2_e8y *)data;
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < nb; ++sb) {
                const block_sq2_e8y *b = &all[(size_t)r * (size_t)nb + (size_t)sb];
                if (!isfinite(b->d)) return -2;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t *q = b->qs + 32 * half;
                    for (int s = 0; s < 4; ++s) {
                        for (int blk = 0; blk < 4; ++blk) {
                            int sum_n = 0;
                            for (int k = 0; k < 8; ++k) {
                                sum_n += (int)((q[8 * blk + k] >> (2 * s)) & 3u);
                            }
                            if ((sum_n & 1) != 0) return -3;
                        }
                    }
                }
            }
        }
        return 0;
    } else if (fmt == ZL_FMT_SQ4_E8Y) {
        const block_sq4_e8y *all = (const block_sq4_e8y *)data;
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < nb; ++sb) {
                const block_sq4_e8y *b = &all[(size_t)r * (size_t)nb + (size_t)sb];
                if (!isfinite(b->d)) return -2;
                for (int j = 0; j < 4; ++j) {
                    const uint8_t *q = b->qs + 32 * j;
                    for (int m = 0; m < 4; ++m) {
                        int sum_lo = 0, sum_hi = 0;
                        for (int k = 0; k < 8; ++k) {
                            uint8_t byte_v = q[8 * m + k];
                            sum_lo += (int)(byte_v & 0x0Fu);
                            sum_hi += (int)(byte_v >> 4);
                        }
                        if (((sum_lo & 1) != 0) || ((sum_hi & 1) != 0)) return -3;
                    }
                }
            }
        }
        return 0;
    }
    return -4;
}

/* ============================================================================
 * Fast Nearest-2E_8 Box Decoder & Parallel Quantizers (Direct + 8-col LDLQ)
 * ============================================================================ */

static inline double decode_e8_box_8d(
    const float x8[8],
    float       dg,
    int         n_lev,
    const float L8[64], /* optional 8x8 lower-triangular Cholesky block, or NULL */
    int        *out_c,
    uint8_t     out_n[8],
    float       out_w_hat[8]
) {
    if (!(dg > 0.0f)) {
        *out_c = 0;
        uint8_t mid = (uint8_t)(n_lev / 2);
        for (int k = 0; k < 8; ++k) {
            out_n[k]     = mid;
            out_w_hat[k] = 0.0f;
        }
        return 0.0;
    }
    double inv_2d = 1.0 / (2.0 * (double)dg);
    double half   = 0.5 * (double)n_lev;
    double best_loss = 1e300;
    int    best_c    = 0;
    uint8_t best_n[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int c = 0; c <= 1; ++c) {
        double shift = half - 0.5 * (double)c;
        int n[8];
        int sum_n = 0;
        for (int k = 0; k < 8; ++k) {
            double yk = (double)x8[k] * inv_2d;
            long   nk = lrint(yk + shift);
            if (nk < 0L) nk = 0L;
            if (nk >= (long)n_lev) nk = (long)(n_lev - 1);
            n[k] = (int)nk;
            sum_n += n[k];
        }
        if ((sum_n & 1) != 0) {
            int    bk = 0, bcand = n[0];
            double bdelta = 1e300;
            for (int k = 0; k < 8; ++k) {
                double yk = (double)x8[k] * inv_2d;
                double cur_d = yk - ((double)n[k] - shift);
                double ce = cur_d * cur_d;
                for (int step = -1; step <= 1; step += 2) {
                    int cand = n[k] + step;
                    if (cand >= 0 && cand < n_lev) {
                        double cd = yk - ((double)cand - shift);
                        double delta = cd * cd - ce;
                        if (delta < bdelta) {
                            bdelta = delta;
                            bk     = k;
                            bcand  = cand;
                        }
                    }
                }
            }
            n[bk] = bcand;
        }

        double loss = 0.0;
        if (L8 == NULL) {
            for (int k = 0; k < 8; ++k) {
                float wh = dg * (float)(2 * n[k] + c - n_lev);
                double diff = (double)x8[k] - (double)wh;
                loss += diff * diff;
            }
        } else {
            double diff[8];
            for (int k = 0; k < 8; ++k) {
                float wh = dg * (float)(2 * n[k] + c - n_lev);
                diff[k] = (double)x8[k] - (double)wh;
            }
            /* ||diff * L8||_2^2 where L8 is lower-triangular [row, col] */
            for (int col = 0; col < 8; ++col) {
                double acc = 0.0;
                for (int row = col; row < 8; ++row) {
                    acc += diff[row] * (double)L8[row * 8 + col];
                }
                loss += acc * acc;
            }
        }
        if (loss < best_loss) {
            best_loss = loss;
            best_c    = c;
            for (int k = 0; k < 8; ++k) best_n[k] = (uint8_t)n[k];
        }
    }

    *out_c = best_c;
    for (int k = 0; k < 8; ++k) {
        out_n[k]     = best_n[k];
        out_w_hat[k] = dg * (float)(2 * (int)best_n[k] + best_c - n_lev);
    }
    return best_loss;
}

static void fit_ls_group(const float *x, int n_elem, int q_max, float *out_scale, float *out_offset) {
    float xmin = 0.0f, xmax = 0.0f;
    double sx = 0.0;
    for (int i = 0; i < n_elem; ++i) {
        float v = x[i];
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
        sx += (double)v;
    }
    float offset = -xmin;
    float scale  = (xmax + offset) / (float)q_max;

    for (int it = 0; it < 2; ++it) {
        double sq = 0.0, sqq = 0.0, sqx = 0.0;
        for (int i = 0; i < n_elem; ++i) {
            double q = 0.0;
            if (scale > 0.0f) {
                q = (double)lrint(((double)x[i] + (double)offset) / (double)scale);
                if (q < 0.0) q = 0.0;
                if (q > (double)q_max) q = (double)q_max;
            }
            sq  += q;
            sqq += q * q;
            sqx += q * (double)x[i];
        }
        double det = (double)n_elem * sqq - sq * sq;
        float slope = scale;
        if (det > 0.0) {
            slope = (float)(((double)n_elem * sqx - sq * sx) / det);
        }
        float off = (float)(((double)slope * sq - sx) / (double)n_elem);
        if (off < 0.0f && sqq > 0.0) {
            slope = (float)(sqx / sqq);
        }
        scale  = (slope > 0.0f) ? slope : 0.0f;
        offset = (off > 0.0f) ? off : 0.0f;
    }
    *out_scale  = scale;
    *out_offset = offset;
}

int zl_quantize_q2k_ls(const float *W, int rows, int cols, uint8_t *out_bytes) {
    if (W == NULL || out_bytes == NULL || rows <= 0 || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    block_q2_K_ref *all = (block_q2_K_ref *)out_bytes;

    for (int r = 0; r < rows; ++r) {
        const float *w_row = W + (size_t)r * (size_t)cols;
        for (int sb = 0; sb < nb; ++sb) {
            float blk[256];
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            memcpy(blk, w_row + 256 * sb, (size_t)valid * sizeof(float));
            if (valid < 256) memset(blk + valid, 0, (size_t)(256 - valid) * sizeof(float));

            float sc_raw[16], off_raw[16];
            float max_sc = 0.0f, max_off = 0.0f;
            for (int g = 0; g < 16; ++g) {
                fit_ls_group(blk + 16 * g, 16, 3, &sc_raw[g], &off_raw[g]);
                if (sc_raw[g] > max_sc) max_sc = sc_raw[g];
                if (off_raw[g] > max_off) max_off = off_raw[g];
            }
            uint16_t d_h    = zl_fp32_to_fp16(max_sc / 15.0f);
            uint16_t dmin_h = zl_fp32_to_fp16(max_off / 15.0f);
            float d_f    = zl_fp16_to_fp32(d_h);
            float dmin_f = zl_fp16_to_fp32(dmin_h);

            block_q2_K_ref *b = &all[(size_t)r * (size_t)nb + (size_t)sb];
            b->d    = d_h;
            b->dmin = dmin_h;
            uint8_t q_codes[256];
            for (int g = 0; g < 16; ++g) {
                long qs = (d_f > 0.0f) ? lrint((double)sc_raw[g] / (double)d_f) : 0L;
                long qm = (dmin_f > 0.0f) ? lrint((double)off_raw[g] / (double)dmin_f) : 0L;
                if (qs < 0L) qs = 0L;
                if (qs > 15L) qs = 15L;
                if (qm < 0L) qm = 0L;
                if (qm > 15L) qm = 15L;
                b->scales[g] = (uint8_t)((qs & 0x0FL) | ((qm & 0x0FL) << 4));
                float dg = d_f * (float)qs;
                float mg = dmin_f * (float)qm;
                for (int l = 0; l < 16; ++l) {
                    long qc = (dg > 0.0f) ? lrint(((double)blk[16 * g + l] + (double)mg) / (double)dg) : 0L;
                    if (qc < 0L) qc = 0L;
                    if (qc > 3L) qc = 3L;
                    q_codes[16 * g + l] = (uint8_t)qc;
                }
            }
            memset(b->qs, 0, sizeof(b->qs));
            for (int half = 0; half < 2; ++half) {
                for (int s = 0; s < 4; ++s) {
                    for (int l = 0; l < 32; ++l) {
                        b->qs[32 * half + l] |= (uint8_t)((q_codes[128 * half + 32 * s + l] & 3u) << (2 * s));
                    }
                }
            }
        }
    }
    return 0;
}

int zl_quantize_q4k_ls(const float *W, int rows, int cols, uint8_t *out_bytes) {
    if (W == NULL || out_bytes == NULL || rows <= 0 || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    block_q4_K_ref *all = (block_q4_K_ref *)out_bytes;

    for (int r = 0; r < rows; ++r) {
        const float *w_row = W + (size_t)r * (size_t)cols;
        for (int sb = 0; sb < nb; ++sb) {
            float blk[256];
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            memcpy(blk, w_row + 256 * sb, (size_t)valid * sizeof(float));
            if (valid < 256) memset(blk + valid, 0, (size_t)(256 - valid) * sizeof(float));

            float sc_raw[8], off_raw[8];
            float max_sc = 0.0f, max_off = 0.0f;
            for (int g = 0; g < 8; ++g) {
                fit_ls_group(blk + 32 * g, 32, 15, &sc_raw[g], &off_raw[g]);
                if (sc_raw[g] > max_sc) max_sc = sc_raw[g];
                if (off_raw[g] > max_off) max_off = off_raw[g];
            }
            uint16_t d_h    = zl_fp32_to_fp16(max_sc / 63.0f);
            uint16_t dmin_h = zl_fp32_to_fp16(max_off / 63.0f);
            float d_f    = zl_fp16_to_fp32(d_h);
            float dmin_f = zl_fp16_to_fp32(dmin_h);

            block_q4_K_ref *b = &all[(size_t)r * (size_t)nb + (size_t)sb];
            b->d    = d_h;
            b->dmin = dmin_h;
            uint8_t q_sc[8], q_mn[8], q_codes[256];
            for (int g = 0; g < 8; ++g) {
                long qs = (d_f > 0.0f) ? lrint((double)sc_raw[g] / (double)d_f) : 0L;
                long qm = (dmin_f > 0.0f) ? lrint((double)off_raw[g] / (double)dmin_f) : 0L;
                if (qs < 0L) qs = 0L;
                if (qs > 63L) qs = 63L;
                if (qm < 0L) qm = 0L;
                if (qm > 63L) qm = 63L;
                q_sc[g] = (uint8_t)qs;
                q_mn[g] = (uint8_t)qm;
                float dg = d_f * (float)qs;
                float mg = dmin_f * (float)qm;
                for (int l = 0; l < 32; ++l) {
                    long qc = (dg > 0.0f) ? lrint(((double)blk[32 * g + l] + (double)mg) / (double)dg) : 0L;
                    if (qc < 0L) qc = 0L;
                    if (qc > 15L) qc = 15L;
                    q_codes[32 * g + l] = (uint8_t)qc;
                }
            }
            pack_q4k_scales_mins(q_sc, q_mn, b->scales);
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 32; ++l) {
                    b->qs[32 * j + l] = (uint8_t)((q_codes[64 * j + l] & 0x0Fu) | ((q_codes[64 * j + 32 + l] & 0x0Fu) << 4));
                }
            }
        }
    }
    return 0;
}

static void estimate_sq2y_raw_scales(const float blk[256], float raw_d[16]) {
    static const float alphas[7] = {0.72f, 0.80f, 0.88f, 0.96f, 1.04f, 1.12f, 1.22f};
    for (int g = 0; g < 16; ++g) {
        const float *xg = blk + 16 * g;
        float am = 0.0f;
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(xg[i]);
            if (a > am) am = a;
        }
        if (!(am > 0.0f)) {
            raw_d[g] = 0.0f;
            continue;
        }
        float best_d = am / 3.5f;
        double best_err = 1e300;
        int c_tmp;
        uint8_t n_tmp[8];
        float wh_tmp[8];
        for (int ai = 0; ai < 7; ++ai) {
            float dg = (am * alphas[ai]) / 3.5f;
            double err = decode_e8_box_8d(xg + 0, dg, 4, NULL, &c_tmp, n_tmp, wh_tmp)
                       + decode_e8_box_8d(xg + 8, dg, 4, NULL, &c_tmp, n_tmp, wh_tmp);
            /* 1-step conditional LS scale check */
            if (err < best_err) {
                best_err = err;
                best_d   = dg;
            }
        }
        raw_d[g] = best_d;
    }
}

static void estimate_sq4y_raw_scales(const float blk[256], float raw_d[8]) {
    static const float alphas[6] = {0.82f, 0.89f, 0.95f, 1.00f, 1.05f, 1.11f};
    for (int g = 0; g < 8; ++g) {
        const float *xg = blk + 32 * g;
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(xg[i]);
            if (a > am) am = a;
        }
        if (!(am > 0.0f)) {
            raw_d[g] = 0.0f;
            continue;
        }
        float best_d = am / 15.5f;
        double best_err = 1e300;
        int c_tmp;
        uint8_t n_tmp[8];
        float wh_tmp[8];
        for (int ai = 0; ai < 6; ++ai) {
            float dg = (am * alphas[ai]) / 15.5f;
            double err = 0.0;
            for (int m = 0; m < 4; ++m) {
                err += decode_e8_box_8d(xg + 8 * m, dg, 16, NULL, &c_tmp, n_tmp, wh_tmp);
            }
            if (err < best_err) {
                best_err = err;
                best_d   = dg;
            }
        }
        raw_d[g] = best_d;
    }
}

static void pack_crumbs_sq2y(const uint8_t crumbs[16][16], uint8_t qs[64]) {
    memset(qs, 0, 64);
    for (int half = 0; half < 2; ++half) {
        uint8_t *qh = qs + 32 * half;
        for (int s = 0; s < 4; ++s) {
            int g0 = 8 * half + 2 * s;
            int g1 = g0 + 1;
            for (int l = 0; l < 16; ++l) {
                qh[l]      |= (uint8_t)((crumbs[g0][l] & 3u) << (2 * s));
                qh[16 + l] |= (uint8_t)((crumbs[g1][l] & 3u) << (2 * s));
            }
        }
    }
}

int zl_quantize_sq2_e8y_direct(const float *W_rot, int rows, int cols, uint8_t *out_bytes) {
    if (W_rot == NULL || out_bytes == NULL || rows <= 0 || cols <= 0 || (cols % 8) != 0) return -1;
    int nb = (cols + 255) / 256;
    block_sq2_e8y *all = (block_sq2_e8y *)out_bytes;

    for (int r = 0; r < rows; ++r) {
        const float *w_row = W_rot + (size_t)r * (size_t)cols;
        for (int sb = 0; sb < nb; ++sb) {
            float blk[256];
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            memcpy(blk, w_row + 256 * sb, (size_t)valid * sizeof(float));
            if (valid < 256) memset(blk + valid, 0, (size_t)(256 - valid) * sizeof(float));

            float raw_d[16];
            estimate_sq2y_raw_scales(blk, raw_d);
            float d_max = 0.0f;
            for (int g = 0; g < 16; ++g) {
                if (raw_d[g] > d_max) d_max = raw_d[g];
            }
            float dsup = (d_max > 0.0f) ? (d_max / 60.0f) : 0.0f;

            block_sq2_e8y *b = &all[(size_t)r * (size_t)nb + (size_t)sb];
            b->d = dsup;
            uint8_t crumbs[16][16];
            for (int g = 0; g < 16; ++g) {
                const float *xg = blk + 16 * g;
                if (!(dsup > 0.0f) || !(raw_d[g] > 0.0f)) {
                    b->sc_cos[g] = 0;
                    for (int i = 0; i < 16; ++i) crumbs[g][i] = 2u;
                    continue;
                }
                int sc_center = (int)lrint((double)raw_d[g] / (double)dsup);
                int best_sc = 0, best_c0 = 0, best_c1 = 0;
                uint8_t best_n0[8] = {2,2,2,2,2,2,2,2}, best_n1[8] = {2,2,2,2,2,2,2,2};
                double best_err = 1e300;
                for (int dsc = -3; dsc <= 3; ++dsc) {
                    int sc = sc_center + dsc;
                    if (sc < 1) sc = 1;
                    if (sc > 63) sc = 63;
                    float dg = dsup * (float)sc;
                    int c0, c1;
                    uint8_t n0[8], n1[8];
                    float wh0[8], wh1[8];
                    double err = decode_e8_box_8d(xg + 0, dg, 4, NULL, &c0, n0, wh0)
                               + decode_e8_box_8d(xg + 8, dg, 4, NULL, &c1, n1, wh1);
                    if (err < best_err) {
                        best_err = err;
                        best_sc  = sc;
                        best_c0  = c0;
                        best_c1  = c1;
                        memcpy(best_n0, n0, 8);
                        memcpy(best_n1, n1, 8);
                    }
                }
                b->sc_cos[g] = (uint8_t)((best_sc & 0x3F) | ((best_c0 & 1) << 6) | ((best_c1 & 1) << 7));
                memcpy(crumbs[g] + 0, best_n0, 8);
                memcpy(crumbs[g] + 8, best_n1, 8);
            }
            pack_crumbs_sq2y(crumbs, b->qs);
        }
    }
    return 0;
}

int zl_quantize_sq4_e8y_direct(const float *W_rot, int rows, int cols, uint8_t *out_bytes) {
    if (W_rot == NULL || out_bytes == NULL || rows <= 0 || cols <= 0 || (cols % 8) != 0) return -1;
    int nb = (cols + 255) / 256;
    block_sq4_e8y *all = (block_sq4_e8y *)out_bytes;

    for (int r = 0; r < rows; ++r) {
        const float *w_row = W_rot + (size_t)r * (size_t)cols;
        for (int sb = 0; sb < nb; ++sb) {
            float blk[256];
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            memcpy(blk, w_row + 256 * sb, (size_t)valid * sizeof(float));
            if (valid < 256) memset(blk + valid, 0, (size_t)(256 - valid) * sizeof(float));

            float raw_d[8];
            estimate_sq4y_raw_scales(blk, raw_d);
            float d_max = 0.0f;
            for (int g = 0; g < 8; ++g) {
                if (raw_d[g] > d_max) d_max = raw_d[g];
            }
            float dsup = (d_max > 0.0f) ? (d_max / 248.0f) : 0.0f;

            block_sq4_e8y *b = &all[(size_t)r * (size_t)nb + (size_t)sb];
            b->d = dsup;
            uint32_t cos_u32 = 0;
            uint8_t nibs[8][32];

            for (int g = 0; g < 8; ++g) {
                const float *xg = blk + 32 * g;
                if (!(dsup > 0.0f) || !(raw_d[g] > 0.0f)) {
                    b->scales[g] = 0;
                    for (int i = 0; i < 32; ++i) nibs[g][i] = 8u;
                    continue;
                }
                int sc_center = (int)lrint((double)raw_d[g] / (double)dsup);
                int best_sc = 1;
                int best_cm[4] = {0, 0, 0, 0};
                uint8_t best_nm[4][8] = {{8,8,8,8,8,8,8,8},{8,8,8,8,8,8,8,8},{8,8,8,8,8,8,8,8},{8,8,8,8,8,8,8,8}};
                double best_err = 1e300;
                for (int dsc = -4; dsc <= 4; dsc += 2) {
                    int sc = sc_center + dsc;
                    if (sc < 1) sc = 1;
                    if (sc > 255) sc = 255;
                    float dg = dsup * (float)sc;
                    int cm[4];
                    uint8_t nm[4][8];
                    float wh[8];
                    double err = 0.0;
                    for (int m = 0; m < 4; ++m) {
                        err += decode_e8_box_8d(xg + 8 * m, dg, 16, NULL, &cm[m], nm[m], wh);
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_sc  = sc;
                        memcpy(best_cm, cm, sizeof(cm));
                        memcpy(best_nm, nm, sizeof(nm));
                    }
                }
                b->scales[g] = (uint8_t)best_sc;
                for (int m = 0; m < 4; ++m) {
                    cos_u32 |= ((uint32_t)(best_cm[m] & 1)) << (4 * g + m);
                    memcpy(nibs[g] + 8 * m, best_nm[m], 8);
                }
            }
            b->cosets = cos_u32;
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 32; ++l) {
                    b->qs[32 * j + l] = (uint8_t)((nibs[2 * j][l] & 0x0Fu) | ((nibs[2 * j + 1][l] & 0x0Fu) << 4));
                }
            }
        }
    }
    return 0;
}

/* ============================================================================
 * Multi-Threaded 8-Column Block-Cholesky LDLQ Encoders (Exact Committed Scales!)
 * ============================================================================ */

typedef struct {
    const float *W_rot;
    const float *F_blocks;
    const float *L_diag;
    int          rows;
    int          cols;
    int          fmt;
    uint8_t     *out_bytes;
    atomic_int   next_row;
} ldlq_job_ctx;

static void encode_row_sq2_ldlq(
    const float   *w_row,
    const float   *F_blocks,
    const float   *L_diag,
    int            cols,
    block_sq2_e8y *row_out
) {
    int nb = (cols + 255) / 256;
    float err_vec[4096];
    memset(err_vec, 0, (size_t)cols * sizeof(float));

    for (int sb = nb - 1; sb >= 0; --sb) {
        int col_base = 256 * sb;
        int valid = cols - col_base;
        if (valid > 256) valid = 256;

        /* Pre-estimate superblock scale dsup with 1.18x LDLQ feedback headroom */
        float blk_init[256];
        memcpy(blk_init, w_row + col_base, (size_t)valid * sizeof(float));
        if (valid < 256) memset(blk_init + valid, 0, (size_t)(256 - valid) * sizeof(float));
        float raw_d[16];
        estimate_sq2y_raw_scales(blk_init, raw_d);
        float d_max = 0.0f;
        for (int g = 0; g < 16; ++g) {
            if (raw_d[g] > d_max) d_max = raw_d[g];
        }
        float dsup = (d_max > 0.0f) ? ((1.18f * d_max) / 63.0f) : 0.0f;

        block_sq2_e8y *b = &row_out[sb];
        b->d = dsup;
        uint8_t crumbs[16][16];

        for (int g = 15; g >= 0; --g) {
            int g_col = col_base + 16 * g;
            if (g_col >= cols || !(dsup > 0.0f)) {
                b->sc_cos[g] = 0;
                for (int i = 0; i < 16; ++i) crumbs[g][i] = 2u;
                continue;
            }
            int b0 = g_col / 8;
            int b1 = b0 + 1;
            int after_g = 8 * (b1 + 1);

            /* Accumulate feedback from all strictly rightward finalized columns >= after_g */
            float t1_base[8], t0_base[8];
            const float *F1 = F_blocks + (size_t)b1 * (size_t)cols * 8u;
            const float *F0 = F_blocks + (size_t)b0 * (size_t)cols * 8u;
            for (int h = 0; h < 8; ++h) {
                t1_base[h] = w_row[8 * b1 + h];
                t0_base[h] = w_row[8 * b0 + h];
            }
            for (int i = after_g; i < cols; ++i) {
                float ei = err_vec[i];
                const float *f1i = F1 + (size_t)i * 8u;
                const float *f0i = F0 + (size_t)i * 8u;
                for (int h = 0; h < 8; ++h) {
                    t1_base[h] += ei * f1i[h];
                    t0_base[h] += ei * f0i[h];
                }
            }

            float am = 0.0f;
            for (int h = 0; h < 8; ++h) {
                float a1 = fabsf(t1_base[h]);
                float a0 = fabsf(t0_base[h]);
                if (a1 > am) am = a1;
                if (a0 > am) am = a0;
            }
            if (!(am > 0.0f)) {
                b->sc_cos[g] = 0;
                for (int i = 0; i < 16; ++i) crumbs[g][i] = 2u;
                for (int h = 0; h < 8; ++h) {
                    err_vec[8 * b1 + h] = w_row[8 * b1 + h];
                    err_vec[8 * b0 + h] = w_row[8 * b0 + h];
                }
                continue;
            }

            int sc_est = (int)lrint(((double)am / 3.25) / (double)dsup);
            static const int offsets[7] = {-8, -5, -2, 0, 2, 5, 8};
            const float *L1 = L_diag + (size_t)b1 * 64u;
            const float *L0 = L_diag + (size_t)b0 * 64u;

            double best_loss = 1e300;
            int best_sc = 1, best_c0 = 0, best_c1 = 0;
            uint8_t best_n0[8] = {2,2,2,2,2,2,2,2}, best_n1[8] = {2,2,2,2,2,2,2,2};
            float best_e0[8] = {0}, best_e1[8] = {0};

            int prev_sc = -1;
            for (int oi = 0; oi < 7; ++oi) {
                int sc = sc_est + offsets[oi];
                if (sc < 1) sc = 1;
                if (sc > 63) sc = 63;
                if (sc == prev_sc) continue;
                prev_sc = sc;

                float dg = dsup * (float)sc;
                int c1, c0;
                uint8_t n1[8], n0[8];
                float wh1[8], wh0[8], e1[8], t0[8];

                double loss1 = decode_e8_box_8d(t1_base, dg, 4, L1, &c1, n1, wh1);
                for (int h = 0; h < 8; ++h) {
                    e1[h] = w_row[8 * b1 + h] - wh1[h];
                    t0[h] = t0_base[h];
                }
                /* Exact intra-subblock feedback from b1 -> b0 */
                for (int k = 0; k < 8; ++k) {
                    float ek = e1[k];
                    const float *f0k = F0 + (size_t)(8 * b1 + k) * 8u;
                    for (int h = 0; h < 8; ++h) {
                        t0[h] += ek * f0k[h];
                    }
                }
                double loss0 = decode_e8_box_8d(t0, dg, 4, L0, &c0, n0, wh0);
                double tot_loss = loss1 + loss0;
                if (tot_loss < best_loss) {
                    best_loss = tot_loss;
                    best_sc   = sc;
                    best_c0   = c0;
                    best_c1   = c1;
                    memcpy(best_n0, n0, 8);
                    memcpy(best_n1, n1, 8);
                    memcpy(best_e1, e1, sizeof(e1));
                    for (int h = 0; h < 8; ++h) best_e0[h] = w_row[8 * b0 + h] - wh0[h];
                }
            }

            b->sc_cos[g] = (uint8_t)((best_sc & 0x3F) | ((best_c0 & 1) << 6) | ((best_c1 & 1) << 7));
            memcpy(crumbs[g] + 0, best_n0, 8);
            memcpy(crumbs[g] + 8, best_n1, 8);
            memcpy(err_vec + 8 * b1, best_e1, 8 * sizeof(float));
            memcpy(err_vec + 8 * b0, best_e0, 8 * sizeof(float));
        }
        pack_crumbs_sq2y(crumbs, b->qs);
    }
}

static void encode_row_sq4_ldlq(
    const float   *w_row,
    const float   *F_blocks,
    const float   *L_diag,
    int            cols,
    block_sq4_e8y *row_out
) {
    int nb = (cols + 255) / 256;
    float err_vec[4096];
    memset(err_vec, 0, (size_t)cols * sizeof(float));

    for (int sb = nb - 1; sb >= 0; --sb) {
        int col_base = 256 * sb;
        int valid = cols - col_base;
        if (valid > 256) valid = 256;

        float blk_init[256];
        memcpy(blk_init, w_row + col_base, (size_t)valid * sizeof(float));
        if (valid < 256) memset(blk_init + valid, 0, (size_t)(256 - valid) * sizeof(float));
        float raw_d[8];
        estimate_sq4y_raw_scales(blk_init, raw_d);
        float d_max = 0.0f;
        for (int g = 0; g < 8; ++g) {
            if (raw_d[g] > d_max) d_max = raw_d[g];
        }
        float dsup = (d_max > 0.0f) ? ((1.14f * d_max) / 255.0f) : 0.0f;

        block_sq4_e8y *b = &row_out[sb];
        b->d = dsup;
        uint32_t cos_u32 = 0;
        uint8_t nibs[8][32];

        for (int g = 7; g >= 0; --g) {
            int g_col = col_base + 32 * g;
            if (g_col >= cols || !(dsup > 0.0f)) {
                b->scales[g] = 0;
                for (int i = 0; i < 32; ++i) nibs[g][i] = 8u;
                continue;
            }
            int b_first = g_col / 8;
            int after_g = 8 * (b_first + 4);

            float t_base[4][8];
            for (int m = 0; m < 4; ++m) {
                int bm = b_first + m;
                const float *Fm = F_blocks + (size_t)bm * (size_t)cols * 8u;
                for (int h = 0; h < 8; ++h) t_base[m][h] = w_row[8 * bm + h];
                for (int i = after_g; i < cols; ++i) {
                    float ei = err_vec[i];
                    const float *fmi = Fm + (size_t)i * 8u;
                    for (int h = 0; h < 8; ++h) t_base[m][h] += ei * fmi[h];
                }
            }

            float am = 0.0f;
            for (int m = 0; m < 4; ++m) {
                for (int h = 0; h < 8; ++h) {
                    float a = fabsf(t_base[m][h]);
                    if (a > am) am = a;
                }
            }
            if (!(am > 0.0f)) {
                b->scales[g] = 0;
                for (int i = 0; i < 32; ++i) nibs[g][i] = 8u;
                for (int i = 0; i < 32; ++i) err_vec[g_col + i] = w_row[g_col + i];
                continue;
            }

            int sc_est = (int)lrint(((double)am / 15.2) / (double)dsup);
            static const int offsets[5] = {-12, -6, 0, 6, 12};

            double best_loss = 1e300;
            int best_sc = 1;
            int best_cm[4] = {0, 0, 0, 0};
            uint8_t best_nm[4][8] = {{8,8,8,8,8,8,8,8},{8,8,8,8,8,8,8,8},{8,8,8,8,8,8,8,8},{8,8,8,8,8,8,8,8}};
            float best_em[4][8] = {{0}};

            int prev_sc = -1;
            for (int oi = 0; oi < 5; ++oi) {
                int sc = sc_est + offsets[oi];
                if (sc < 1) sc = 1;
                if (sc > 255) sc = 255;
                if (sc == prev_sc) continue;
                prev_sc = sc;

                float dg = dsup * (float)sc;
                int cm[4];
                uint8_t nm[4][8];
                float em[4][8] = {{0}};
                double tot_loss = 0.0;

                for (int m = 3; m >= 0; --m) {
                    int bm = b_first + m;
                    const float *Fm = F_blocks + (size_t)bm * (size_t)cols * 8u;
                    const float *Lm = L_diag + (size_t)bm * 64u;
                    float tm[8], wh[8];
                    for (int h = 0; h < 8; ++h) tm[h] = t_base[m][h];
                    for (int mr = m + 1; mr < 4; ++mr) {
                        int bmr = b_first + mr;
                        for (int k = 0; k < 8; ++k) {
                            float ek = em[mr][k];
                            const float *fmk = Fm + (size_t)(8 * bmr + k) * 8u;
                            for (int h = 0; h < 8; ++h) tm[h] += ek * fmk[h];
                        }
                    }
                    tot_loss += decode_e8_box_8d(tm, dg, 16, Lm, &cm[m], nm[m], wh);
                    for (int h = 0; h < 8; ++h) em[m][h] = w_row[8 * bm + h] - wh[h];
                }
                if (tot_loss < best_loss) {
                    best_loss = tot_loss;
                    best_sc   = sc;
                    memcpy(best_cm, cm, sizeof(cm));
                    memcpy(best_nm, nm, sizeof(nm));
                    memcpy(best_em, em, sizeof(em));
                }
            }

            b->scales[g] = (uint8_t)best_sc;
            for (int m = 0; m < 4; ++m) {
                cos_u32 |= ((uint32_t)(best_cm[m] & 1)) << (4 * g + m);
                memcpy(nibs[g] + 8 * m, best_nm[m], 8);
                memcpy(err_vec + 8 * (b_first + m), best_em[m], 8 * sizeof(float));
            }
        }
        b->cosets = cos_u32;
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                b->qs[32 * j + l] = (uint8_t)((nibs[2 * j][l] & 0x0Fu) | ((nibs[2 * j + 1][l] & 0x0Fu) << 4));
            }
        }
    }
}

static void *ldlq_worker_fn(void *arg) {
    ldlq_job_ctx *ctx = (ldlq_job_ctx *)arg;
    int nb = (ctx->cols + 255) / 256;
    for (;;) {
        int r = atomic_fetch_add_explicit(&ctx->next_row, 1, memory_order_relaxed);
        if (r >= ctx->rows) break;
        const float *w_row = ctx->W_rot + (size_t)r * (size_t)ctx->cols;
        if (ctx->fmt == ZL_FMT_SQ2_E8Y) {
            encode_row_sq2_ldlq(w_row, ctx->F_blocks, ctx->L_diag, ctx->cols,
                                ((block_sq2_e8y *)ctx->out_bytes) + (size_t)r * (size_t)nb);
        } else {
            encode_row_sq4_ldlq(w_row, ctx->F_blocks, ctx->L_diag, ctx->cols,
                                ((block_sq4_e8y *)ctx->out_bytes) + (size_t)r * (size_t)nb);
        }
    }
    return NULL;
}

static int run_ldlq_parallel(
    const float *W_rot,
    const float *F_blocks,
    const float *L_diag,
    int          rows,
    int          cols,
    int          fmt,
    uint8_t     *out_bytes
) {
    if (W_rot == NULL || F_blocks == NULL || L_diag == NULL || out_bytes == NULL) return -1;
    if (rows <= 0 || cols <= 0 || cols > 4096 || (cols % 8) != 0) return -2;

    ldlq_job_ctx ctx = {
        .W_rot     = W_rot,
        .F_blocks  = F_blocks,
        .L_diag    = L_diag,
        .rows      = rows,
        .cols      = cols,
        .fmt       = fmt,
        .out_bytes = out_bytes,
    };
    atomic_init(&ctx.next_row, 0);

    int n_th = (rows >= 128) ? 8 : 1;
    pthread_t th[8];
    for (int t = 1; t < n_th; ++t) {
        if (pthread_create(&th[t], NULL, ldlq_worker_fn, &ctx) != 0) {
            n_th = t;
            break;
        }
    }
    ldlq_worker_fn(&ctx);
    for (int t = 1; t < n_th; ++t) {
        pthread_join(th[t], NULL);
    }
    return 0;
}

int zl_quantize_sq2_e8y_ldlq(
    const float *W_rot, const float *F_blocks, const float *L_diag,
    int rows, int cols, uint8_t *out_bytes
) {
    return run_ldlq_parallel(W_rot, F_blocks, L_diag, rows, cols, ZL_FMT_SQ2_E8Y, out_bytes);
}

int zl_quantize_sq4_e8y_ldlq(
    const float *W_rot, const float *F_blocks, const float *L_diag,
    int rows, int cols, uint8_t *out_bytes
) {
    return run_ldlq_parallel(W_rot, F_blocks, L_diag, rows, cols, ZL_FMT_SQ4_E8Y, out_bytes);
}

/* ============================================================================
 * Bit-Exact Scalar & AVX-512 VNNI Pre-Prepared GEMV Kernels
 * ============================================================================ */

typedef struct {
    _Alignas(64) int8_t  x_raw[256];
    _Alignas(64) int8_t  x_q4_lo[128];
    _Alignas(64) int8_t  x_q4_hi[128];
    _Alignas(64) int8_t  x_q2[4][64];
    _Alignas(64) int16_t bs8[32];
    _Alignas(64) int16_t bs16[16];
    int32_t              sum256;
    float                d;
} zl_prepped_q8k;

static void prep_q8k_superblock(const block_q8_K_ref *xb, zl_prepped_q8k *out) {
    out->d = xb->d;
    memcpy(out->x_raw, xb->qs, 256);
    memcpy(out->bs16, xb->bsums, 16 * sizeof(int16_t));

    int32_t s256 = 0;
    for (int e = 0; e < 32; ++e) {
        const int8_t *p = xb->qs + 8 * e;
        int16_t s8 = (int16_t)((int)p[0] + (int)p[1] + (int)p[2] + (int)p[3]
                             + (int)p[4] + (int)p[5] + (int)p[6] + (int)p[7]);
        out->bs8[e] = s8;
        s256 += (int32_t)s8;
    }
    out->sum256 = s256;

    for (int j = 0; j < 4; ++j) {
        memcpy(out->x_q4_lo + 32 * j, xb->qs + 64 * j,      32);
        memcpy(out->x_q4_hi + 32 * j, xb->qs + 64 * j + 32, 32);
    }
    for (int s = 0; s < 4; ++s) {
        memcpy(out->x_q2[s] + 0,  xb->qs + 32 * s,       32);
        memcpy(out->x_q2[s] + 32, xb->qs + 128 + 32 * s, 32);
    }
}

static inline int32_t dot_int2_block_scalar(const uint8_t *q64, const zl_prepped_q8k *xp, int valid_cols) {
    int32_t u_dot = 0;
    int32_t x_sum = 0;
    for (int j = 0; j < valid_cols; ++j) {
        int q = (int)((q64[j >> 2] >> (2 * (j & 3))) & 3u);
        u_dot += q * (int32_t)xp->x_raw[j];
        x_sum += (int32_t)xp->x_raw[j];
    }
    return 2 * u_dot - 3 * x_sum;
}

static inline void dot_q2k_scalar(const block_q2_K_ref *wb, const zl_prepped_q8k *xp, int32_t *out_dot, int32_t *out_min) {
    int32_t min_sum = 0;
    for (int g = 0; g < 16; ++g) {
        min_sum += (int32_t)(wb->scales[g] >> 4) * (int32_t)xp->bs16[g];
    }
    *out_min = min_sum;

    int32_t dot = 0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t *q = wb->qs + 32 * half;
        for (int s = 0; s < 4; ++s) {
            int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x0Fu);
            int32_t s1 = (int32_t)(wb->scales[8 * half + 2 * s + 1] & 0x0Fu);
            int32_t sub0 = 0, sub1 = 0;
            const int8_t *x0 = xp->x_raw + 128 * half + 32 * s;
            for (int l = 0; l < 16; ++l) {
                sub0 += (int32_t)((q[l]      >> (2 * s)) & 3u) * (int32_t)x0[l];
                sub1 += (int32_t)((q[16 + l] >> (2 * s)) & 3u) * (int32_t)x0[16 + l];
            }
            dot += s0 * sub0 + s1 * sub1;
        }
    }
    *out_dot = dot;
}

static inline int32_t dot_sq2y_scalar(const block_sq2_e8y *wb, const zl_prepped_q8k *xp) {
    int32_t total = 0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t *q = wb->qs + 32 * half;
        for (int s = 0; s < 4; ++s) {
            int g0 = 8 * half + 2 * s;
            int g1 = g0 + 1;
            uint8_t b0 = wb->sc_cos[g0], b1 = wb->sc_cos[g1];
            int32_t sc0 = (int32_t)(b0 & 0x3Fu), sc1 = (int32_t)(b1 & 0x3Fu);
            int c00 = (int)((b0 >> 6) & 1u), c01 = (int)((b0 >> 7) & 1u);
            int c10 = (int)((b1 >> 6) & 1u), c11 = (int)((b1 >> 7) & 1u);
            int32_t sub0 = 0, sub1 = 0;
            const int8_t *x0 = xp->x_raw + 128 * half + 32 * s;
            for (int l = 0; l < 16; ++l) {
                int n0 = (int)((q[l]      >> (2 * s)) & 3u);
                int n1 = (int)((q[16 + l] >> (2 * s)) & 3u);
                sub0 += (2 * n0 + ((l < 8) ? c00 : c01) - 4) * (int32_t)x0[l];
                sub1 += (2 * n1 + ((l < 8) ? c10 : c11) - 4) * (int32_t)x0[16 + l];
            }
            total += sc0 * sub0 + sc1 * sub1;
        }
    }
    return total;
}

static inline void dot_q4k_scalar(const block_q4_K_ref *wb, const zl_prepped_q8k *xp, int32_t *out_dot, int32_t *out_min) {
    uint8_t sc[8], mn[8];
    unpack_q4k_scales_mins(wb->scales, sc, mn);
    int32_t min_sum = 0;
    for (int j = 0; j < 8; ++j) {
        int32_t bs32 = (int32_t)xp->bs16[2 * j] + (int32_t)xp->bs16[2 * j + 1];
        min_sum += (int32_t)mn[j] * bs32;
    }
    *out_min = min_sum;

    int32_t dot = 0;
    for (int j = 0; j < 4; ++j) {
        int32_t sub_lo = 0, sub_hi = 0;
        const uint8_t *q = wb->qs + 32 * j;
        const int8_t  *x = xp->x_raw + 64 * j;
        for (int l = 0; l < 32; ++l) {
            sub_lo += (int32_t)(q[l] & 0x0Fu) * (int32_t)x[l];
            sub_hi += (int32_t)(q[l] >> 4)    * (int32_t)x[32 + l];
        }
        dot += (int32_t)sc[2 * j] * sub_lo + (int32_t)sc[2 * j + 1] * sub_hi;
    }
    *out_dot = dot;
}

static inline int32_t dot_sq4y_scalar(const block_sq4_e8y *wb, const zl_prepped_q8k *xp) {
    int32_t total = 0;
    uint32_t cosets = wb->cosets;
    for (int j = 0; j < 4; ++j) {
        int32_t sub_lo = 0, sub_hi = 0;
        const uint8_t *q = wb->qs + 32 * j;
        const int8_t  *x = xp->x_raw + 64 * j;
        for (int l = 0; l < 32; ++l) {
            int c_lo = (int)((cosets >> (8 * j + (l >> 3))) & 1u);
            int c_hi = (int)((cosets >> (8 * j + 4 + (l >> 3))) & 1u);
            sub_lo += (2 * (int32_t)(q[l] & 0x0Fu) + c_lo - 16) * (int32_t)x[l];
            sub_hi += (2 * (int32_t)(q[l] >> 4)    + c_hi - 16) * (int32_t)x[32 + l];
        }
        total += (int32_t)wb->scales[2 * j] * sub_lo + (int32_t)wb->scales[2 * j + 1] * sub_hi;
    }
    return total;
}

#if ZL_HAS_AVX512_VNNI

static inline int32_t dot_int2_block_vnni(const uint8_t *q64, const zl_prepped_q8k *xp, int valid_cols) {
    /* valid_cols is always a multiple of 64 (64 or 256) */
    const __m512i shuf = _mm512_set1_epi64(0x0e0c0a0806040200LL);
    const __m512i m3   = _mm512_set1_epi8(3);
    __m512i acc = _mm512_setzero_si512();
    for (int j = 0; j < valid_cols; j += 64) {
        __m512i packed = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)(q64 + (j >> 2))));
        __m512i lanes  = _mm512_and_si512(_mm512_multishift_epi64_epi8(shuf, packed), m3);
        acc = _mm512_dpbusd_epi32(acc, lanes, _mm512_load_si512((const __m512i *)(xp->x_raw + j)));
    }
    return 2 * _mm512_reduce_add_epi32(acc) - 3 * xp->sum256;
}

static inline void dot_q2k_vnni(const block_q2_K_ref *wb, const zl_prepped_q8k *xp, int32_t *out_dot, int32_t *out_min) {
    __m128i raw16 = _mm_loadu_si128((const __m128i *)wb->scales);
    __m256i mn16  = _mm256_srli_epi16(_mm256_cvtepu8_epi16(raw16), 4);
    __m256i bs16  = _mm256_load_si256((const __m256i *)xp->bs16);
    __m256i mprod = _mm256_madd_epi16(mn16, bs16);
    __m128i m128  = _mm_add_epi32(_mm256_castsi256_si128(mprod), _mm256_extracti128_si256(mprod, 1));
    m128 = _mm_add_epi32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(1, 0, 3, 2)));
    m128 = _mm_add_epi32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(2, 3, 0, 1)));
    *out_min = _mm_cvtsi128_si32(m128);

    __m512i sc32  = _mm512_cvtepu8_epi32(_mm_and_si128(raw16, _mm_set1_epi8(0x0F)));
    __m512i qb    = _mm512_loadu_si512((const __m512i *)wb->qs);
    const __m512i mask3  = _mm512_set1_epi8(3);
    const __m512i lo16_m = _mm512_set1_epi32(0x0000FFFF);
    const __m512i zero   = _mm512_setzero_si512();

    static const int32_t idx0_arr[16] = {0,0,0,0, 1,1,1,1, 8,8,8,8, 9,9,9,9};
    static const int32_t idx1_arr[16] = {2,2,2,2, 3,3,3,3, 10,10,10,10, 11,11,11,11};
    static const int32_t idx2_arr[16] = {4,4,4,4, 5,5,5,5, 12,12,12,12, 13,13,13,13};
    static const int32_t idx3_arr[16] = {6,6,6,6, 7,7,7,7, 14,14,14,14, 15,15,15,15};

    __m512i p0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb, mask3), _mm512_load_si512((const __m512i *)xp->x_q2[0]));
    __m512i p1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 2), mask3), _mm512_load_si512((const __m512i *)xp->x_q2[1]));
    __m512i p2 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 4), mask3), _mm512_load_si512((const __m512i *)xp->x_q2[2]));
    __m512i p3 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 6), mask3), _mm512_load_si512((const __m512i *)xp->x_q2[3]));

    __m512i p01 = _mm512_or_si512(_mm512_and_si512(p0, lo16_m), _mm512_slli_epi32(p1, 16));
    __m512i p23 = _mm512_or_si512(_mm512_and_si512(p2, lo16_m), _mm512_slli_epi32(p3, 16));

    __m512i s01 = _mm512_or_si512(
        _mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx0_arr), sc32),
        _mm512_slli_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx1_arr), sc32), 16)
    );
    __m512i s23 = _mm512_or_si512(
        _mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx2_arr), sc32),
        _mm512_slli_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx3_arr), sc32), 16)
    );

    __m512i acc = _mm512_dpwssd_epi32(zero, p01, s01);
    acc = _mm512_dpwssd_epi32(acc, p23, s23);
    *out_dot = _mm512_reduce_add_epi32(acc);
}

static inline int32_t dot_sq2y_vnni(const block_sq2_e8y *wb, const zl_prepped_q8k *xp) {
    __m128i raw16  = _mm_loadu_si128((const __m128i *)wb->sc_cos);
    __m128i dup_lo = _mm_unpacklo_epi8(raw16, raw16);
    __m128i dup_hi = _mm_unpackhi_epi8(raw16, raw16);
    __m512i w32    = _mm512_cvtepu8_epi16(_mm256_set_m128i(dup_hi, dup_lo));
    __m512i sc32_w = _mm512_and_si512(w32, _mm512_set1_epi16(0x003F));
    __mmask32 cmask = _mm512_test_epi16_mask(w32, _mm512_set1_epi32(0x00800040));
    __m512i cm32   = _mm512_mask_mov_epi16(_mm512_set1_epi16(-4), cmask, _mm512_set1_epi16(-3));
    __m512i cos_acc = _mm512_dpwssd_epi32(
        _mm512_setzero_si512(),
        _mm512_mullo_epi16(sc32_w, cm32),
        _mm512_load_si512((const __m512i *)xp->bs8)
    );

    __m512i sc16_d = _mm512_cvtepu8_epi32(_mm_and_si128(raw16, _mm_set1_epi8(0x3F)));
    __m512i qb     = _mm512_loadu_si512((const __m512i *)wb->qs);
    const __m512i mask3  = _mm512_set1_epi8(3);
    const __m512i lo16_m = _mm512_set1_epi32(0x0000FFFF);
    const __m512i zero   = _mm512_setzero_si512();

    static const int32_t idx0_arr[16] = {0,0,0,0, 1,1,1,1, 8,8,8,8, 9,9,9,9};
    static const int32_t idx1_arr[16] = {2,2,2,2, 3,3,3,3, 10,10,10,10, 11,11,11,11};
    static const int32_t idx2_arr[16] = {4,4,4,4, 5,5,5,5, 12,12,12,12, 13,13,13,13};
    static const int32_t idx3_arr[16] = {6,6,6,6, 7,7,7,7, 14,14,14,14, 15,15,15,15};

    __m512i p0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb, mask3), _mm512_load_si512((const __m512i *)xp->x_q2[0]));
    __m512i p1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 2), mask3), _mm512_load_si512((const __m512i *)xp->x_q2[1]));
    __m512i p2 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 4), mask3), _mm512_load_si512((const __m512i *)xp->x_q2[2]));
    __m512i p3 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 6), mask3), _mm512_load_si512((const __m512i *)xp->x_q2[3]));

    __m512i p01 = _mm512_or_si512(_mm512_and_si512(p0, lo16_m), _mm512_slli_epi32(p1, 16));
    __m512i p23 = _mm512_or_si512(_mm512_and_si512(p2, lo16_m), _mm512_slli_epi32(p3, 16));

    __m512i s01 = _mm512_or_si512(
        _mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx0_arr), sc16_d),
        _mm512_slli_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx1_arr), sc16_d), 16)
    );
    __m512i s23 = _mm512_or_si512(
        _mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx2_arr), sc16_d),
        _mm512_slli_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx3_arr), sc16_d), 16)
    );

    __m512i main_acc = _mm512_dpwssd_epi32(zero, p01, s01);
    main_acc = _mm512_dpwssd_epi32(main_acc, p23, s23);
    __m512i total_acc = _mm512_add_epi32(_mm512_add_epi32(main_acc, main_acc), cos_acc);
    return _mm512_reduce_add_epi32(total_acc);
}

static inline void dot_q4k_vnni(const block_q4_K_ref *wb, const zl_prepped_q8k *xp, int32_t *out_dot, int32_t *out_min) {
    uint8_t sc[8], mn[8];
    unpack_q4k_scales_mins(wb->scales, sc, mn);
    int32_t min_sum = 0;
    for (int j = 0; j < 8; ++j) {
        int32_t bs32 = (int32_t)xp->bs16[2 * j] + (int32_t)xp->bs16[2 * j + 1];
        min_sum += (int32_t)mn[j] * bs32;
    }
    *out_min = min_sum;

    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i lo16_m = _mm512_set1_epi32(0x0000FFFF);
    const __m512i zero   = _mm512_setzero_si512();

    __m512i qb0 = _mm512_loadu_si512((const __m512i *)(wb->qs + 0));
    __m512i qb1 = _mm512_loadu_si512((const __m512i *)(wb->qs + 64));

    __m512i p0_lo = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb0, mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_lo + 0)));
    __m512i p0_hi = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb0, 4), mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_hi + 0)));
    __m512i p1_lo = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb1, mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_lo + 64)));
    __m512i p1_hi = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb1, 4), mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_hi + 64)));

    __m512i p0 = _mm512_or_si512(_mm512_and_si512(p0_lo, lo16_m), _mm512_slli_epi32(p0_hi, 16));
    __m512i p1 = _mm512_or_si512(_mm512_and_si512(p1_lo, lo16_m), _mm512_slli_epi32(p1_hi, 16));

    int32_t u01 = (int32_t)sc[0] | ((int32_t)sc[1] << 16);
    int32_t u23 = (int32_t)sc[2] | ((int32_t)sc[3] << 16);
    int32_t u45 = (int32_t)sc[4] | ((int32_t)sc[5] << 16);
    int32_t u67 = (int32_t)sc[6] | ((int32_t)sc[7] << 16);

    __m512i s0 = _mm512_mask_mov_epi32(_mm512_set1_epi32(u01), (__mmask16)0xFF00u, _mm512_set1_epi32(u23));
    __m512i s1 = _mm512_mask_mov_epi32(_mm512_set1_epi32(u45), (__mmask16)0xFF00u, _mm512_set1_epi32(u67));

    __m512i acc = _mm512_dpwssd_epi32(zero, p0, s0);
    acc = _mm512_dpwssd_epi32(acc, p1, s1);
    *out_dot = _mm512_reduce_add_epi32(acc);
}

static inline int32_t dot_sq4y_vnni(const block_sq4_e8y *wb, const zl_prepped_q8k *xp) {
    const uint8_t *sc = wb->scales;
    static const int16_t rep4_idx[32] = {
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7
    };
    __m128i s8_16  = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)sc));
    __m512i sc32   = _mm512_permutexvar_epi16(
        _mm512_loadu_si512((const __m512i *)rep4_idx),
        _mm512_broadcast_i32x4(s8_16)
    );
    __m512i cm32   = _mm512_mask_mov_epi16(_mm512_set1_epi16(-16), (__mmask32)wb->cosets, _mm512_set1_epi16(-15));
    __m512i cos_acc = _mm512_dpwssd_epi32(
        _mm512_setzero_si512(),
        _mm512_mullo_epi16(sc32, cm32),
        _mm512_load_si512((const __m512i *)xp->bs8)
    );

    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i lo16_m = _mm512_set1_epi32(0x0000FFFF);
    const __m512i zero   = _mm512_setzero_si512();

    __m512i qb0 = _mm512_loadu_si512((const __m512i *)(wb->qs + 0));
    __m512i qb1 = _mm512_loadu_si512((const __m512i *)(wb->qs + 64));

    __m512i p0_lo = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb0, mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_lo + 0)));
    __m512i p0_hi = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb0, 4), mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_hi + 0)));
    __m512i p1_lo = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb1, mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_lo + 64)));
    __m512i p1_hi = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb1, 4), mask0f), _mm512_load_si512((const __m512i *)(xp->x_q4_hi + 64)));

    __m512i p0 = _mm512_or_si512(_mm512_and_si512(p0_lo, lo16_m), _mm512_slli_epi32(p0_hi, 16));
    __m512i p1 = _mm512_or_si512(_mm512_and_si512(p1_lo, lo16_m), _mm512_slli_epi32(p1_hi, 16));

    int32_t u01 = (int32_t)sc[0] | ((int32_t)sc[1] << 16);
    int32_t u23 = (int32_t)sc[2] | ((int32_t)sc[3] << 16);
    int32_t u45 = (int32_t)sc[4] | ((int32_t)sc[5] << 16);
    int32_t u67 = (int32_t)sc[6] | ((int32_t)sc[7] << 16);

    __m512i s0 = _mm512_mask_mov_epi32(_mm512_set1_epi32(u01), (__mmask16)0xFF00u, _mm512_set1_epi32(u23));
    __m512i s1 = _mm512_mask_mov_epi32(_mm512_set1_epi32(u45), (__mmask16)0xFF00u, _mm512_set1_epi32(u67));

    __m512i main_acc = _mm512_dpwssd_epi32(zero, p0, s0);
    main_acc = _mm512_dpwssd_epi32(main_acc, p1, s1);
    __m512i total_acc = _mm512_add_epi32(_mm512_add_epi32(main_acc, main_acc), cos_acc);
    return _mm512_reduce_add_epi32(total_acc);
}

#endif /* ZL_HAS_AVX512_VNNI */

static void gemv_rows_prepped(
    int                   fmt,
    const uint8_t        *W_data,
    size_t                row_bytes,
    const zl_prepped_q8k *xp,
    int                   nb,
    int                   cols,
    int                   r_begin,
    int                   r_end,
    int                   use_simd,
    float                *y
) {
    for (int r = r_begin; r < r_end; ++r) {
        const uint8_t *rp = W_data + (size_t)r * row_bytes;
        float row_sum = 0.0f;

        if (fmt == ZL_FMT_INT2_WS) {
            float row_sc = 0.0f;
            memcpy(&row_sc, rp + (cols / 4), sizeof(float));
            for (int sb = 0; sb < nb; ++sb) {
                int valid = cols - 256 * sb;
                if (valid > 256) valid = 256;
                int32_t dot;
#if ZL_HAS_AVX512_VNNI
                if (use_simd && (valid % 64) == 0) {
                    dot = dot_int2_block_vnni(rp + 64 * sb, &xp[sb], valid);
                } else
#endif
                {
                    (void)use_simd;
                    dot = dot_int2_block_scalar(rp + 64 * sb, &xp[sb], valid);
                }
                row_sum = row_sum + ((row_sc * xp[sb].d) * (float)dot);
            }
        } else if (fmt == ZL_FMT_Q2_K) {
            const block_q2_K_ref *row_b = (const block_q2_K_ref *)rp;
            for (int sb = 0; sb < nb; ++sb) {
                int32_t dot = 0, min_dot = 0;
#if ZL_HAS_AVX512_VNNI
                if (use_simd) {
                    dot_q2k_vnni(&row_b[sb], &xp[sb], &dot, &min_dot);
                } else
#endif
                {
                    dot_q2k_scalar(&row_b[sb], &xp[sb], &dot, &min_dot);
                }
                float d     = zl_fp16_to_fp32(row_b[sb].d);
                float dmin  = zl_fp16_to_fp32(row_b[sb].dmin);
                float xd    = xp[sb].d;
                float pos_t = (d * xd) * (float)dot;
                float min_t = (dmin * xd) * (float)min_dot;
                row_sum = row_sum + (pos_t - min_t);
            }
        } else if (fmt == ZL_FMT_SQ2_E8Y) {
            const block_sq2_e8y *row_b = (const block_sq2_e8y *)rp;
            for (int sb = 0; sb < nb; ++sb) {
                int32_t dot;
#if ZL_HAS_AVX512_VNNI
                if (use_simd) {
                    dot = dot_sq2y_vnni(&row_b[sb], &xp[sb]);
                } else
#endif
                {
                    dot = dot_sq2y_scalar(&row_b[sb], &xp[sb]);
                }
                row_sum = row_sum + ((row_b[sb].d * xp[sb].d) * (float)dot);
            }
        } else if (fmt == ZL_FMT_Q4_K) {
            const block_q4_K_ref *row_b = (const block_q4_K_ref *)rp;
            for (int sb = 0; sb < nb; ++sb) {
                int32_t dot = 0, min_dot = 0;
#if ZL_HAS_AVX512_VNNI
                if (use_simd) {
                    dot_q4k_vnni(&row_b[sb], &xp[sb], &dot, &min_dot);
                } else
#endif
                {
                    dot_q4k_scalar(&row_b[sb], &xp[sb], &dot, &min_dot);
                }
                float d     = zl_fp16_to_fp32(row_b[sb].d);
                float dmin  = zl_fp16_to_fp32(row_b[sb].dmin);
                float xd    = xp[sb].d;
                float pos_t = (d * xd) * (float)dot;
                float min_t = (dmin * xd) * (float)min_dot;
                row_sum = row_sum + (pos_t - min_t);
            }
        } else if (fmt == ZL_FMT_SQ4_E8Y) {
            const block_sq4_e8y *row_b = (const block_sq4_e8y *)rp;
            for (int sb = 0; sb < nb; ++sb) {
                int32_t dot;
#if ZL_HAS_AVX512_VNNI
                if (use_simd) {
                    dot = dot_sq4y_vnni(&row_b[sb], &xp[sb]);
                } else
#endif
                {
                    dot = dot_sq4y_scalar(&row_b[sb], &xp[sb]);
                }
                row_sum = row_sum + ((row_b[sb].d * xp[sb].d) * (float)dot);
            }
        }
        y[r] = row_sum;
    }
}

int zl_gemv_q8k(
    int                   fmt,
    const uint8_t        *W_data,
    const block_q8_K_ref *x_q8,
    float                *y,
    int                   rows,
    int                   cols,
    int                   use_simd
) {
    if (W_data == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0) return -1;
    size_t row_b = zl_row_stride_bytes(fmt, cols);
    if (row_b == 0) return -2;
    int nb = (cols + 255) / 256;
    if (nb > 32) return -3;

    _Alignas(64) zl_prepped_q8k xp[32];
    for (int sb = 0; sb < nb; ++sb) {
        prep_q8k_superblock(&x_q8[sb], &xp[sb]);
    }
    gemv_rows_prepped(fmt, W_data, row_b, xp, nb, cols, 0, rows, use_simd, y);
    return 0;
}

/* ============================================================================
 * Persistent Lock-Free Worker Pool & Full SmolLM2 Transformer Decode
 * ============================================================================ */

/* Bit-exact 16-lane binary tree reduction for FP32 LM head */
static inline float dot_f32_tree16(const float *a, const float *b, int d_model, int use_simd) {
#if ZL_HAS_AVX512_VNNI
    if (use_simd && (d_model % 16) == 0) {
        __m512 acc = _mm512_setzero_ps();
        for (int j = 0; j < d_model; j += 16) {
            acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j)));
        }
        __m256 lo256 = _mm512_castps512_ps256(acc);
        __m256 hi256 = _mm512_extractf32x8_ps(acc, 1);
        __m256 s256  = _mm256_add_ps(lo256, hi256);
        __m128 lo128 = _mm256_castps256_ps128(s256);
        __m128 hi128 = _mm256_extractf128_ps(s256, 1);
        __m128 s128  = _mm_add_ps(lo128, hi128);
        __m128 hi64  = _mm_movehl_ps(s128, s128);
        __m128 s64   = _mm_add_ps(s128, hi64);
        __m128 hi32  = _mm_shuffle_ps(s64, s64, 0x55);
        return _mm_cvtss_f32(_mm_add_ss(s64, hi32));
    }
#endif
    (void)use_simd;
    float lanes[16] = {0};
    for (int j = 0; j < d_model; j += 16) {
        for (int k = 0; k < 16; ++k) {
            lanes[k] = lanes[k] + (a[j + k] * b[j + k]);
        }
    }
    float s8[8], s4[4], s2[2];
    for (int k = 0; k < 8; ++k) s8[k] = lanes[k] + lanes[k + 8];
    for (int k = 0; k < 4; ++k) s4[k] = s8[k] + s8[k + 4];
    for (int k = 0; k < 2; ++k) s2[k] = s4[k] + s4[k + 2];
    return s2[0] + s2[1];
}

enum {
    ZL_MAX_THREADS = 8,
    ZL_MAX_TILES   = 256,
    ZL_JOB_LINEAR  = 1,
    ZL_JOB_HEAD    = 2
};

typedef struct {
    _Alignas(64) atomic_int         next_tile;
    _Alignas(64) atomic_int         tile_owner[ZL_MAX_TILES];
    int                             kind;
    int                             n_matrices;
    const zl_matrix_desc           *mats;
    int                             nb;
    int                             cols;
    int                             total_rows;
    int                             tile_rows;
    int                             n_tiles;
    int                             use_simd;
    const float                    *head_table;
    int                             d_model;
    _Alignas(64) union {
        zl_prepped_q8k xp[16];
        float          head_x[2048];
    } in_buf;
} zl_pool_job;

typedef struct zl_thread_pool zl_thread_pool;

typedef struct {
    zl_thread_pool *pool;
    int             id;
    pthread_t       thread;
} zl_worker;

struct zl_thread_pool {
    _Alignas(64) _Atomic(zl_pool_job *) active;
    zl_pool_job                         stop_sentinel;
    zl_pool_job                        *jobs_cursor;
    float                              *scratch;
    size_t                              scratch_stride;
    int                                 n_threads;
    zl_worker                           workers[ZL_MAX_THREADS];
};

static void compute_one_pool_tile(const zl_pool_job *job, float *dst_y, int ti) {
    int begin = ti * job->tile_rows;
    int end   = begin + job->tile_rows;
    if (end > job->total_rows) end = job->total_rows;

    if (job->kind == ZL_JOB_HEAD) {
        for (int i = begin; i < end; ++i) {
            dst_y[i] = dot_f32_tree16(
                job->head_table + (size_t)i * (size_t)job->d_model,
                job->in_buf.head_x,
                job->d_model,
                job->use_simd
            );
        }
    } else {
        int cur_r  = begin;
        int m_idx  = 0;
        int m_base = 0;
        while (m_idx < job->n_matrices && (m_base + job->mats[m_idx].rows) <= cur_r) {
            m_base += job->mats[m_idx].rows;
            m_idx  += 1;
        }
        while (cur_r < end && m_idx < job->n_matrices) {
            const zl_matrix_desc *md = &job->mats[m_idx];
            int local_begin = cur_r - m_base;
            int local_end   = end - m_base;
            if (local_end > md->rows) local_end = md->rows;
            gemv_rows_prepped(
                md->fmt, md->data, md->row_bytes,
                job->in_buf.xp, job->nb, job->cols,
                local_begin, local_end,
                job->use_simd,
                dst_y + m_base
            );
            cur_r = m_base + local_end;
            if (local_end == md->rows) {
                m_base += md->rows;
                m_idx  += 1;
            }
        }
    }
}

static void drain_pool_job(zl_thread_pool *pool, zl_pool_job *job, int worker_id) {
    float *my_scratch = pool->scratch + (size_t)worker_id * pool->scratch_stride;
    for (;;) {
        if (worker_id != 0 && atomic_load_explicit(&pool->active, memory_order_acquire) != job) {
            break;
        }
        int ti = atomic_fetch_add_explicit(&job->next_tile, 1, memory_order_relaxed);
        if (ti >= job->n_tiles) break;
        if (atomic_load_explicit(&job->tile_owner[ti], memory_order_relaxed) != 0) continue;

        compute_one_pool_tile(job, my_scratch, ti);
        int unclaimed = 0;
        atomic_compare_exchange_strong_explicit(
            &job->tile_owner[ti], &unclaimed, worker_id + 1,
            memory_order_release, memory_order_relaxed
        );
    }
}

static void *zl_pool_worker_loop(void *arg) {
    zl_worker *w = (zl_worker *)arg;
    zl_thread_pool *pool = w->pool;
    zl_pool_job *last = NULL;
    unsigned int idle_spins = 0;
    for (;;) {
        zl_pool_job *cur = atomic_load_explicit(&pool->active, memory_order_acquire);
        if (cur == &pool->stop_sentinel) break;
        if (cur == NULL || cur == last) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
            idle_spins += 1u;
            if ((idle_spins & 63u) == 0u) {
                sched_yield();
            }
            continue;
        }
        idle_spins = 0;
        drain_pool_job(pool, cur, w->id);
        last = cur;
    }
    return NULL;
}

static void dispatch_pool_job(zl_thread_pool *pool, zl_pool_job *job, float *out_y) {
    if (pool->n_threads <= 1) {
        for (int ti = 0; ti < job->n_tiles; ++ti) {
            compute_one_pool_tile(job, out_y, ti);
        }
        return;
    }
    atomic_init(&job->next_tile, 0);
    for (int ti = 0; ti < job->n_tiles; ++ti) {
        atomic_init(&job->tile_owner[ti], 0);
    }
    atomic_store_explicit(&pool->active, job, memory_order_release);
    drain_pool_job(pool, job, 0);

    float *leader_scratch = pool->scratch;
    for (int ti = 0; ti < job->n_tiles; ++ti) {
        int winner = atomic_load_explicit(&job->tile_owner[ti], memory_order_acquire);
        if (winner == 0) {
            compute_one_pool_tile(job, leader_scratch, ti);
            int unclaimed = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &job->tile_owner[ti], &unclaimed, 1,
                    memory_order_release, memory_order_acquire)) {
                winner = 1;
            } else {
                winner = unclaimed;
            }
        }
        int begin = ti * job->tile_rows;
        int end   = begin + job->tile_rows;
        if (end > job->total_rows) end = job->total_rows;
        const float *src = pool->scratch + (size_t)(winner - 1) * pool->scratch_stride + begin;
        memcpy(out_y + begin, src, (size_t)(end - begin) * sizeof(float));
    }
}

static void rms_norm_f32(float *out, const float *x, const float *weight, int d) {
    double sum = 0.0;
    for (int i = 0; i < d; ++i) {
        sum += (double)x[i] * (double)x[i];
    }
    float inv = (float)(1.0 / sqrt(sum / (double)d + 1e-5));
    for (int i = 0; i < d; ++i) {
        out[i] = (x[i] * inv) * weight[i];
    }
}

static void apply_rope_halfsplit(float *x, int total_dim, int hd, const float *trig) {
    int half = hd / 2;
    for (int h = 0; h < total_dim; h += hd) {
        for (int i = 0; i < half; ++i) {
            float a = x[h + i];
            float b = x[h + half + i];
            float c = trig[i];
            float s = trig[half + i];
            x[h + i]        = (a * c) - (b * s);
            x[h + half + i] = (a * s) + (b * c);
        }
    }
}

static void gqa_attention_step(
    float       *out,
    float       *q,
    float       *k_cache,
    const float *v_cache,
    int          t,
    int          d_model,
    int          d_kv,
    int          hd,
    const float *trig
) {
    apply_rope_halfsplit(q, d_model, hd, trig);
    apply_rope_halfsplit(k_cache + (size_t)t * (size_t)d_kv, d_kv, hd, trig);

    int n_heads    = d_model / hd;
    int n_kv_heads = d_kv / hd;
    int group_rep  = n_heads / n_kv_heads;
    double scale   = 1.0 / sqrt((double)hd);

    double scores[512];
    double acc[256];
    for (int h = 0; h < n_heads; ++h) {
        int kv_off = (h / group_rep) * hd;
        double peak = -INFINITY;
        for (int a = 0; a <= t; ++a) {
            double dot = 0.0;
            const float *ka = k_cache + (size_t)a * (size_t)d_kv + kv_off;
            const float *qh = q + h * hd;
            for (int j = 0; j < hd; ++j) {
                dot += (double)qh[j] * (double)ka[j];
            }
            scores[a] = dot * scale;
            if (scores[a] > peak) peak = scores[a];
        }
        for (int j = 0; j < hd; ++j) acc[j] = 0.0;
        double den = 0.0;
        for (int a = 0; a <= t; ++a) {
            double w = exp(scores[a] - peak);
            den += w;
            const float *va = v_cache + (size_t)a * (size_t)d_kv + kv_off;
            for (int j = 0; j < hd; ++j) {
                acc[j] += w * (double)va[j];
            }
        }
        for (int j = 0; j < hd; ++j) {
            out[h * hd + j] = (float)(acc[j] / den);
        }
    }
}

static int dispatch_linear_group(
    zl_thread_pool       *pool,
    const zl_matrix_desc *mats,
    int                   n_matrices,
    const float          *x,
    const float          *aux_vec,
    int                   turn_mode,
    int                   use_simd,
    float                *out_y
) {
    int cols = mats[0].cols;
    int total_rows = 0;
    for (int m = 0; m < n_matrices; ++m) {
        if (mats[m].cols != cols) return -1;
        total_rows += mats[m].rows;
    }
    int nb = (cols + 255) / 256;
    if (nb > 16) return -2;

    block_q8_K_ref q8_raw[16];
    if (zl_turn_and_quantize_q8k(x, aux_vec, turn_mode, cols, q8_raw, NULL) != 0) {
        return -3;
    }
    zl_pool_job stack_job;
    zl_pool_job *job = (pool->n_threads > 1) ? (pool->jobs_cursor++) : &stack_job;
    for (int sb = 0; sb < nb; ++sb) {
        prep_q8k_superblock(&q8_raw[sb], &job->in_buf.xp[sb]);
    }

    int tile_r = (cols <= 576) ? 64 : 32;
    if ((total_rows + tile_r - 1) / tile_r > ZL_MAX_TILES) {
        tile_r = (total_rows + ZL_MAX_TILES - 1) / ZL_MAX_TILES;
    }
    job->kind       = ZL_JOB_LINEAR;
    job->n_matrices = n_matrices;
    job->mats       = mats;
    job->nb         = nb;
    job->cols       = cols;
    job->total_rows = total_rows;
    job->tile_rows  = tile_r;
    job->n_tiles    = (total_rows + tile_r - 1) / tile_r;
    job->use_simd   = use_simd;

    dispatch_pool_job(pool, job, out_y);
    return 0;
}

int zl_transformer_generate(
    const zl_transformer_model *model,
    const int32_t              *prompt_ids,
    int                         prefix_len,
    int                         total_steps,
    int                         n_threads,
    int                         use_simd,
    float                      *kv_cache,
    float                      *out_logits,
    int32_t                    *out_next_ids,
    uint64_t                   *out_times_ns
) {
    if (model == NULL || prompt_ids == NULL || kv_cache == NULL ||
        out_logits == NULL || out_next_ids == NULL || out_times_ns == NULL) {
        return -1;
    }
    if (n_threads < 1 || n_threads > ZL_MAX_THREADS) return -2;
    if (prefix_len < 1 || total_steps < prefix_len || total_steps > model->max_seq || total_steps > 512) return -3;

    const int L  = model->n_layers;
    const int D  = model->d_model;
    const int KV = model->d_kv;
    const int M  = model->d_ff;
    const int V  = model->vocab_size;
    const int T  = model->max_seq;
    const int HD = model->head_dim;
    if (D > 2048 || KV > 2048 || M > 4096 || HD > 256 || (D % 16) != 0) return -4;

    zl_thread_pool pool;
    memset(&pool, 0, sizeof(pool));
    atomic_init(&pool.active, NULL);
    pool.n_threads = n_threads;

    zl_pool_job *jobs_alloc = NULL;
    if (n_threads > 1) {
        size_t total_jobs = (size_t)total_steps * (size_t)(4 * L + 1);
        int max_rows = V;
        if (D + 2 * KV > max_rows) max_rows = D + 2 * KV;
        if (2 * M > max_rows) max_rows = 2 * M;
        size_t stride = (size_t)((max_rows + 15) & ~15);
        pool.scratch_stride = stride;
        pool.scratch = (float *)calloc((size_t)n_threads * stride, sizeof(float));
        jobs_alloc = (zl_pool_job *)aligned_alloc(64, ((total_jobs * sizeof(zl_pool_job) + 63u) & ~63u));
        if (pool.scratch == NULL || jobs_alloc == NULL) {
            free(pool.scratch);
            free(jobs_alloc);
            return -11;
        }
        memset(jobs_alloc, 0, total_jobs * sizeof(zl_pool_job));
        pool.jobs_cursor = jobs_alloc;
    }

    int spawned = 1;
    for (int i = 1; i < n_threads; ++i) {
        pool.workers[i].pool = &pool;
        pool.workers[i].id   = i;
        if (pthread_create(&pool.workers[i].thread, NULL, zl_pool_worker_loop, &pool.workers[i]) != 0) {
            pool.n_threads = spawned;
            break;
        }
        spawned += 1;
    }

    int rc = 0;
    float h[2048], x[2048], qkv[6144], gate_up[8192];
    const size_t turn_layer_stride = (size_t)(3 * D + M);

    for (int t = 0; t < total_steps; ++t) {
        uint64_t t_start = zl_now_ns();
        uint64_t lin_ns  = 0;

        int32_t tok = (t < prefix_len) ? prompt_ids[t] : out_next_ids[t - 1];
        if (tok < 0 || tok >= V) {
            rc = -5;
            break;
        }
        memcpy(h, model->embed_table + (size_t)tok * (size_t)D, (size_t)D * sizeof(float));

        for (int l = 0; l < L; ++l) {
            const zl_matrix_desc *lw = model->weights + (size_t)l * 7u;
            const float *ts = (model->turn_scales != NULL) ? (model->turn_scales + (size_t)l * turn_layer_stride) : NULL;
            float *k_layer = kv_cache + (size_t)l * 2u * (size_t)T * (size_t)KV;
            float *v_layer = k_layer + (size_t)T * (size_t)KV;
            const float *ln_in   = model->norms + (size_t)(2 * l) * (size_t)D;
            const float *ln_post = ln_in + D;

            rms_norm_f32(x, h, ln_in, D);

            uint64_t tl0 = zl_now_ns();
            if (dispatch_linear_group(&pool, lw + 0, 3, x, ts, model->turn_mode, use_simd, qkv) != 0) {
                rc = -6;
                break;
            }
            memcpy(k_layer + (size_t)t * (size_t)KV, qkv + D,      (size_t)KV * sizeof(float));
            memcpy(v_layer + (size_t)t * (size_t)KV, qkv + D + KV, (size_t)KV * sizeof(float));
            lin_ns += zl_now_ns() - tl0;

            gqa_attention_step(x, qkv, k_layer, v_layer, t, D, KV, HD, model->rope_trig + (size_t)t * (size_t)HD);

            tl0 = zl_now_ns();
            if (dispatch_linear_group(&pool, lw + 3, 1, x, (ts != NULL) ? (ts + D) : NULL, model->turn_mode, use_simd, qkv) != 0) {
                rc = -7;
                break;
            }
            lin_ns += zl_now_ns() - tl0;

            for (int i = 0; i < D; ++i) h[i] = h[i] + qkv[i];

            rms_norm_f32(x, h, ln_post, D);

            tl0 = zl_now_ns();
            if (dispatch_linear_group(&pool, lw + 4, 2, x, (ts != NULL) ? (ts + 2 * D) : NULL, model->turn_mode, use_simd, gate_up) != 0) {
                rc = -8;
                break;
            }
            lin_ns += zl_now_ns() - tl0;

            for (int i = 0; i < M; ++i) {
                double g = (double)gate_up[i];
                double silu = g / (1.0 + exp(-g));
                gate_up[i] = (float)silu * gate_up[M + i];
            }

            tl0 = zl_now_ns();
            if (dispatch_linear_group(&pool, lw + 6, 1, gate_up, (ts != NULL) ? (ts + 3 * D) : NULL, model->turn_mode, use_simd, qkv) != 0) {
                rc = -9;
                break;
            }
            lin_ns += zl_now_ns() - tl0;

            for (int i = 0; i < D; ++i) h[i] = h[i] + qkv[i];
        }
        if (rc != 0) break;

        rms_norm_f32(x, h, model->norms + (size_t)(2 * L) * (size_t)D, D);

        float *logits_t = out_logits + (size_t)t * (size_t)V;
        zl_pool_job stack_hjob;
        zl_pool_job *hjob = (pool.n_threads > 1) ? (pool.jobs_cursor++) : &stack_hjob;
        int h_tile = 256;
        if ((V + h_tile - 1) / h_tile > ZL_MAX_TILES) {
            h_tile = (V + ZL_MAX_TILES - 1) / ZL_MAX_TILES;
        }
        hjob->kind       = ZL_JOB_HEAD;
        hjob->head_table = model->embed_table;
        memcpy(hjob->in_buf.head_x, x, (size_t)D * sizeof(float));
        hjob->d_model    = D;
        hjob->total_rows = V;
        hjob->tile_rows  = h_tile;
        hjob->n_tiles    = (V + h_tile - 1) / h_tile;
        hjob->use_simd   = use_simd;
        dispatch_pool_job(&pool, hjob, logits_t);

        int best = 0;
        for (int i = 0; i < V; ++i) {
            if (!isfinite(logits_t[i])) {
                rc = -10;
                break;
            }
            if (logits_t[i] > logits_t[best]) best = i;
        }
        if (rc != 0) break;

        out_next_ids[t]         = (int32_t)best;
        out_times_ns[2 * t + 0] = lin_ns;
        out_times_ns[2 * t + 1] = zl_now_ns() - t_start;
    }

    if (spawned > 1) {
        atomic_store_explicit(&pool.active, &pool.stop_sentinel, memory_order_release);
        for (int i = 1; i < spawned; ++i) {
            pthread_join(pool.workers[i].thread, NULL);
        }
    }
    free(pool.scratch);
    free(jobs_alloc);
    return rc;
}
