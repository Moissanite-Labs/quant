/*
 * sq_e8k_c11.h
 * Zero-dependency C11 Equal-Byte SiliQuant Gosset E8 Ball-Voronoi & Linear-RoPE k_bias Runtime
 *
 * Byte-exact super-block parity against upstream llama.cpp / GGML formats:
 *   - block_q8_K_ref : 292 bytes / 256 activations (exact ggml block_q8_K layout)
 *   - block_q4_K_ref : 144 bytes / 256 weights = 4.5000 bpw (exact ggml block_q4_K layout)
 *   - block_sq4_e8k  : 144 bytes / 256 weights = 4.5000 bpw (2^32 bijective E8 Ball x Voronoi)
 *   - block_q2_K_ref :  84 bytes / 256 weights = 2.6250 bpw (exact ggml block_q2_K layout)
 *   - block_sq2_e8k  :  84 bytes / 256 weights = 2.6250 bpw (2^16 exact E8 Spherical Ball)
 *
 * Unifies:
 *   1. Wishart ridge regularization H_a = (H + a * mean(H) * I) / (1 + a)
 *   2. Non-commuting preconditioning order W_rot = (W D_a) H_8  ([H_8, D_a] != 0)
 *   3. Once-per-token dual activation turn x_tilde = H_8 (D_a^-1 x) -> block_q8_K_ref
 *   4. Zero-bit (0.0000 bpw) linear-RoPE key-bias separation RoPE_t(W_k h_t + b_k)
 */

#ifndef SQ_E8K_C11_H
#define SQ_E8K_C11_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SQ_QK_K 256

/* Exact 292-byte activation super-block matching ggml block_q8_K */
typedef struct {
    float   d;                  /* 4 B: FP32 super-block scale */
    int8_t  qs[SQ_QK_K];        /* 256 B: symmetric int8 activations in [-127, 127] */
    int16_t bsums[SQ_QK_K / 16];/* 32 B: sum of each 16-element sub-block */
} block_q8_K_ref;

_Static_assert(sizeof(block_q8_K_ref) == 292, "block_q8_K_ref must be 292 bytes");

/* Exact 144-byte stock Q4_K super-block (4.5000 bpw) */
typedef struct {
    uint16_t d;                 /* 2 B: FP16 super-block scale */
    uint16_t dmin;              /* 2 B: FP16 super-block min */
    uint8_t  scales[12];        /* 12 B: 8x 6-bit scales + 8x 6-bit mins */
    uint8_t  qs[SQ_QK_K / 2];   /* 128 B: 256x 4-bit unsigned nibbles */
} block_q4_K_ref;

_Static_assert(sizeof(block_q4_K_ref) == 144, "block_q4_K_ref must be 144 bytes");

/* Exact 144-byte SiliQuant SQ4_E8K super-block (4.5000 bpw == sizeof(block_q4_K_ref), Ball x Voronoi LUT) */
typedef struct {
    uint16_t d[2];              /* 4 B: two FP16 super-scales (1 per 128 weights) */
    uint8_t  scales[12];        /* 12 B: 16x 6-bit unsigned sub-scales (1 per 16 weights = 2 E8 blocks) */
    uint32_t codes[32];         /* 128 B: 32x bijective 32-bit E8 (u_hi << 16 | u_lo) indices */
} block_sq4_e8k;

_Static_assert(sizeof(block_sq4_e8k) == 144, "block_sq4_e8k must match 144-byte Q4_K");

/* Exact 144-byte SiliQuant SQ4_E8Y super-block (4.5000 bpw == sizeof(block_q4_K_ref), Zero-LUT YMM-Direct E8) */
typedef struct {
    float    d;                 /* 4 B: FP32 super-block scale */
    uint8_t  scales[8];         /* 8 B: 8x 8-bit unsigned sub-scales (1 per 32 weights = 4 E8 blocks) */
    uint32_t cosets;            /* 4 B: 32x 1-bit D8 / (D8 + 1/2) coset selectors */
    uint8_t  qs[SQ_QK_K / 2];   /* 128 B: 256x 4-bit even-parity E8 nibbles (q_i = 2*n_i + c_e - 16) */
} block_sq4_e8y;

_Static_assert(sizeof(block_sq4_e8y) == 144, "block_sq4_e8y must match 144-byte Q4_K");

/* Exact 84-byte stock Q2_K super-block (2.6250 bpw) */
typedef struct {
    uint8_t  scales[SQ_QK_K / 16]; /* 16 B: 16x (4-bit scale | 4-bit min) */
    uint8_t  qs[SQ_QK_K / 4];      /* 64 B: 256x 2-bit unsigned codes */
    uint16_t d;                    /* 2 B: FP16 super-block scale */
    uint16_t dmin;                 /* 2 B: FP16 super-block min */
} block_q2_K_ref;

_Static_assert(sizeof(block_q2_K_ref) == 84, "block_q2_K_ref must be 84 bytes");

/* Exact 84-byte SiliQuant SQ2_E8K super-block (2.6250 bpw == sizeof(block_q2_K_ref), E8 Spherical Ball LUT) */
typedef struct {
    uint16_t d[2];              /* 4 B: two FP16 super-scales (1 per 128 weights) */
    uint8_t  scales[16];        /* 16 B: 32x 4-bit unsigned sub-scales (1 per 8D E8 block) */
    uint16_t codes[32];         /* 64 B: 32x 16-bit E8-Ball-65536 indices */
} block_sq2_e8k;

_Static_assert(sizeof(block_sq2_e8k) == 84, "block_sq2_e8k must match 84-byte Q2_K");

/* Exact 84-byte SiliQuant SQ2_E8Y super-block (2.6250 bpw == sizeof(block_q2_K_ref), Zero-LUT YMM-Direct E8) */
typedef struct {
    float    d;                 /* 4 B: FP32 super-block scale */
    uint8_t  sc_cos[16];        /* 16 B: 16x (low 6b sub-scale [0..63] per 16w | high 2b coset flags for 2 E8 blocks) */
    uint8_t  qs[SQ_QK_K / 4];   /* 64 B: 256x 2-bit even-parity E8 crumbs (q_i = 2*n_i + c_e - 4) */
} block_sq2_e8y;

_Static_assert(sizeof(block_sq2_e8y) == 84, "block_sq2_e8y must match 84-byte Q2_K");

int sq_e8k_init(void);
int sq_e8k_has_avx2(void);
const int8_t *sq_e8k_get_lut_ball_i8(void);
const int8_t *sq_e8k_get_lut_vor_i8(void);

uint16_t sq_fp32_to_fp16(float f);
float    sq_fp16_to_fp32(uint16_t h);

/* Once-per-token O(C) dual activation turn: x_tilde = H_8 (D_a^-1 x), then quantize to Q8_K */
int sq_dual_turn_and_quantize_q8k(
    const float *x,
    const float *inv_colscale,
    block_q8_K_ref *out_q8,
    int cols
);

int sq_quantize_row_q8k(const float *x, block_q8_K_ref *out_q8, int cols);

/* Exact dequantization oracles */
int sq_dequantize_row_q4k(const block_q4_K_ref *blocks, float *out, int cols);
int sq_dequantize_row_sq4_e8k(const block_sq4_e8k *blocks, float *out, int cols);
int sq_dequantize_row_sq4_e8y(const block_sq4_e8y *blocks, float *out, int cols);
int sq_dequantize_row_q2k(const block_q2_K_ref *blocks, float *out, int cols);
int sq_dequantize_row_sq2_e8k(const block_sq2_e8k *blocks, float *out, int cols);
int sq_dequantize_row_sq2_e8y(const block_sq2_e8y *blocks, float *out, int cols);

/* Exact super-block integer dot products (exposed for bit-exact integer oracle verification) */
int sq_block_int_dot_sq4_e8k_scalar(const block_sq4_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]);
int sq_block_int_dot_sq4_e8k_simd(const block_sq4_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]);
int sq_block_int_dot_sq4_e8y_scalar(const block_sq4_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot);
int sq_block_int_dot_sq4_e8y_simd(const block_sq4_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot);
int sq_block_int_dot_sq2_e8k_scalar(const block_sq2_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]);
int sq_block_int_dot_sq2_e8k_simd(const block_sq2_e8k *wb, const block_q8_K_ref *xb, int32_t out_halves[2]);
int sq_block_int_dot_sq2_e8y_scalar(const block_sq2_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot);
int sq_block_int_dot_sq2_e8y_simd(const block_sq2_e8y *wb, const block_q8_K_ref *xb, int32_t *out_dot);

/* Full GEMV kernels (y = W_rot * x_tilde_q8 or y = W * x_q8) */
int sq_gemv_q4k_q8k(const block_q4_K_ref *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols);
int sq_gemv_sq4_e8k_q8k(const block_sq4_e8k *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd);
int sq_gemv_sq4_e8y_q8k(const block_sq4_e8y *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd);
int sq_gemv_q2k_q8k(const block_q2_K_ref *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols);
int sq_gemv_sq2_e8k_q8k(const block_sq2_e8k *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd);
int sq_gemv_sq2_e8y_q8k(const block_sq2_e8y *W, const block_q8_K_ref *x_q8, float *y, int rows, int cols, int use_simd);

/* Zero-bpw Linear-RoPE k_bias separation: out = RoPE_t(k_sig) + RoPE_t(b_k) */
int sq_linear_rope_add_kbias(
    const float *k_sig,
    const float *k_bias,
    const float *cos_t,
    const float *sin_t,
    float *out_k,
    int n_kv_heads,
    int head_dim
);

/* High-resolution C11 monotonic benchmark helpers (returns median microseconds across trials) */
double sq_bench_gemv_q4k_us(const block_q4_K_ref *W, const float *x, float *y, block_q8_K_ref *scratch_q8, int rows, int cols, int warmup, int trials);
double sq_bench_gemv_sq4_us(const block_sq4_e8k *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8, int rows, int cols, int warmup, int trials);
double sq_bench_gemv_sq4y_us(const block_sq4_e8y *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8, int rows, int cols, int warmup, int trials);
double sq_bench_gemv_q2k_us(const block_q2_K_ref *W, const float *x, float *y, block_q8_K_ref *scratch_q8, int rows, int cols, int warmup, int trials);
double sq_bench_gemv_sq2_us(const block_sq2_e8k *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8, int rows, int cols, int warmup, int trials);
double sq_bench_gemv_sq2y_us(const block_sq2_e8y *W, const float *x, const float *inv_cs, float *y, block_q8_K_ref *scratch_q8, int rows, int cols, int warmup, int trials);

#ifdef __cplusplus
}
#endif

#endif /* SQ_E8K_C11_H */
