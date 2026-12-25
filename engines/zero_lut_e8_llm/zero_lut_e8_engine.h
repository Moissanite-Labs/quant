/*
 * zero_lut_e8_engine.h
 * Standalone C11 Equal-Byte Zero-LUT Register-Direct Gosset E8 Transformer Runtime & LDLQ Encoder
 *
 * Byte-exact super-block formats (256-weight super-blocks):
 *   - block_q8_K_ref : 292 bytes / 256 activations (exact ggml block_q8_K)
 *   - block_q4_K_ref : 144 bytes / 256 weights = 4.5000 bpw (stock ggml block_q4_K)
 *   - block_sq4_e8y  : 144 bytes / 256 weights = 4.5000 bpw (Zero-LUT 2E_8 = 2Z_even^8 + {0, 1_8})
 *   - block_q2_K_ref :  84 bytes / 256 weights = 2.6250 bpw (stock ggml block_q2_K)
 *   - block_sq2_e8y  :  84 bytes / 256 weights = 2.6250 bpw (Zero-LUT 2E_8 = 2Z_even^8 + {0, 1_8})
 *   - row_int2_ws    : k/4 + 4 bytes / row     = 2.0469 bpw (2-bit weight-scaled baseline)
 */

#ifndef ZERO_LUT_E8_ENGINE_H
#define ZERO_LUT_E8_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZL_QK_K 256

enum {
    ZL_FMT_INT2_WS = 1,
    ZL_FMT_Q2_K    = 2,
    ZL_FMT_SQ2_E8Y = 3,
    ZL_FMT_Q4_K    = 4,
    ZL_FMT_SQ4_E8Y = 5
};

enum {
    ZL_TURN_NONE   = 0,
    ZL_TURN_DA_H8  = 1,
    ZL_TURN_RHT128 = 2
};

typedef struct {
    float   d;
    int8_t  qs[ZL_QK_K];
    int16_t bsums[ZL_QK_K / 16];
} block_q8_K_ref;

_Static_assert(sizeof(block_q8_K_ref) == 292, "block_q8_K_ref must be 292 bytes");

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[ZL_QK_K / 2];
} block_q4_K_ref;

_Static_assert(sizeof(block_q4_K_ref) == 144, "block_q4_K_ref must be 144 bytes");

typedef struct {
    float    d;
    uint8_t  scales[8];
    uint32_t cosets;
    uint8_t  qs[ZL_QK_K / 2];
} block_sq4_e8y;

_Static_assert(sizeof(block_sq4_e8y) == 144, "block_sq4_e8y must be 144 bytes");

typedef struct {
    uint8_t  scales[ZL_QK_K / 16];
    uint8_t  qs[ZL_QK_K / 4];
    uint16_t d;
    uint16_t dmin;
} block_q2_K_ref;

_Static_assert(sizeof(block_q2_K_ref) == 84, "block_q2_K_ref must be 84 bytes");

typedef struct {
    float   d;
    uint8_t sc_cos[16];
    uint8_t qs[ZL_QK_K / 4];
} block_sq2_e8y;

_Static_assert(sizeof(block_sq2_e8y) == 84, "block_sq2_e8y must be 84 bytes");

typedef struct {
    int            rows;
    int            cols;
    int            fmt;
    size_t         row_bytes;
    const uint8_t *data;
} zl_matrix_desc;

typedef struct {
    int                   n_layers;
    int                   d_model;
    int                   d_kv;
    int                   d_ff;
    int                   vocab_size;
    int                   max_seq;
    int                   head_dim;
    int                   turn_mode;
    const float          *embed_table; /* [vocab_size, d_model] */
    const float          *norms;       /* [2 * n_layers + 1, d_model] */
    const float          *rope_trig;   /* [max_seq, head_dim] (cos[0..hd/2-1], sin[0..hd/2-1]) */
    const zl_matrix_desc *weights;     /* [n_layers * 7]: q, k, v, o, gate, up, down */
    const float          *turn_scales; /* [n_layers * (3*d_model + d_ff)] inv_cs or RHT signs, or NULL */
} zl_transformer_model;

int      zl_has_avx512_vnni(void);
uint16_t zl_fp32_to_fp16(float f);
float    zl_fp16_to_fp32(uint16_t h);
size_t   zl_row_stride_bytes(int fmt, int cols);

/* Activation turn + Q8_K super-block quantizer (0-ULP portable binary64 rounding) */
int zl_turn_and_quantize_q8k(
    const float    *x,
    const float    *aux_vec,
    int             turn_mode,
    int             cols,
    block_q8_K_ref *out_q8,
    float          *out_rotated_opt
);

/* Dequantizers for teacher-forced FP32-activation PPL & exact E8 lattice parity verification */
int zl_dequantize_matrix(
    int            fmt,
    const uint8_t *data,
    int            rows,
    int            cols,
    float         *out_f32
);

/* Strict Gosset 2E_8 parity invariant audit across all active & padded 8D blocks */
int zl_verify_e8_parity(
    int            fmt,
    const uint8_t *data,
    int            rows,
    int            cols
);

/* Fast parallel C11 quantizers (direct & 8-column block-Cholesky LDLQ) */
int zl_quantize_q2k_ls(const float *W, int rows, int cols, uint8_t *out_bytes);
int zl_quantize_q4k_ls(const float *W, int rows, int cols, uint8_t *out_bytes);
int zl_quantize_sq2_e8y_direct(const float *W_rot, int rows, int cols, uint8_t *out_bytes);
int zl_quantize_sq4_e8y_direct(const float *W_rot, int rows, int cols, uint8_t *out_bytes);

/*
 * 8-column block-Cholesky LDLQ encoders onto Zero-LUT SQ2_E8Y (84 B) and SQ4_E8Y (144 B).
 *   F_blocks : shape [n_blk, cols, 8] float32, where n_blk = cols / 8 and F_blocks[b, i, h]
 *              holds (C * C_{b,b}^-1)[i, h] for i >= 8*(b+1) (strict right-to-left feedback).
 *   L_diag   : shape [n_blk, 8, 8] float32 lower-triangular diagonal Cholesky blocks C_{b,b}.
 */
int zl_quantize_sq2_e8y_ldlq(
    const float *W_rot,
    const float *F_blocks,
    const float *L_diag,
    int          rows,
    int          cols,
    uint8_t     *out_bytes
);

int zl_quantize_sq4_e8y_ldlq(
    const float *W_rot,
    const float *F_blocks,
    const float *L_diag,
    int          rows,
    int          cols,
    uint8_t     *out_bytes
);

/* Single-matrix GEMV (use_simd: 0 = C11 scalar oracle, 1 = C11 AVX-512 VNNI / AVX2 SIMD) */
int zl_gemv_q8k(
    int                   fmt,
    const uint8_t        *W_data,
    const block_q8_K_ref *x_q8,
    float                *y,
    int                   rows,
    int                   cols,
    int                   use_simd
);

/*
 * Full persistent-thread-pool end-to-end transformer greedy decode:
 *   times_ns[2*t + 0] = quantized linear projections + activation turn ns for step t
 *   times_ns[2*t + 1] = full token decode ns (including RMSNorm, RoPE, GQA KV-cache, SwiGLU, LM head)
 */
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
);

#ifdef __cplusplus
}
#endif

#endif /* ZERO_LUT_E8_ENGINE_H */
