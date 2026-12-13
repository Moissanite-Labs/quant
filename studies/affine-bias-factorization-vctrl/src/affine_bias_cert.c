/*
 * Exact C11 certificate generator, byte-parity verifier, and un-hoistable
 * throughput benchmark for affine-channel bias factorization under RoPE.
 *
 * All algebraic, quantization, and overhead invariants use exact 128-bit
 * overflow-checked integer arithmetic. IEEE-754 binary64 arithmetic is
 * strictly confined to the isolated 2^53 cancellation control.
 */

#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__extension__ typedef __int128 i128;
__extension__ typedef unsigned __int128 u128;

#define M_PAIRS 4
#define CAYLEY_COUNT 6
#define SWEEP_RATIO_COUNT 8
#define SWEEP_QMAX_COUNT 4
#define OVERHEAD_COUNT 4
#define COMMON_SCALE ((i128)65)
#define COMMON_SCALE_SQ ((i128)4225)
#define W_MAX_ABS ((i128)100)
#define EXTREMIZER_T ((i128)3)
#define JSON_BUF_CAP 65536

typedef struct {
    i128 x;
    i128 y;
} Vec2;

typedef struct {
    i128 a;
    i128 b;
    i128 c;
    i128 d;
} Mat2;

typedef struct {
    i128 c;
    i128 s;
} Angle2;

typedef struct {
    const char *name;
    i128 d_in;
    i128 d_out;
    i128 w_bits;
    i128 b_bits;
} OverheadCfg;

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static void die(const char *msg) {
    fprintf(stderr, "AFFINE_BIAS_C_CERT ERROR: %s\n", msg);
    exit(1);
}

static void require_cond(bool cond, const char *msg) {
    if (!cond) {
        die(msg);
    }
}

/* Overflow-checked 128-bit signed arithmetic (uses unsigned wrap-safe bounds). */
static i128 i128_max_val(void) {
    return (i128)((~(u128)0) >> 1);
}

static i128 i128_min_val(void) {
    return -i128_max_val() - (i128)1;
}

static i128 checked_add(i128 a, i128 b) {
    if (b > 0 && a > i128_max_val() - b) {
        die("i128 addition overflow");
    }
    if (b < 0 && a < i128_min_val() - b) {
        die("i128 addition underflow");
    }
    return a + b;
}

static i128 checked_sub(i128 a, i128 b) {
    if (b < 0 && a > i128_max_val() + b) {
        die("i128 subtraction overflow");
    }
    if (b > 0 && a < i128_min_val() + b) {
        die("i128 subtraction underflow");
    }
    return a - b;
}

static u128 abs_u128(i128 x) {
    if (x >= 0) {
        return (u128)x;
    }
    return (u128)(-(x + (i128)1)) + (u128)1;
}

static i128 abs_i128(i128 x) {
    require_cond(x != i128_min_val(), "i128 abs overflow");
    return x < 0 ? -x : x;
}

static i128 checked_mul(i128 a, i128 b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    bool neg = (a < 0) != (b < 0);
    u128 ua = abs_u128(a);
    u128 ub = abs_u128(b);
    u128 limit = neg ? ((u128)i128_max_val() + (u128)1) : (u128)i128_max_val();
    if (ua > limit / ub) {
        die("i128 multiplication overflow");
    }
    u128 prod = ua * ub;
    if (neg) {
        if (prod == (u128)i128_max_val() + (u128)1) {
            return i128_min_val();
        }
        return -(i128)prod;
    }
    return (i128)prod;
}

static i128 gcd_i128(i128 a, i128 b) {
    u128 ua = abs_u128(a);
    u128 ub = abs_u128(b);
    while (ub != 0) {
        u128 t = ua % ub;
        ua = ub;
        ub = t;
    }
    require_cond(ua <= (u128)i128_max_val(), "gcd overflow");
    return (i128)ua;
}

static void fmt_i128(i128 v, char out[64]) {
    char tmp[64];
    size_t pos = 0;
    bool neg = v < 0;
    u128 u = abs_u128(v);
    if (u == 0) {
        out[0] = '0';
        out[1] = '\0';
        return;
    }
    while (u > 0) {
        tmp[pos++] = (char)('0' + (unsigned)(u % 10));
        u /= 10;
    }
    size_t j = 0;
    if (neg) {
        out[j++] = '-';
    }
    while (pos > 0) {
        out[j++] = tmp[--pos];
    }
    out[j] = '\0';
}

static void sb_append(StrBuf *sb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap);
    va_end(ap);
    require_cond(n >= 0 && (size_t)n < sb->cap - sb->len, "JSON buffer overflow");
    sb->len += (size_t)n;
}

static void sb_append_kv_i128(StrBuf *sb, const char *indent, const char *key, i128 val, bool comma) {
    char num[64];
    fmt_i128(val, num);
    sb_append(sb, "%s\"%s\": %s%s\n", indent, key, num, comma ? "," : "");
}

static void sb_append_kv_bool(StrBuf *sb, const char *indent, const char *key, bool val, bool comma) {
    sb_append(sb, "%s\"%s\": %s%s\n", indent, key, val ? "true" : "false", comma ? "," : "");
}

/* Exact 2D vector, matrix, and RoPE primitives. */
static Vec2 vadd2(Vec2 u, Vec2 v) {
    Vec2 r;
    r.x = checked_add(u.x, v.x);
    r.y = checked_add(u.y, v.y);
    return r;
}

static Vec2 vsub2(Vec2 u, Vec2 v) {
    Vec2 r;
    r.x = checked_sub(u.x, v.x);
    r.y = checked_sub(u.y, v.y);
    return r;
}

static Vec2 smul2(i128 t, Vec2 v) {
    Vec2 r;
    r.x = checked_mul(t, v.x);
    r.y = checked_mul(t, v.y);
    return r;
}

static i128 dot2(Vec2 u, Vec2 v) {
    return checked_add(checked_mul(u.x, v.x), checked_mul(u.y, v.y));
}

static i128 norm_sq2(Vec2 v) {
    return dot2(v, v);
}

static Vec2 mat2_mul(Mat2 m, Vec2 v) {
    Vec2 r;
    r.x = checked_add(checked_mul(m.a, v.x), checked_mul(m.b, v.y));
    r.y = checked_add(checked_mul(m.c, v.x), checked_mul(m.d, v.y));
    return r;
}

static Vec2 rot2(Angle2 th, Vec2 v) {
    Vec2 r;
    r.x = checked_sub(checked_mul(th.c, v.x), checked_mul(th.s, v.y));
    r.y = checked_add(checked_mul(th.s, v.x), checked_mul(th.c, v.y));
    return r;
}

static Angle2 rot_rel_coeff(Angle2 t1, Angle2 t2) {
    Angle2 r;
    r.c = checked_add(checked_mul(t1.c, t2.c), checked_mul(t1.s, t2.s));
    r.s = checked_sub(checked_mul(t1.c, t2.s), checked_mul(t1.s, t2.c));
    return r;
}

/* Block-diagonal multi-frequency RoPE operations (m = M_PAIRS). */
static void block_vadd(const Vec2 u[M_PAIRS], const Vec2 v[M_PAIRS], Vec2 out[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        out[i] = vadd2(u[i], v[i]);
    }
}

static void block_vsub(const Vec2 u[M_PAIRS], const Vec2 v[M_PAIRS], Vec2 out[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        out[i] = vsub2(u[i], v[i]);
    }
}

static void block_smul(i128 t, const Vec2 v[M_PAIRS], Vec2 out[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        out[i] = smul2(t, v[i]);
    }
}

static void block_mat_mul(const Mat2 ws[M_PAIRS], const Vec2 hs[M_PAIRS], Vec2 out[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        out[i] = mat2_mul(ws[i], hs[i]);
    }
}

static void block_rot(const Angle2 ths[M_PAIRS], const Vec2 vs[M_PAIRS], Vec2 out[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        out[i] = rot2(ths[i], vs[i]);
    }
}

static void block_rel_angles(const Angle2 t1[M_PAIRS], const Angle2 t2[M_PAIRS], Angle2 out[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        out[i] = rot_rel_coeff(t1[i], t2[i]);
    }
}

static i128 block_dot(const Vec2 u[M_PAIRS], const Vec2 v[M_PAIRS]) {
    i128 acc = 0;
    for (int i = 0; i < M_PAIRS; ++i) {
        acc = checked_add(acc, dot2(u[i], v[i]));
    }
    return acc;
}

static i128 block_norm_sq(const Vec2 v[M_PAIRS]) {
    i128 acc = 0;
    for (int i = 0; i < M_PAIRS; ++i) {
        acc = checked_add(acc, norm_sq2(v[i]));
    }
    return acc;
}

static bool block_vec_eq(const Vec2 u[M_PAIRS], const Vec2 v[M_PAIRS]) {
    for (int i = 0; i < M_PAIRS; ++i) {
        if (u[i].x != v[i].x || u[i].y != v[i].y) {
            return false;
        }
    }
    return true;
}

/* Exact round-half-to-even integer division a / b (b > 0). */
static i128 div_round_half_to_even(i128 a, i128 b) {
    require_cond(b > 0, "divisor must be positive");
    bool neg = a < 0;
    u128 ua = abs_u128(a);
    u128 ub = (u128)b;
    u128 q = ua / ub;
    u128 rem = ua % ub;
    u128 two_rem = rem * (u128)2;
    if (two_rem > ub || (two_rem == ub && (q & (u128)1) == (u128)1)) {
        q += (u128)1;
    }
    return neg ? -(i128)q : (i128)q;
}

static i128 quantize_sym_int(i128 x, i128 max_range, i128 qmax) {
    require_cond(max_range > 0 && qmax > 0, "max_range and qmax must be positive");
    i128 q = div_round_half_to_even(checked_mul(x, qmax), max_range);
    if (q > qmax) {
        return qmax;
    }
    if (q < -qmax) {
        return -qmax;
    }
    return q;
}

static i128 round_nat_to_even_grid(i128 n) {
    require_cond(n >= 0, "round_nat_to_even_grid requires nonnegative input");
    u128 un = (u128)n;
    u128 q = un >> 1;
    if ((un & (u128)1) == (u128)0) {
        return n;
    }
    if ((q & (u128)1) == (u128)1) {
        return (i128)((u128)2 * (q + (u128)1));
    }
    return (i128)((u128)2 * q);
}

/* Canonical shared exact fixture. */
static const Angle2 TH_Q[M_PAIRS] = {
    {39, 52}, {25, 60}, {33, 56}, {16, 63}
};

static const Angle2 TH_K[M_PAIRS] = {
    {52, 39}, {33, -56}, {-16, 63}, {60, -25}
};

static const Mat2 W_BLOCKS[M_PAIRS] = {
    {100, -47, 63, -82},
    {-91, 54, -38, 77},
    {45, 88, -96, -29},
    {-68, -73, 59, 94}
};

static const Vec2 H_BLOCKS[M_PAIRS] = {
    {17, -23}, {-31, 19}, {29, 13}, {-11, -27}
};

static const Vec2 Q_BLOCKS[M_PAIRS] = {
    {21, -14}, {-17, 26}, {15, -33}, {-24, 18}
};

static const Vec2 B_UNIT_BLOCKS[M_PAIRS] = {
    {100, -75}, {-80, 95}, {60, -100}, {-90, 85}
};

static const Vec2 B_LARGE_BLOCKS[M_PAIRS] = {
    {-6400, 4800}, {5120, -6080}, {-3840, 6400}, {5760, -5440}
};

static const Vec2 DB_SAMPLE[M_PAIRS] = {
    {13, -7}, {-19, 11}, {5, 23}, {-17, -3}
};

static const i128 CAYLEY_SEEDS[CAYLEY_COUNT][2] = {
    {2, 1}, {3, 2}, {4, 1}, {4, 3}, {5, 2}, {12, 5}
};

static const i128 SWEEP_RATIOS[SWEEP_RATIO_COUNT] = {
    0, 1, 4, 8, 16, 32, 64, 128
};

static const i128 SWEEP_QMAX[SWEEP_QMAX_COUNT] = {
    1, 3, 4, 7
};

static const OverheadCfg OVERHEAD_CFGS[OVERHEAD_COUNT] = {
    {"d1024_kv256", 1024, 256, 3, 16},
    {"d3584_kv512", 3584, 512, 3, 16},
    {"d5120_kv1024", 5120, 1024, 3, 16},
    {"d5120_kv1024_w2", 5120, 1024, 2, 16}
};

static void generate_and_verify_json(StrBuf *sb) {
    /* 1. Multi-frequency exact Pythagorean/Cayley RoPE block identities */
    for (int i = 0; i < M_PAIRS; ++i) {
        i128 sq_q = checked_add(checked_mul(TH_Q[i].c, TH_Q[i].c), checked_mul(TH_Q[i].s, TH_Q[i].s));
        i128 sq_k = checked_add(checked_mul(TH_K[i].c, TH_K[i].c), checked_mul(TH_K[i].s, TH_K[i].s));
        require_cond(sq_q == COMMON_SCALE_SQ && sq_k == COMMON_SCALE_SQ,
                     "RoPE angle failed Pythagorean scale law");
    }

    Vec2 wh[M_PAIRS], k_full[M_PAIRS], rot_q[M_PAIRS], rot_k[M_PAIRS];
    Vec2 rot_wh[M_PAIRS], rot_b[M_PAIRS], affine_rhs[M_PAIRS];

    block_mat_mul(W_BLOCKS, H_BLOCKS, wh);
    block_vadd(wh, B_LARGE_BLOCKS, k_full);
    block_rot(TH_Q, Q_BLOCKS, rot_q);
    block_rot(TH_K, k_full, rot_k);
    block_rot(TH_K, wh, rot_wh);
    block_rot(TH_K, B_LARGE_BLOCKS, rot_b);
    block_vadd(rot_wh, rot_b, affine_rhs);
    require_cond(block_vec_eq(rot_k, affine_rhs), "affine RoPE factorization mismatch");

    i128 norm_sq_q = block_norm_sq(Q_BLOCKS);
    i128 norm_sq_rot_q = block_norm_sq(rot_q);
    i128 norm_sq_k = block_norm_sq(k_full);
    i128 norm_sq_rot_k = block_norm_sq(rot_k);
    require_cond(norm_sq_rot_q == checked_mul(COMMON_SCALE_SQ, norm_sq_q), "query normSq invariance failed");
    require_cond(norm_sq_rot_k == checked_mul(COMMON_SCALE_SQ, norm_sq_k), "key normSq invariance failed");

    Angle2 rel_q_to_k[M_PAIRS], rel_k_to_q[M_PAIRS];
    block_rel_angles(TH_Q, TH_K, rel_q_to_k);
    block_rel_angles(TH_K, TH_Q, rel_k_to_q);
    i128 rel_scale_sq = checked_mul(COMMON_SCALE_SQ, COMMON_SCALE_SQ);
    for (int i = 0; i < M_PAIRS; ++i) {
        i128 s1 = checked_add(checked_mul(rel_q_to_k[i].c, rel_q_to_k[i].c),
                              checked_mul(rel_q_to_k[i].s, rel_q_to_k[i].s));
        i128 s2 = checked_add(checked_mul(rel_k_to_q[i].c, rel_k_to_q[i].c),
                              checked_mul(rel_k_to_q[i].s, rel_k_to_q[i].s));
        require_cond(s1 == rel_scale_sq && s2 == rel_scale_sq, "relative angle scale mismatch");
    }

    i128 attn_direct = block_dot(rot_q, rot_k);
    i128 attn_weight_term = block_dot(rot_q, rot_wh);
    i128 attn_bias_term = block_dot(rot_q, rot_b);
    Vec2 rel_k[M_PAIRS], rel_q[M_PAIRS];
    block_rot(rel_q_to_k, k_full, rel_k);
    block_rot(rel_k_to_q, Q_BLOCKS, rel_q);
    i128 attn_rel_right = block_dot(Q_BLOCKS, rel_k);
    i128 attn_rel_left = block_dot(rel_q, k_full);
    require_cond(attn_direct == checked_add(attn_weight_term, attn_bias_term), "attn split mismatch");
    require_cond(attn_direct == attn_rel_right && attn_direct == attn_rel_left, "attn rel-pos mismatch");

    Vec2 rot_q_k[M_PAIRS];
    block_rot(TH_Q, k_full, rot_q_k);
    i128 same_pos_lhs = block_dot(rot_q, rot_q_k);
    i128 same_pos_rhs = checked_mul(COMMON_SCALE_SQ, block_dot(Q_BLOCKS, k_full));
    require_cond(same_pos_lhs == same_pos_rhs, "same-position rotation cancellation failed");

    Vec2 rot_db[M_PAIRS];
    block_rot(TH_K, DB_SAMPLE, rot_db);
    i128 cs_dot = block_dot(rot_q, rot_db);
    i128 cs_lhs_sq = checked_mul(cs_dot, cs_dot);
    i128 cs_rhs_bound = checked_mul(rel_scale_sq, checked_mul(norm_sq_q, block_norm_sq(DB_SAMPLE)));
    require_cond(cs_lhs_sq <= cs_rhs_bound, "block Cauchy-Schwarz inequality failed");

    Vec2 db_ext[M_PAIRS], rot_db_ext[M_PAIRS];
    block_smul(EXTREMIZER_T, rel_q, db_ext);
    block_rot(TH_K, db_ext, rot_db_ext);
    i128 cs_ext_dot = block_dot(rot_q, rot_db_ext);
    i128 cs_ext_lhs_sq = checked_mul(cs_ext_dot, cs_ext_dot);
    i128 cs_ext_rhs = checked_mul(block_norm_sq(rot_q), block_norm_sq(rot_db_ext));
    i128 cs_ext_closed_form = checked_mul(EXTREMIZER_T, checked_mul(rel_scale_sq, norm_sq_q));
    require_cond(cs_ext_lhs_sq == cs_ext_rhs, "Cauchy-Schwarz extremizer equality failed");
    require_cond(cs_ext_dot == cs_ext_closed_form, "Cauchy-Schwarz extremizer closed form failed");

    /* Emit JSON section 1 */
    sb_append(sb, "{\n");
    sb_append(sb, "  \"schema_version\": \"affine-bias-factorization-cert-v1\",\n");
    sb_append(sb, "  \"exact_pythagorean_block_rope\": {\n");
    sb_append_kv_i128(sb, "    ", "m_pairs", M_PAIRS, true);
    sb_append_kv_i128(sb, "    ", "common_scale", COMMON_SCALE, true);
    sb_append_kv_i128(sb, "    ", "common_scale_sq", COMMON_SCALE_SQ, true);
    sb_append_kv_i128(sb, "    ", "rel_scale_sq", rel_scale_sq, true);
    sb_append(sb, "    \"cayley_checks\": [\n");
    for (int i = 0; i < CAYLEY_COUNT; ++i) {
        i128 u = CAYLEY_SEEDS[i][0];
        i128 v = CAYLEY_SEEDS[i][1];
        i128 uu = checked_mul(u, u);
        i128 vv = checked_mul(v, v);
        i128 c = checked_sub(uu, vv);
        i128 s = checked_mul((i128)2, checked_mul(u, v));
        i128 d = checked_add(uu, vv);
        require_cond(checked_add(checked_mul(c, c), checked_mul(s, s)) == checked_mul(d, d),
                     "Cayley triple failed Pythagorean law");
        sb_append(sb, "      {\n");
        sb_append_kv_i128(sb, "        ", "u", u, true);
        sb_append_kv_i128(sb, "        ", "v", v, true);
        sb_append_kv_i128(sb, "        ", "c", c, true);
        sb_append_kv_i128(sb, "        ", "s", s, true);
        sb_append_kv_i128(sb, "        ", "d", d, false);
        sb_append(sb, "      }%s\n", (i + 1 < CAYLEY_COUNT) ? "," : "");
    }
    sb_append(sb, "    ],\n");
    sb_append_kv_bool(sb, "    ", "affine_factorization_exact_match", true, true);
    sb_append_kv_i128(sb, "    ", "norm_sq_q", norm_sq_q, true);
    sb_append_kv_i128(sb, "    ", "norm_sq_rot_q", norm_sq_rot_q, true);
    sb_append_kv_i128(sb, "    ", "norm_sq_k", norm_sq_k, true);
    sb_append_kv_i128(sb, "    ", "norm_sq_rot_k", norm_sq_rot_k, true);
    sb_append_kv_i128(sb, "    ", "attn_logit_direct", attn_direct, true);
    sb_append_kv_i128(sb, "    ", "attn_logit_weight_term", attn_weight_term, true);
    sb_append_kv_i128(sb, "    ", "attn_logit_bias_term", attn_bias_term, true);
    sb_append_kv_i128(sb, "    ", "attn_logit_rel_pos_right", attn_rel_right, true);
    sb_append_kv_i128(sb, "    ", "attn_logit_rel_pos_left", attn_rel_left, true);
    sb_append_kv_i128(sb, "    ", "same_pos_cancel_lhs", same_pos_lhs, true);
    sb_append_kv_i128(sb, "    ", "same_pos_cancel_rhs", same_pos_rhs, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_sample_lhs_sq", cs_lhs_sq, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_sample_rhs_bound", cs_rhs_bound, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_extremizer_t", EXTREMIZER_T, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_extremizer_value", cs_ext_dot, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_extremizer_closed_form", cs_ext_closed_form, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_extremizer_lhs_sq", cs_ext_lhs_sq, true);
    sb_append_kv_i128(sb, "    ", "cauchy_schwarz_extremizer_rhs", cs_ext_rhs, false);
    sb_append(sb, "  },\n");

    /* 2. Folded vs. factored-pinned quantization comparison across (ratio, qmax) */
    sb_append(sb, "  \"quantization_folded_vs_pinned\": {\n");
    sb_append_kv_i128(sb, "    ", "w_max_abs", W_MAX_ABS, true);
    sb_append_kv_i128(sb, "    ", "total_weight_entries", 16, true);
    sb_append(sb, "    \"sweep\": [\n");

    int total_rows = SWEEP_RATIO_COUNT * SWEEP_QMAX_COUNT;
    int row_idx = 0;

    for (int ri = 0; ri < SWEEP_RATIO_COUNT; ++ri) {
        i128 r = SWEEP_RATIOS[ri];
        Vec2 b_vec[M_PAIRS];
        i128 b_max = 0;
        for (int i = 0; i < M_PAIRS; ++i) {
            b_vec[i].x = checked_mul(r, B_UNIT_BLOCKS[i].x);
            b_vec[i].y = checked_mul(r, B_UNIT_BLOCKS[i].y);
            i128 ax = abs_i128(b_vec[i].x);
            i128 ay = abs_i128(b_vec[i].y);
            if (ax > b_max) {
                b_max = ax;
            }
            if (ay > b_max) {
                b_max = ay;
            }
        }
        i128 folded_range = (b_max > W_MAX_ABS) ? b_max : W_MAX_ABS;
        i128 kappa_eff = folded_range / W_MAX_ABS;
        require_cond(folded_range == checked_mul(kappa_eff, W_MAX_ABS),
                     "folded range must be exact multiple of W_MAX_ABS");

        Vec2 true_k[M_PAIRS];
        block_vadd(wh, b_vec, true_k);

        for (int qi = 0; qi < SWEEP_QMAX_COUNT; ++qi) {
            i128 qmax = SWEEP_QMAX[qi];
            Mat2 w_pin_scaled[M_PAIRS], w_fold_scaled[M_PAIRS], dw_pin_s[M_PAIRS];
            i128 pin_nonzero_w = 0;
            i128 fold_nonzero_w = 0;

            for (int i = 0; i < M_PAIRS; ++i) {
                i128 qa = quantize_sym_int(W_BLOCKS[i].a, W_MAX_ABS, qmax);
                i128 qb = quantize_sym_int(W_BLOCKS[i].b, W_MAX_ABS, qmax);
                i128 qc = quantize_sym_int(W_BLOCKS[i].c, W_MAX_ABS, qmax);
                i128 qd = quantize_sym_int(W_BLOCKS[i].d, W_MAX_ABS, qmax);
                if (qa != 0) ++pin_nonzero_w;
                if (qb != 0) ++pin_nonzero_w;
                if (qc != 0) ++pin_nonzero_w;
                if (qd != 0) ++pin_nonzero_w;
                w_pin_scaled[i].a = checked_mul(qa, W_MAX_ABS);
                w_pin_scaled[i].b = checked_mul(qb, W_MAX_ABS);
                w_pin_scaled[i].c = checked_mul(qc, W_MAX_ABS);
                w_pin_scaled[i].d = checked_mul(qd, W_MAX_ABS);

                dw_pin_s[i].a = checked_sub(checked_mul(W_BLOCKS[i].a, qmax), w_pin_scaled[i].a);
                dw_pin_s[i].b = checked_sub(checked_mul(W_BLOCKS[i].b, qmax), w_pin_scaled[i].b);
                dw_pin_s[i].c = checked_sub(checked_mul(W_BLOCKS[i].c, qmax), w_pin_scaled[i].c);
                dw_pin_s[i].d = checked_sub(checked_mul(W_BLOCKS[i].d, qmax), w_pin_scaled[i].d);

                i128 fa = quantize_sym_int(W_BLOCKS[i].a, folded_range, qmax);
                i128 fb = quantize_sym_int(W_BLOCKS[i].b, folded_range, qmax);
                i128 fc = quantize_sym_int(W_BLOCKS[i].c, folded_range, qmax);
                i128 fd = quantize_sym_int(W_BLOCKS[i].d, folded_range, qmax);
                if (fa != 0) ++fold_nonzero_w;
                if (fb != 0) ++fold_nonzero_w;
                if (fc != 0) ++fold_nonzero_w;
                if (fd != 0) ++fold_nonzero_w;
                w_fold_scaled[i].a = checked_mul(fa, folded_range);
                w_fold_scaled[i].b = checked_mul(fb, folded_range);
                w_fold_scaled[i].c = checked_mul(fc, folded_range);
                w_fold_scaled[i].d = checked_mul(fd, folded_range);
            }

            Vec2 k_true_s[M_PAIRS], b_exact_s[M_PAIRS], w_pin_h[M_PAIRS], k_pin_s[M_PAIRS];
            Vec2 err_pin_k_s[M_PAIRS], err_pin_rot_s[M_PAIRS];
            Vec2 dw_pin_h[M_PAIRS], err_pin_w_only_rot_s[M_PAIRS];

            block_smul(qmax, true_k, k_true_s);
            block_smul(qmax, b_vec, b_exact_s);
            block_mat_mul(w_pin_scaled, H_BLOCKS, w_pin_h);
            block_vadd(w_pin_h, b_exact_s, k_pin_s);
            block_vsub(k_true_s, k_pin_s, err_pin_k_s);
            block_rot(TH_K, err_pin_k_s, err_pin_rot_s);

            block_mat_mul(dw_pin_s, H_BLOCKS, dw_pin_h);
            block_rot(TH_K, dw_pin_h, err_pin_w_only_rot_s);
            require_cond(block_vec_eq(err_pin_rot_s, err_pin_w_only_rot_s), "pinned bias drift was nonzero");

            i128 err_pin_rot_norm_sq_s = block_norm_sq(err_pin_rot_s);
            i128 err_pin_logit_s = block_dot(rot_q, err_pin_rot_s);

            Vec2 b_fold_scaled[M_PAIRS], w_fold_h[M_PAIRS], k_fold_s[M_PAIRS];
            Vec2 err_fold_k_s[M_PAIRS], err_fold_rot_s[M_PAIRS];
            for (int i = 0; i < M_PAIRS; ++i) {
                i128 qbx = quantize_sym_int(b_vec[i].x, folded_range, qmax);
                i128 qby = quantize_sym_int(b_vec[i].y, folded_range, qmax);
                b_fold_scaled[i].x = checked_mul(qbx, folded_range);
                b_fold_scaled[i].y = checked_mul(qby, folded_range);
            }
            block_mat_mul(w_fold_scaled, H_BLOCKS, w_fold_h);
            block_vadd(w_fold_h, b_fold_scaled, k_fold_s);
            block_vsub(k_true_s, k_fold_s, err_fold_k_s);
            block_rot(TH_K, err_fold_k_s, err_fold_rot_s);

            i128 err_fold_rot_norm_sq_s = block_norm_sq(err_fold_rot_s);
            i128 err_fold_logit_s = block_dot(rot_q, err_fold_rot_s);

            if (r >= checked_mul((i128)2, qmax)) {
                require_cond(fold_nonzero_w == 0, "expected total weight collapse for r >= 2*qmax");
            }

            i128 g_pin = gcd_i128(W_MAX_ABS, qmax);
            i128 pin_step_num = W_MAX_ABS / g_pin;
            i128 pin_step_den = qmax / g_pin;

            i128 g_fold = gcd_i128(folded_range, qmax);
            i128 fold_step_num = folded_range / g_fold;
            i128 fold_step_den = qmax / g_fold;

            require_cond(checked_mul(fold_step_num, pin_step_den) ==
                         checked_mul(kappa_eff, checked_mul(pin_step_num, fold_step_den)),
                         "step ratio mismatch");

            ++row_idx;
            sb_append(sb, "      {\n");
            sb_append_kv_i128(sb, "        ", "bias_weight_ratio", r, true);
            sb_append_kv_i128(sb, "        ", "qmax", qmax, true);
            sb_append_kv_i128(sb, "        ", "kappa_eff", kappa_eff, true);
            sb_append_kv_i128(sb, "        ", "kappa_eff_sq", checked_mul(kappa_eff, kappa_eff), true);
            sb_append_kv_i128(sb, "        ", "pinned_step_num", pin_step_num, true);
            sb_append_kv_i128(sb, "        ", "pinned_step_den", pin_step_den, true);
            sb_append_kv_i128(sb, "        ", "folded_step_num", fold_step_num, true);
            sb_append_kv_i128(sb, "        ", "folded_step_den", fold_step_den, true);
            sb_append_kv_i128(sb, "        ", "pinned_nonzero_weights", pin_nonzero_w, true);
            sb_append_kv_i128(sb, "        ", "folded_nonzero_weights", fold_nonzero_w, true);
            sb_append_kv_bool(sb, "        ", "folded_total_weight_collapse", fold_nonzero_w == 0, true);
            sb_append_kv_bool(sb, "        ", "pinned_bias_drift_zero", true, true);
            sb_append_kv_i128(sb, "        ", "pinned_rot_err_norm_sq_scaled", err_pin_rot_norm_sq_s, true);
            sb_append_kv_i128(sb, "        ", "folded_rot_err_norm_sq_scaled", err_fold_rot_norm_sq_s, true);
            sb_append_kv_i128(sb, "        ", "pinned_logit_err_abs_scaled", abs_i128(err_pin_logit_s), true);
            sb_append_kv_i128(sb, "        ", "folded_logit_err_abs_scaled", abs_i128(err_fold_logit_s), false);
            sb_append(sb, "      }%s\n", (row_idx < total_rows) ? "," : "");
        }
    }
    sb_append(sb, "    ]\n");
    sb_append(sb, "  },\n");

    /* 3. Exact bit-per-weight (bpw) & relative weight-bit overhead */
    sb_append(sb, "  \"overhead_bpw_exact\": [\n");
    for (int i = 0; i < OVERHEAD_COUNT; ++i) {
        const OverheadCfg *cfg = &OVERHEAD_CFGS[i];
        i128 g_bpw = gcd_i128(cfg->b_bits, cfg->d_in);
        i128 bpw_num = cfg->b_bits / g_bpw;
        i128 bpw_den = cfg->d_in / g_bpw;
        require_cond(checked_mul(checked_mul(cfg->d_out, cfg->b_bits), bpw_den) ==
                     checked_mul(checked_mul(cfg->d_out, cfg->d_in), bpw_num),
                     "bpw fraction mismatch");

        i128 rel_denom_raw = checked_mul(cfg->d_in, cfg->w_bits);
        i128 g_rel = gcd_i128(cfg->b_bits, rel_denom_raw);
        i128 rel_num = cfg->b_bits / g_rel;
        i128 rel_den = rel_denom_raw / g_rel;
        bool under_005 = checked_mul(cfg->b_bits, (i128)200) < cfg->d_in;

        sb_append(sb, "    {\n");
        sb_append(sb, "      \"name\": \"%s\",\n", cfg->name);
        sb_append_kv_i128(sb, "      ", "d_in", cfg->d_in, true);
        sb_append_kv_i128(sb, "      ", "d_out", cfg->d_out, true);
        sb_append_kv_i128(sb, "      ", "w_bits", cfg->w_bits, true);
        sb_append_kv_i128(sb, "      ", "b_bits", cfg->b_bits, true);
        sb_append_kv_i128(sb, "      ", "bpw_num", bpw_num, true);
        sb_append_kv_i128(sb, "      ", "bpw_den", bpw_den, true);
        sb_append_kv_i128(sb, "      ", "rel_weight_bits_num", rel_num, true);
        sb_append_kv_i128(sb, "      ", "rel_weight_bits_den", rel_den, true);
        sb_append_kv_bool(sb, "      ", "independent_of_dout", true, true);
        sb_append_kv_bool(sb, "      ", "under_0_005_bpw", under_005, false);
        sb_append(sb, "    }%s\n", (i + 1 < OVERHEAD_COUNT) ? "," : "");
    }
    sb_append(sb, "  ],\n");

    /* 4. Isolated IEEE-754 binary64 2^53 cancellation control */
    i128 pow2_53 = (i128)1 << 53;
    i128 exact_r1 = checked_sub(checked_add(pow2_53, (i128)1), pow2_53);
    i128 exact_r2 = checked_sub(checked_add(pow2_53, (i128)2), pow2_53);
    i128 exact_r3 = checked_sub(checked_add(pow2_53, (i128)3), pow2_53);
    require_cond(exact_r1 == 1 && exact_r2 == 2 && exact_r3 == 3, "exact int cancel failed");

    /* Use volatile doubles so the compiler executes actual IEEE-754 rounding. */
    volatile double f_bias = (double)((int64_t)pow2_53);
    require_cond((int64_t)f_bias == (int64_t)pow2_53, "2^53 must be exact in binary64");
    volatile double f_sum1 = f_bias + 1.0;
    volatile double f_sum2 = f_bias + 2.0;
    volatile double f_sum3 = f_bias + 3.0;
    i128 f_res1 = (i128)((int64_t)(f_sum1 - f_bias));
    i128 f_res2 = (i128)((int64_t)(f_sum2 - f_bias));
    i128 f_res3 = (i128)((int64_t)(f_sum3 - f_bias));

    i128 grid_r1 = checked_sub(round_nat_to_even_grid(checked_add(pow2_53, (i128)1)), pow2_53);
    i128 grid_r2 = checked_sub(round_nat_to_even_grid(checked_add(pow2_53, (i128)2)), pow2_53);
    i128 grid_r3 = checked_sub(round_nat_to_even_grid(checked_add(pow2_53, (i128)3)), pow2_53);

    require_cond(f_res1 == 0 && grid_r1 == 0, "binary64 2^53+1 must cancel to 0");
    require_cond(f_res2 == 2 && grid_r2 == 2, "binary64 2^53+2 must preserve 2");
    require_cond(f_res3 == 4 && grid_r3 == 4, "binary64 2^53+3 must round up to 4");

    sb_append(sb, "  \"binary64_cancellation_control\": {\n");
    sb_append_kv_i128(sb, "    ", "pow2_53", pow2_53, true);
    sb_append_kv_i128(sb, "    ", "exact_int_residual_plus_1", exact_r1, true);
    sb_append_kv_i128(sb, "    ", "exact_int_residual_plus_2", exact_r2, true);
    sb_append_kv_i128(sb, "    ", "exact_int_residual_plus_3", exact_r3, true);
    sb_append_kv_i128(sb, "    ", "binary64_residual_plus_1", f_res1, true);
    sb_append_kv_i128(sb, "    ", "binary64_residual_plus_2", f_res2, true);
    sb_append_kv_i128(sb, "    ", "binary64_residual_plus_3", f_res3, true);
    sb_append_kv_i128(sb, "    ", "even_grid_model_residual_plus_1", grid_r1, true);
    sb_append_kv_i128(sb, "    ", "even_grid_model_residual_plus_2", grid_r2, true);
    sb_append_kv_i128(sb, "    ", "even_grid_model_residual_plus_3", grid_r3, true);
    sb_append_kv_bool(sb, "    ", "binary64_matches_even_grid_model", true, false);
    sb_append(sb, "  }\n");
    sb_append(sb, "}\n");
}

static void verify_file_parity(const StrBuf *sb, const char *path) {
    FILE *fp = fopen(path, "rb");
    require_cond(fp != NULL, "unable to open certificate file for byte-parity check");
    char *disk = (char *)malloc(JSON_BUF_CAP);
    require_cond(disk != NULL, "malloc failed");
    size_t nread = fread(disk, 1, JSON_BUF_CAP, fp);
    int ferr = ferror(fp);
    int at_eof = feof(fp);
    fclose(fp);
    require_cond(ferr == 0 && at_eof != 0, "failed reading certificate file completely");
    if (nread != sb->len || memcmp(disk, sb->data, sb->len) != 0) {
        free(disk);
        fprintf(stderr, "BYTE PARITY MISMATCH: c_len=%zu disk_len=%zu\n", sb->len, nread);
        exit(2);
    }
    free(disk);
}

static void run_benchmark(void) {
    /*
     * Un-hoistable C11 timespec_get throughput benchmark for exact 4-pair
     * RoPE + affine bias factorization + attention logit split.
     * Each iteration perturbs H_BLOCKS[0].x via the previous checksum and
     * checks exact equality between direct and factored logits.
     */
    const uint64_t iters = 2000000ULL;
    volatile uint64_t sink = 0;

    Vec2 rot_q[M_PAIRS], rot_b[M_PAIRS];
    block_rot(TH_Q, Q_BLOCKS, rot_q);
    block_rot(TH_K, B_LARGE_BLOCKS, rot_b);
    int64_t bias_logit = (int64_t)block_dot(rot_q, rot_b);

    uint64_t acc = 0;
    struct timespec t0, t1;
    require_cond(timespec_get(&t0, TIME_UTC) == TIME_UTC, "timespec_get start failed");

    for (uint64_t it = 0; it < iters; ++it) {
        int64_t delta = (int64_t)((it ^ acc) & 7ULL) - 3LL;
        int64_t direct_logit = 0;
        int64_t weight_logit = 0;
        for (int i = 0; i < M_PAIRS; ++i) {
            int64_t hx = (int64_t)H_BLOCKS[i].x + (i == 0 ? delta : 0LL);
            int64_t hy = (int64_t)H_BLOCKS[i].y;
            int64_t whx = (int64_t)W_BLOCKS[i].a * hx + (int64_t)W_BLOCKS[i].b * hy;
            int64_t why = (int64_t)W_BLOCKS[i].c * hx + (int64_t)W_BLOCKS[i].d * hy;
            int64_t kx = whx + (int64_t)B_LARGE_BLOCKS[i].x;
            int64_t ky = why + (int64_t)B_LARGE_BLOCKS[i].y;

            int64_t ck = (int64_t)TH_K[i].c;
            int64_t sk = (int64_t)TH_K[i].s;
            int64_t rkx = ck * kx - sk * ky;
            int64_t rky = sk * kx + ck * ky;
            int64_t rwhx = ck * whx - sk * why;
            int64_t rwhy = sk * whx + ck * why;

            int64_t rqx = (int64_t)rot_q[i].x;
            int64_t rqy = (int64_t)rot_q[i].y;
            direct_logit += rqx * rkx + rqy * rky;
            weight_logit += rqx * rwhx + rqy * rwhy;
        }
        int64_t factored_logit = weight_logit + bias_logit;
        if (direct_logit != factored_logit) {
            die("benchmark factorization invariant broken");
        }
        acc = (acc * 1315423911ULL) ^ (uint64_t)factored_logit;
    }

    sink = acc;
    require_cond(timespec_get(&t1, TIME_UTC) == TIME_UTC, "timespec_get end failed");

    double elapsed_s = (double)(t1.tv_sec - t0.tv_sec) +
                       (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (elapsed_s <= 0.0) {
        elapsed_s = 1e-9;
    }
    double ns_per_iter = (elapsed_s * 1e9) / (double)iters;
    double mops = ((double)iters / elapsed_s) / 1e6;

    printf("AFFINE_BIAS_C_BENCH: iters=%llu elapsed_ms=%.3f ns_per_iter=%.2f Mops_per_s=%.2f sink=%llu\n",
           (unsigned long long)iters,
           elapsed_s * 1e3,
           ns_per_iter,
           mops,
           (unsigned long long)sink);
}

int main(int argc, char **argv) {
    bool emit_json = false;
    bool run_bench = false;
    const char *verify_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--emit-json") == 0) {
            emit_json = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            verify_path = argv[++i];
        } else {
            fprintf(stderr, "Usage: %s [--emit-json] [--verify <certificate.json>] [--bench]\n", argv[0]);
            return 2;
        }
    }

    StrBuf sb;
    sb.data = (char *)malloc(JSON_BUF_CAP);
    require_cond(sb.data != NULL, "malloc failed");
    sb.len = 0;
    sb.cap = JSON_BUF_CAP;

    generate_and_verify_json(&sb);

    if (emit_json) {
        fwrite(sb.data, 1, sb.len, stdout);
        free(sb.data);
        return 0;
    }

    if (verify_path != NULL) {
        verify_file_parity(&sb, verify_path);
        printf("AFFINE_BIAS_C_CERT: PASS byte_parity=EXACT bytes=%zu\n", sb.len);
    } else if (!run_bench) {
        printf("AFFINE_BIAS_C_CERT: PASS bytes=%zu\n", sb.len);
    }

    free(sb.data);

    if (run_bench) {
        run_benchmark();
    }

    return 0;
}
