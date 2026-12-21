/* SPDX-License-Identifier: Apache-2.0
 * Clean-room C11 exact-integer verification parity engine and CPU synthetic
 * benchmark for Hadamard DC separation, grouped-H64, chiral Had.16.3^T, and
 * orthogonal PC-WSC+DRQ (H_a = H + a I) coupling.
 */

#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Sloane Hall Class-III Had.16.3 row negation masks (bit c == 1 => -1, else +1) */
static const uint16_t HAD163_MASKS[16] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u,
    0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x17E8u, 0x8B74u, 0x639Cu,
    0x2DD2u, 0xC53Au, 0x59A6u, 0xB14Eu
};

static inline int had163_entry(int i, int j) {
    return ((HAD163_MASKS[i] >> (unsigned)j) & 1u) ? -1 : 1;
}

static inline int had163t_entry(int i, int j) {
    return had163_entry(j, i);
}

static inline int sylvester_entry(int i, int j) {
    unsigned x = (unsigned)(i & j);
    unsigned p = 0u;
    while (x != 0u) {
        p ^= (x & 1u);
        x >>= 1u;
    }
    return p ? -1 : 1;
}

static inline int odd_swap09(int j) {
    if (j == 0) return 9;
    if (j == 9) return 0;
    return j;
}

/* ============================================================================
 * Part 1: Exact int64_t Verification Parity Mirror (matches exact_oracle.py)
 * ============================================================================ */

static int64_t exact_abs64(int64_t v) {
    return v < 0 ? -v : v;
}

static int64_t offdiag8_l1_conj_diag16(const int Q[16][16], const int64_t d[16]) {
    int64_t total = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 8; j < 16; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 16; ++k) {
                s += (int64_t)Q[i][k] * d[k] * (int64_t)Q[j][k];
            }
            total += exact_abs64(s);
        }
    }
    return total;
}

static int64_t offdiag8_frob2_conj_diag16(const int Q[16][16], const int64_t d[16]) {
    int64_t total = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 8; j < 16; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 16; ++k) {
                s += (int64_t)Q[i][k] * d[k] * (int64_t)Q[j][k];
            }
            total += s * s;
        }
    }
    return total;
}

static int64_t offdiag8_l1_conj_sym16(const int Q[16][16], const int64_t M[16][16]) {
    int64_t QM[16][16];
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 16; ++k) {
                s += (int64_t)Q[i][k] * M[k][j];
            }
            QM[i][j] = s;
        }
    }
    int64_t total = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 8; j < 16; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 16; ++k) {
                s += QM[i][k] * (int64_t)Q[j][k];
            }
            total += exact_abs64(s);
        }
    }
    return total;
}

static bool check_orthog16(const int Q[16][16]) {
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int64_t sr = 0;
            int64_t sl = 0;
            for (int k = 0; k < 16; ++k) {
                sr += (int64_t)Q[i][k] * (int64_t)Q[j][k];
                sl += (int64_t)Q[k][i] * (int64_t)Q[k][j];
            }
            int64_t want = (i == j) ? 16 : 0;
            if (sr != want || sl != want) return false;
        }
    }
    return true;
}

static int run_exact_parity(void) {
    int H16[16][16], H163[16][16], H163T[16][16], H16Swap[16][16], H16Shift1[16][16], H163Pert[16][16];
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            H16[i][j] = sylvester_entry(i, j);
            H163[i][j] = had163_entry(i, j);
            H163T[i][j] = had163t_entry(i, j);
            H16Swap[i][j] = sylvester_entry(i, odd_swap09(j));
            H16Shift1[i][j] = sylvester_entry(i, (j + 1) % 16);
            H163Pert[i][j] = (i == 0 && j == 0) ? -H163[i][j] : H163[i][j];
        }
    }

    bool orth_h16 = check_orthog16(H16);
    bool orth_h163 = check_orthog16(H163);
    bool orth_h163t = check_orthog16(H163T);
    bool orth_swap = check_orthog16(H16Swap);
    bool orth_shift1 = check_orthog16(H16Shift1);
    bool negctrl_pert_caught = !check_orthog16(H163Pert);

    /* Exact Sylvester H64 and H256 orthogonality + row0/AC zero-sum */
    bool orth_h64 = true;
    for (int i = 0; i < 64 && orth_h64; ++i) {
        int64_t rsum = 0;
        for (int j = 0; j < 64; ++j) rsum += (int64_t)sylvester_entry(i, j);
        if (rsum != (i == 0 ? 64 : 0)) orth_h64 = false;
        for (int j = 0; j < 64; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 64; ++k) {
                s += (int64_t)sylvester_entry(i, k) * (int64_t)sylvester_entry(j, k);
            }
            if (s != (i == j ? 64 : 0)) { orth_h64 = false; break; }
        }
    }

    /* Deterministic positive-mean vector x[16], weights w[16], bias b */
    const int64_t x16[16] = {12, 7, 19, 3, 15, 22, 5, 11, 8, 17, 4, 25, 13, 9, 6, 16};
    const int64_t w16[16] = {3, -5, 2, 7, -1, 4, -6, 2, 5, -3, 8, -2, 1, -4, 6, -3};
    const int64_t b16 = 41;
    int64_t sx = 0, sw = 0, x_norm2 = 0, wx = 0;
    for (int i = 0; i < 16; ++i) {
        sx += x16[i];
        sw += w16[i];
        x_norm2 += x16[i] * x16[i];
        wx += w16[i] * x16[i];
    }
    int64_t z16[16];
    int64_t z_norm2 = 0;
    for (int i = 0; i < 16; ++i) {
        z16[i] = 16 * x16[i] - sx;
        z_norm2 += z16[i] * z16[i];
    }
    int64_t pyth_lhs = 16 * 16 * x_norm2;
    int64_t pyth_rhs = 16 * sx * sx + z_norm2;

    int64_t hz_h163t[16], hx_h163t[16];
    int64_t hz_norm2 = 0, hw_hz_dot = 0;
    bool ac_invariance_ok = true;
    for (int i = 0; i < 16; ++i) {
        int64_t sz = 0, swv = 0, sxv = 0;
        for (int j = 0; j < 16; ++j) {
            sz += (int64_t)H163T[i][j] * z16[j];
            swv += (int64_t)H163T[i][j] * w16[j];
            sxv += (int64_t)H163T[i][j] * x16[j];
        }
        hz_h163t[i] = sz;
        hx_h163t[i] = sxv;
        hz_norm2 += sz * sz;
        hw_hz_dot += swv * sz;
        if (i > 0 && sz != 16 * sxv) ac_invariance_ok = false;
    }
    int64_t fold_lhs = 16 * 16 * (wx + b16);
    int64_t fold_rhs = hw_hz_dot + 16 * (16 * b16 + sx * sw);

    /* Exact A = D dead-zone and Had.16.3^T / odd-swap lift */
    const int64_t diag_aa[16] = {1, 2, 3, 5, 7, 11, 13, 17, 1, 2, 3, 5, 7, 11, 13, 17};
    const int64_t period4[16] = {1, 2, 3, 5, 1, 2, 3, 5, 1, 2, 3, 5, 1, 2, 3, 5};
    const int64_t scalar7[16] = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};

    int64_t sym_aa[16][16];
    memset(sym_aa, 0, sizeof(sym_aa));
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int64_t v = ((i + j) % 5) - 2;
            if (i == j) v = (int64_t)(i + 1) * 3;
            sym_aa[i][j] = v;
            sym_aa[i + 8][j + 8] = v;
        }
    }

    int64_t l1_h16_aa = offdiag8_l1_conj_diag16(H16, diag_aa);
    int64_t l1_h163_aa = offdiag8_l1_conj_diag16(H163, diag_aa);
    int64_t l1_h163t_aa = offdiag8_l1_conj_diag16(H163T, diag_aa);
    int64_t f2_h163t_aa = offdiag8_frob2_conj_diag16(H163T, diag_aa);
    int64_t l1_shift1_aa = offdiag8_l1_conj_diag16(H16Shift1, diag_aa);
    int64_t l1_swap09_aa = offdiag8_l1_conj_diag16(H16Swap, diag_aa);
    int64_t f2_swap09_aa = offdiag8_frob2_conj_diag16(H16Swap, diag_aa);
    int64_t l1_h16_p4 = offdiag8_l1_conj_diag16(H16, period4);
    int64_t l1_h163t_p4 = offdiag8_l1_conj_diag16(H163T, period4);
    int64_t l1_h16_sym = offdiag8_l1_conj_sym16(H16, sym_aa);
    int64_t l1_h163_sym = offdiag8_l1_conj_sym16(H163, sym_aa);
    int64_t l1_h163t_sym = offdiag8_l1_conj_sym16(H163T, sym_aa);
    int64_t l1_h163t_scalar = offdiag8_l1_conj_diag16(H163T, scalar7);

    /* Exact PC-WSC+DRQ (H_a = H + a I) orthogonal coupling on 8x16 integer samples */
    int64_t X[8][16];
    int64_t Svec[16];
    memset(Svec, 0, sizeof(Svec));
    for (int t = 0; t < 8; ++t) {
        for (int j = 0; j < 16; ++j) {
            X[t][j] = ((t * 7 + j * 3) % 11) + 2; /* strictly positive mean! */
            Svec[j] += X[t][j];
        }
    }
    int64_t Hgram[16][16], Ha[16][16], QHaQ[16][16];
    const int64_t ridge_a = 5;
    int64_t tr_H = 0, tr_Ha = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int64_t s = 0;
            for (int t = 0; t < 8; ++t) s += X[t][i] * X[t][j];
            Hgram[i][j] = s;
            Ha[i][j] = s + (i == j ? ridge_a : 0);
        }
        tr_H += Hgram[i][i];
        tr_Ha += Ha[i][i];
    }
    /* Compute Q^T Ha Q where Q = Had.16.3^T (Q^T Q = 16 I) */
    int64_t tmp16[16][16];
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 16; ++k) s += (int64_t)H163T[k][i] * Ha[k][j];
            tmp16[i][j] = s;
        }
    }
    int64_t tr_QHaQ = 0;
    bool ridge_commute_ok = true;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int64_t s = 0;
            int64_t sH = 0;
            for (int k = 0; k < 16; ++k) {
                s += tmp16[i][k] * (int64_t)H163T[k][j];
                int64_t th = 0;
                for (int l = 0; l < 16; ++l) th += (int64_t)H163T[l][i] * Hgram[l][k];
                sH += th * (int64_t)H163T[k][j];
            }
            QHaQ[i][j] = s;
            if (s != sH + (i == j ? ridge_a * 16 : 0)) ridge_commute_ok = false;
        }
        tr_QHaQ += QHaQ[i][i];
    }
    /* Exact quadratic form isometry: (Q e)^T (Q Ha Q^T) (Q e) = 256 * e^T Ha e */
    const int64_t err_e[16] = {2, -1, 3, -2, 1, 0, -3, 2, -1, 4, -2, 1, -3, 2, 1, -1};
    int64_t eHaE = 0;
    int64_t Ha_e[16];
    for (int i = 0; i < 16; ++i) {
        int64_t s = 0;
        for (int j = 0; j < 16; ++j) s += Ha[i][j] * err_e[j];
        Ha_e[i] = s;
        eHaE += err_e[i] * s;
    }
    int64_t Qe[16];
    for (int i = 0; i < 16; ++i) {
        int64_t se = 0;
        for (int j = 0; j < 16; ++j) se += (int64_t)H163T[i][j] * err_e[j];
        Qe[i] = se;
        for (int j = 0; j < 16; ++j) {
            int64_t th = 0;
            for (int k = 0; k < 16; ++k) th += (int64_t)H163T[i][k] * Ha[k][j];
            tmp16[i][j] = th;
        }
    }
    int64_t rot_quad = 0;
    for (int i = 0; i < 16; ++i) {
        int64_t rowv = 0;
        for (int j = 0; j < 16; ++j) {
            int64_t s = 0;
            for (int k = 0; k < 16; ++k) s += tmp16[i][k] * (int64_t)H163T[j][k];
            rowv += s * Qe[j];
        }
        rot_quad += Qe[i] * rowv;
    }

    /* Exact centered-Gram rank-1 DC drop */
    int64_t raw_q = 0, cent_q = 0, eS = 0, S_norm2 = 0, cent_tr = 0;
    for (int j = 0; j < 16; ++j) {
        eS += err_e[j] * Svec[j];
        S_norm2 += Svec[j] * Svec[j];
    }
    for (int t = 0; t < 8; ++t) {
        int64_t ex = 0, ecx = 0;
        for (int j = 0; j < 16; ++j) {
            int64_t cx = 8 * X[t][j] - Svec[j];
            ex += err_e[j] * X[t][j];
            ecx += err_e[j] * cx;
            cent_tr += cx * cx;
        }
        raw_q += ex * ex;
        cent_q += ecx * ecx;
    }
    int64_t rank1_drop_lhs = 64 * raw_q - cent_q;
    int64_t rank1_drop_rhs = 8 * eS * eS;
    int64_t trace_drop_lhs = 64 * tr_H - cent_tr;
    int64_t trace_drop_rhs = 8 * S_norm2;

    /* Exact DRQ coordinate step on coordinate j=3 with delta=-1 */
    const int drq_j = 3;
    const int64_t drq_delta = -1;
    int64_t e_step[16];
    for (int i = 0; i < 16; ++i) e_step[i] = err_e[i] + (i == drq_j ? drq_delta : 0);
    int64_t e_step_Ha_e_step = 0;
    for (int i = 0; i < 16; ++i) {
        int64_t s = 0;
        for (int j = 0; j < 16; ++j) s += Ha[i][j] * e_step[j];
        e_step_Ha_e_step += e_step[i] * s;
    }
    int64_t drq_pred_delta = 2 * drq_delta * Ha_e[drq_j] + drq_delta * drq_delta * Ha[drq_j][drq_j];
    int64_t drq_actual_delta = e_step_Ha_e_step - eHaE;

    /* Exact canonical JSON output (byte-identical to exact_oracle.py) */
    printf("{\n");
    printf("  \"ac_invariance_ok\": %s,\n", ac_invariance_ok ? "true" : "false");
    printf("  \"centered_dc_coord\": %" PRId64 ",\n", hz_h163t[0]);
    printf("  \"drq_actual_delta\": %" PRId64 ",\n", drq_actual_delta);
    printf("  \"drq_pred_delta\": %" PRId64 ",\n", drq_pred_delta);
    printf("  \"eHaE\": %" PRId64 ",\n", eHaE);
    printf("  \"f2_h163t_aa\": %" PRId64 ",\n", f2_h163t_aa);
    printf("  \"f2_swap09_aa\": %" PRId64 ",\n", f2_swap09_aa);
    printf("  \"fold_lhs\": %" PRId64 ",\n", fold_lhs);
    printf("  \"fold_rhs\": %" PRId64 ",\n", fold_rhs);
    printf("  \"fp16_scale_bits_saved_per_64\": 16,\n");
    printf("  \"grouped_power_ratios\": [\n    4,\n    12,\n    24,\n    48\n  ],\n");
    printf("  \"hz_norm2\": %" PRId64 ",\n", hz_norm2);
    printf("  \"l1_h163_aa\": %" PRId64 ",\n", l1_h163_aa);
    printf("  \"l1_h163_sym\": %" PRId64 ",\n", l1_h163_sym);
    printf("  \"l1_h163t_aa\": %" PRId64 ",\n", l1_h163t_aa);
    printf("  \"l1_h163t_p4\": %" PRId64 ",\n", l1_h163t_p4);
    printf("  \"l1_h163t_scalar\": %" PRId64 ",\n", l1_h163t_scalar);
    printf("  \"l1_h163t_sym\": %" PRId64 ",\n", l1_h163t_sym);
    printf("  \"l1_h16_aa\": %" PRId64 ",\n", l1_h16_aa);
    printf("  \"l1_h16_p4\": %" PRId64 ",\n", l1_h16_p4);
    printf("  \"l1_h16_sym\": %" PRId64 ",\n", l1_h16_sym);
    printf("  \"l1_shift1_aa\": %" PRId64 ",\n", l1_shift1_aa);
    printf("  \"l1_swap09_aa\": %" PRId64 ",\n", l1_swap09_aa);
    printf("  \"negctrl_pert_caught\": %s,\n", negctrl_pert_caught ? "true" : "false");
    printf("  \"orth_h16\": %s,\n", orth_h16 ? "true" : "false");
    printf("  \"orth_h163\": %s,\n", orth_h163 ? "true" : "false");
    printf("  \"orth_h163t\": %s,\n", orth_h163t ? "true" : "false");
    printf("  \"orth_h64\": %s,\n", orth_h64 ? "true" : "false");
    printf("  \"orth_shift1\": %s,\n", orth_shift1 ? "true" : "false");
    printf("  \"orth_swap\": %s,\n", orth_swap ? "true" : "false");
    printf("  \"parseval_rhs\": %" PRId64 ",\n", 16 * z_norm2);
    printf("  \"pyth_lhs\": %" PRId64 ",\n", pyth_lhs);
    printf("  \"pyth_rhs\": %" PRId64 ",\n", pyth_rhs);
    printf("  \"rank1_drop_lhs\": %" PRId64 ",\n", rank1_drop_lhs);
    printf("  \"rank1_drop_rhs\": %" PRId64 ",\n", rank1_drop_rhs);
    printf("  \"ridge_commute_ok\": %s,\n", ridge_commute_ok ? "true" : "false");
    printf("  \"rot_quad\": %" PRId64 ",\n", rot_quad);
    printf("  \"rot_quad_expected\": %" PRId64 ",\n", 256 * eHaE);
    printf("  \"tr_H\": %" PRId64 ",\n", tr_H);
    printf("  \"tr_Ha\": %" PRId64 ",\n", tr_Ha);
    printf("  \"tr_QHaQ\": %" PRId64 ",\n", tr_QHaQ);
    printf("  \"tr_QHaQ_expected\": %" PRId64 ",\n", 16 * tr_Ha);
    printf("  \"trace_drop_lhs\": %" PRId64 ",\n", trace_drop_lhs);
    printf("  \"trace_drop_rhs\": %" PRId64 ",\n", trace_drop_rhs);
    printf("  \"uncentered_dc_coord\": %" PRId64 "\n", hx_h163t[0]);
    printf("}\n");

    if (!orth_h16 || !orth_h163 || !orth_h163t || !orth_swap || !orth_shift1 ||
        !orth_h64 || !negctrl_pert_caught || !ac_invariance_ok || !ridge_commute_ok ||
        hz_h163t[0] != 0 || pyth_lhs != pyth_rhs || hz_norm2 != 16 * z_norm2 ||
        fold_lhs != fold_rhs || l1_h16_aa != 0 || l1_h163_aa != 0 || l1_h163t_aa != 864 ||
        l1_shift1_aa != 0 || l1_swap09_aa <= 0 || l1_h16_p4 != 0 || l1_h163t_p4 != 192 ||
        l1_h16_sym != 0 || l1_h163_sym != 0 || l1_h163t_sym <= 0 || l1_h163t_scalar != 0 ||
        tr_QHaQ != 16 * tr_Ha || rot_quad != 256 * eHaE ||
        rank1_drop_lhs != rank1_drop_rhs || rank1_drop_lhs <= 0 ||
        trace_drop_lhs != trace_drop_rhs || trace_drop_lhs <= 0 ||
        drq_actual_delta != drq_pred_delta) {
        fprintf(stderr, "EXACT_PARITY_ASSERTION_FAILED\n");
        return 1;
    }
    return 0;
}

/* ============================================================================
 * Part 2: Deterministic SplitMix64 + Orthogonal Transforms + PC-WSC+DRQ Bench
 * ============================================================================ */

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

static double rng_u01(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11u) * (1.0 / 9007199254740992.0);
}

static double rng_normal(uint64_t *state) {
    double u1 = rng_u01(state);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_u01(state);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static double gelu_exact(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
}

static double silu_exact(double x) {
    return x / (1.0 + exp(-x));
}

static void fwht_block_inplace(double *v, int len) {
    for (int h = 1; h < len; h <<= 1) {
        for (int i = 0; i < len; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                double a = v[j];
                double b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    double inv = 1.0 / sqrt((double)len);
    for (int i = 0; i < len; ++i) v[i] *= inv;
}

static void apply_grouped_fwht(const double *in, double *out, int K, int g) {
    memcpy(out, in, (size_t)K * sizeof(double));
    for (int off = 0; off < K; off += g) {
        fwht_block_inplace(out + off, g);
    }
}

static void apply_had163_block(const double *in, double *out, int K, bool use_transpose) {
    for (int off = 0; off < K; off += 16) {
        for (int i = 0; i < 16; ++i) {
            double s = 0.0;
            for (int j = 0; j < 16; ++j) {
                int e = use_transpose ? had163t_entry(i, j) : had163_entry(i, j);
                s += (double)e * in[off + j];
            }
            out[off + i] = 0.25 * s;
        }
    }
}

static void apply_signed_perm(const double *in, double *out, int K,
                              const int *perm, const double *signs, bool inverse) {
    if (!inverse) {
        for (int i = 0; i < K; ++i) out[i] = signs[i] * in[perm[i]];
    } else {
        for (int i = 0; i < K; ++i) out[perm[i]] = signs[i] * in[i];
    }
}

/* Symmetric INT4 quantization (levels [-7, 7]) */
static void quantize_sym_int4(const double *in, double *out, int K) {
    double amax = 0.0;
    for (int i = 0; i < K; ++i) {
        double a = fabs(in[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12) {
        memset(out, 0, (size_t)K * sizeof(double));
        return;
    }
    double scale = amax / 7.0;
    double inv_scale = 7.0 / amax;
    for (int i = 0; i < K; ++i) {
        double q = round(in[i] * inv_scale);
        if (q > 7.0) q = 7.0;
        if (q < -7.0) q = -7.0;
        out[i] = q * scale;
    }
}

/* Cholesky factorization of symmetric positive-definite KxK matrix A = L L^T */
static bool cholesky_lower(const double *A, double *L, int K) {
    memset(L, 0, (size_t)K * (size_t)K * sizeof(double));
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * K + j];
            for (int k = 0; k < j; ++k) s -= L[i * K + k] * L[j * K + k];
            if (i == j) {
                if (s <= 1e-15) return false;
                L[i * K + j] = sqrt(s);
            } else {
                L[i * K + j] = s / L[j * K + j];
            }
        }
    }
    return true;
}

/* Compute U = L^{-T} (upper triangular) where H_a = L L^T, for GPTQ/PC-WSC error propagation */
static bool build_pcwsc_chol_inv(const double *H, double pcwsc_a, double *Ha_out, double *Hinv_chol_T, int K) {
    double tr = 0.0;
    for (int i = 0; i < K; ++i) tr += H[i * K + i];
    double mean_diag = tr / (double)K;
    double damp = pcwsc_a * mean_diag + 1e-6;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            Ha_out[i * K + j] = H[i * K + j] + (i == j ? damp : 0.0);
        }
    }
    double *L = (double *)calloc((size_t)K * (size_t)K, sizeof(double));
    double *Linv = (double *)calloc((size_t)K * (size_t)K, sizeof(double));
    double *Hinv = (double *)calloc((size_t)K * (size_t)K, sizeof(double));
    if (!L || !Linv || !Hinv) {
        free(L); free(Linv); free(Hinv);
        return false;
    }
    bool ok = cholesky_lower(Ha_out, L, K);
    if (!ok) {
        free(L); free(Linv); free(Hinv);
        return false;
    }
    /* Invert lower triangular L */
    for (int i = 0; i < K; ++i) {
        Linv[i * K + i] = 1.0 / L[i * K + i];
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s += L[i * K + k] * Linv[k * K + j];
            Linv[i * K + j] = -s / L[i * K + i];
        }
    }
    /* Hinv = Linv^T * Linv */
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = i; k < K; ++k) s += Linv[k * K + i] * Linv[k * K + j];
            Hinv[i * K + j] = s;
            Hinv[j * K + i] = s;
        }
    }
    /* Upper Cholesky U of Hinv (Hinv = U^T U) via reversed Cholesky or L of Hinv -> U = L^T */
    /* Standard GPTQ uses upper-triangular Cholesky of Hinv: Hinv = U^T U */
    double *L_inv_h = (double *)calloc((size_t)K * (size_t)K, sizeof(double));
    if (!L_inv_h) {
        free(L); free(Linv); free(Hinv);
        return false;
    }
    ok = cholesky_lower(Hinv, L_inv_h, K);
    if (ok) {
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                Hinv_chol_T[i * K + j] = L_inv_h[j * K + i]; /* Upper triangular U */
            }
        }
    }
    free(L); free(Linv); free(Hinv); free(L_inv_h);
    return ok;
}

/* PC-WSC+DRQ 4-bit symmetric per-row weight quantizer (Cholesky error propagation + monotonic DRQ) */
static void quantize_weight_row_pcwsc_drq(const double *w_in, double *w_out,
                                          const double *Ha, const double *U, int K) {
    double amax = 0.0;
    for (int j = 0; j < K; ++j) {
        double a = fabs(w_in[j]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12) {
        memset(w_out, 0, (size_t)K * sizeof(double));
        return;
    }
    double scale = amax / 7.0;
    double inv_scale = 7.0 / amax;

    double *w_work = (double *)malloc((size_t)K * sizeof(double));
    int *q_idx = (int *)malloc((size_t)K * sizeof(int));
    double *err = (double *)malloc((size_t)K * sizeof(double));
    double *Ha_e = (double *)malloc((size_t)K * sizeof(double));
    if (!w_work || !q_idx || !err || !Ha_e) {
        free(w_work); free(q_idx); free(err); free(Ha_e);
        quantize_sym_int4(w_in, w_out, K);
        return;
    }
    memcpy(w_work, w_in, (size_t)K * sizeof(double));

    /* Pass 1: PC-WSC Cholesky sequential error feedback */
    for (int j = 0; j < K; ++j) {
        double qf = round(w_work[j] * inv_scale);
        if (qf > 7.0) qf = 7.0;
        if (qf < -7.0) qf = -7.0;
        q_idx[j] = (int)qf;
        double qval = qf * scale;
        double e_j = (w_work[j] - qval) / U[j * K + j];
        w_out[j] = qval;
        for (int k = j + 1; k < K; ++k) {
            w_work[k] -= e_j * U[j * K + k];
        }
    }

    /* Pass 2: Monotonic Discrete Residual Quantization (DRQ) coordinate refinement on exact e^T Ha e */
    for (int j = 0; j < K; ++j) err[j] = w_out[j] - w_in[j];
    for (int i = 0; i < K; ++i) {
        double s = 0.0;
        for (int j = 0; j < K; ++j) s += Ha[i * K + j] * err[j];
        Ha_e[i] = s;
    }
    for (int pass = 0; pass < 3; ++pass) {
        bool improved = false;
        for (int j = 0; j < K; ++j) {
            double h_jj = Ha[j * K + j];
            double best_gain = -1e-15;
            int best_step = 0;
            for (int step = -1; step <= 1; step += 2) {
                int cand = q_idx[j] + step;
                if (cand < -7 || cand > 7) continue;
                double delta = (double)step * scale;
                double d_loss = 2.0 * delta * Ha_e[j] + delta * delta * h_jj;
                if (d_loss < best_gain) {
                    best_gain = d_loss;
                    best_step = step;
                }
            }
            if (best_step != 0) {
                double delta = (double)best_step * scale;
                q_idx[j] += best_step;
                w_out[j] += delta;
                err[j] += delta;
                for (int i = 0; i < K; ++i) {
                    Ha_e[i] += delta * Ha[i * K + j];
                }
                improved = true;
            }
        }
        if (!improved) break;
    }

    free(w_work);
    free(q_idx);
    free(err);
    free(Ha_e);
}

typedef enum {
    ROT_NONE = 0,
    ROT_FWHT_256 = 1,
    ROT_GROUPED_H64 = 2,
    ROT_HAD163T = 3,
    ROT_RAND_SIGNED_PERM = 4
} RotKind;

static void apply_rot_vec(const double *in, double *out, int K, RotKind kind,
                          const int *perm, const double *signs, bool inverse) {
    switch (kind) {
        case ROT_NONE:
            memcpy(out, in, (size_t)K * sizeof(double));
            break;
        case ROT_FWHT_256:
            apply_grouped_fwht(in, out, K, K);
            break;
        case ROT_GROUPED_H64:
            apply_grouped_fwht(in, out, K, 64);
            break;
        case ROT_HAD163T:
            /* Forward applies Had.16.3^T; inverse applies (Had.16.3^T)^T = Had.16.3 */
            apply_had163_block(in, out, K, !inverse);
            break;
        case ROT_RAND_SIGNED_PERM:
            apply_signed_perm(in, out, K, perm, signs, inverse);
            break;
    }
}

static double compute_snr_db(double sig_energy, double err_energy) {
    if (err_energy < 1e-18) return 99.0;
    return 10.0 * log10(sig_energy / err_energy);
}

static double softmax_kl_avg(const double *y_ref, const double *y_hat, int N, int M) {
    double total_kl = 0.0;
    for (int t = 0; t < N; ++t) {
        const double *r = y_ref + t * M;
        const double *h = y_hat + t * M;
        double mr = r[0], mh = h[0];
        for (int m = 1; m < M; ++m) {
            if (r[m] > mr) mr = r[m];
            if (h[m] > mh) mh = h[m];
        }
        double sr = 0.0, sh = 0.0;
        for (int m = 0; m < M; ++m) {
            sr += exp(r[m] - mr);
            sh += exp(h[m] - mh);
        }
        double lsr = mr + log(sr);
        double lsh = mh + log(sh);
        double kl = 0.0;
        for (int m = 0; m < M; ++m) {
            double pr = exp(r[m] - lsr);
            double log_pr = r[m] - lsr;
            double log_ph = h[m] - lsh;
            kl += pr * (log_pr - log_ph);
        }
        total_kl += kl;
    }
    return total_kl / (double)N;
}

typedef struct {
    const char *name;
    RotKind rot;
    bool center;
    bool use_pcwsc;
} ArmSpec;

static int run_synthetic_bench(void) {
    const int K = 256;
    const int M_out = 64;
    const int N_cal = 512;
    const int N_eval = 512;
    const int N_seeds = 16;
    const double pcwsc_a = 0.15;

    const char *regimes[3] = {"gelu_aniso", "relu_aniso", "swiglu_zero_mean"};

    const ArmSpec act_arms[7] = {
        {"unrot", ROT_NONE, false, false},
        {"fwht_uncent", ROT_FWHT_256, false, false},
        {"grouped_h64", ROT_GROUPED_H64, false, false},
        {"had163t_uncent", ROT_HAD163T, false, false},
        {"fwht_cent", ROT_FWHT_256, true, false},
        {"had163t_cent", ROT_HAD163T, true, false},
        {"rand_signed_perm_null", ROT_RAND_SIGNED_PERM, false, false}
    };

    const ArmSpec joint_arms[11] = {
        {"baseline_rtn", ROT_NONE, false, false},
        {"single_fwht_uncent", ROT_FWHT_256, false, false},
        {"single_grouped_h64", ROT_GROUPED_H64, false, false},
        {"single_fwht_cent", ROT_FWHT_256, true, false},
        {"single_had163t_cent", ROT_HAD163T, true, false},
        {"single_pcwsc_drq", ROT_NONE, false, true},
        {"joint_pcwsc_uncent_fwht", ROT_FWHT_256, false, true},
        {"joint_pcwsc_grouped_h64", ROT_GROUPED_H64, false, true},
        {"joint_pcwsc_cent_fwht", ROT_FWHT_256, true, true},
        {"joint_pcwsc_cent_had163t", ROT_HAD163T, true, true},
        {"null_pcwsc_rand_signed_perm", ROT_RAND_SIGNED_PERM, false, true}
    };

    double *X_cal = (double *)malloc((size_t)N_cal * (size_t)K * sizeof(double));
    double *X_eval = (double *)malloc((size_t)N_eval * (size_t)K * sizeof(double));
    double *W = (double *)malloc((size_t)M_out * (size_t)K * sizeof(double));
    double *b_vec = (double *)malloc((size_t)M_out * sizeof(double));
    double *Y_ref = (double *)malloc((size_t)N_eval * (size_t)M_out * sizeof(double));
    double *Y_hat = (double *)malloc((size_t)N_eval * (size_t)M_out * sizeof(double));
    double *X_rot_cal = (double *)malloc((size_t)N_cal * (size_t)K * sizeof(double));
    double *X_rot_eval = (double *)malloc((size_t)N_eval * (size_t)K * sizeof(double));
    double *W_rot = (double *)malloc((size_t)M_out * (size_t)K * sizeof(double));
    double *Wq_rot = (double *)malloc((size_t)M_out * (size_t)K * sizeof(double));
    double *H = (double *)malloc((size_t)K * (size_t)K * sizeof(double));
    double *Ha = (double *)malloc((size_t)K * (size_t)K * sizeof(double));
    double *U = (double *)malloc((size_t)K * (size_t)K * sizeof(double));
    double *ch_mean = (double *)malloc((size_t)K * sizeof(double));
    double *ch_scale = (double *)malloc((size_t)K * sizeof(double));
    double *ch_bias = (double *)malloc((size_t)K * sizeof(double));
    double *b_fold = (double *)malloc((size_t)M_out * sizeof(double));
    int *perm = (int *)malloc((size_t)K * sizeof(int));
    double *signs = (double *)malloc((size_t)K * sizeof(double));
    double *tmp_v = (double *)malloc((size_t)K * sizeof(double));
    double *q_v = (double *)malloc((size_t)K * sizeof(double));
    double *rec_v = (double *)malloc((size_t)K * sizeof(double));

    if (!X_cal || !X_eval || !W || !b_vec || !Y_ref || !Y_hat || !X_rot_cal || !X_rot_eval ||
        !W_rot || !Wq_rot || !H || !Ha || !U || !ch_mean || !ch_scale || !ch_bias ||
        !b_fold || !perm || !signs || !tmp_v || !q_v || !rec_v) {
        fprintf(stderr, "OOM in synthetic benchmark\n");
        return 1;
    }

    printf("{\n");
    printf("  \"config\": {\"K\": %d, \"M_out\": %d, \"N_cal\": %d, \"N_eval\": %d, \"n_seeds\": %d, \"pcwsc_a\": %.2f},\n",
           K, M_out, N_cal, N_eval, N_seeds, pcwsc_a);
    printf("  \"regimes\": {\n");

    for (int reg = 0; reg < 3; ++reg) {
        printf("    \"%s\": {\n", regimes[reg]);
        printf("      \"seeds\": [\n");
        for (int sidx = 0; sidx < N_seeds; ++sidx) {
            uint64_t rng = 0x51A00000ULL + (uint64_t)reg * 1000ULL + (uint64_t)(100 + sidx);

            /* Generate matched random signed permutation null */
            for (int j = 0; j < K; ++j) {
                perm[j] = j;
                signs[j] = (splitmix64_next(&rng) & 1ULL) ? 1.0 : -1.0;
            }
            for (int j = K - 1; j > 0; --j) {
                int r = (int)(splitmix64_next(&rng) % (uint64_t)(j + 1));
                int t = perm[j]; perm[j] = perm[r]; perm[r] = t;
            }

            /* Anisotropic channel scales + heavy-tail outlier channels (typical LLM fc2/down_proj) */
            for (int j = 0; j < K; ++j) {
                double base_s = 0.65 + 0.55 * exp(-(double)(j % 32) / 6.0);
                if (j % 37 == 3) base_s *= 3.8; /* outlier channel */
                ch_scale[j] = base_s;
                ch_bias[j] = 0.35 + 0.25 * rng_normal(&rng);
            }

            /* Correlated latent factors (rank-16 shared structure) so PC-WSC Hessian coupling is realistic */
            double F_lat[16][256];
            for (int f = 0; f < 16; ++f) {
                for (int j = 0; j < K; ++j) F_lat[f][j] = rng_normal(&rng) * 0.25;
            }

            /* Sample strictly disjoint calibration (N_cal) and OOD evaluation (N_eval) activations */
            for (int split = 0; split < 2; ++split) {
                int N = (split == 0) ? N_cal : N_eval;
                double *Xbuf = (split == 0) ? X_cal : X_eval;
                for (int t = 0; t < N; ++t) {
                    double z_lat[16];
                    for (int f = 0; f < 16; ++f) z_lat[f] = rng_normal(&rng);
                    for (int j = 0; j < K; ++j) {
                        double corr = 0.0;
                        for (int f = 0; f < 16; ++f) corr += z_lat[f] * F_lat[f][j];
                        double u = ch_scale[j] * (0.75 * rng_normal(&rng) + 0.65 * corr) + ch_bias[j];
                        double val = 0.0;
                        if (reg == 0) {
                            val = gelu_exact(u);
                        } else if (reg == 1) {
                            val = (u > 0.0) ? u : 0.0;
                        } else {
                            double v = ch_scale[j] * (0.75 * rng_normal(&rng) + 0.65 * corr);
                            val = silu_exact(u) * v;
                        }
                        Xbuf[t * K + j] = val;
                    }
                }
            }

            /* Measure empirical mean/std ratio of held-out activations */
            double sum_x = 0.0, sum_x2 = 0.0;
            for (int t = 0; t < N_eval * K; ++t) {
                sum_x += X_eval[t];
                sum_x2 += X_eval[t] * X_eval[t];
            }
            double emp_mu = sum_x / (double)(N_eval * K);
            double emp_var = sum_x2 / (double)(N_eval * K) - emp_mu * emp_mu;
            double emp_sigma = sqrt(emp_var > 1e-12 ? emp_var : 1e-12);

            /* Generate weights W (M_out x K) and biases b_vec */
            double w_scale = 1.0 / sqrt((double)K);
            for (int m = 0; m < M_out; ++m) {
                b_vec[m] = 0.1 * rng_normal(&rng);
                for (int j = 0; j < K; ++j) {
                    double wv = w_scale * rng_normal(&rng);
                    if ((m + j) % 29 == 0) wv *= 2.8; /* anisotropic weight outliers */
                    W[m * K + j] = wv;
                }
            }

            /* Exact FP64 reference output Y_ref = X_eval W^T + b */
            double y_ref_energy = 0.0;
            for (int t = 0; t < N_eval; ++t) {
                for (int m = 0; m < M_out; ++m) {
                    double s = b_vec[m];
                    for (int j = 0; j < K; ++j) s += X_eval[t * K + j] * W[m * K + j];
                    Y_ref[t * M_out + m] = s;
                    y_ref_energy += s * s;
                }
            }

            /* Calibration-only channel mean (strictly zero eval leakage!) */
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int t = 0; t < N_cal; ++t) s += X_cal[t * K + j];
                ch_mean[j] = s / (double)N_cal;
            }

            printf("        {\n");
            printf("          \"seed\": %d,\n", 100 + sidx);
            printf("          \"emp_mu\": %.6f, \"emp_sigma\": %.6f, \"mu_over_sigma\": %.6f,\n",
                   emp_mu, emp_sigma, emp_mu / emp_sigma);

            /* Activation-only INT4 SNR arms */
            printf("          \"act_int4_snr_db\": {");
            for (int a = 0; a < 7; ++a) {
                double sig_e = 0.0, err_e = 0.0;
                for (int t = 0; t < N_eval; ++t) {
                    const double *xt = X_eval + t * K;
                    double tmean = 0.0;
                    if (act_arms[a].center) {
                        for (int j = 0; j < K; ++j) tmean += xt[j];
                        tmean /= (double)K;
                        for (int j = 0; j < K; ++j) tmp_v[j] = xt[j] - tmean;
                    } else {
                        memcpy(tmp_v, xt, (size_t)K * sizeof(double));
                    }
                    apply_rot_vec(tmp_v, q_v, K, act_arms[a].rot, perm, signs, false);
                    quantize_sym_int4(q_v, rec_v, K);
                    apply_rot_vec(rec_v, q_v, K, act_arms[a].rot, perm, signs, true);
                    for (int j = 0; j < K; ++j) {
                        double xhat = q_v[j] + (act_arms[a].center ? tmean : 0.0);
                        double d = xt[j] - xhat;
                        sig_e += xt[j] * xt[j];
                        err_e += d * d;
                    }
                }
                double snr = compute_snr_db(sig_e, err_e);
                printf("\"%s\": %.6f%s", act_arms[a].name, snr, (a + 1 < 7) ? ", " : "");
            }
            printf("},\n");

            /* Joint W4A4 (Weights + Activations) arms */
            printf("          \"joint_w4a4\": {\n");
            for (int a = 0; a < 11; ++a) {
                const ArmSpec *arm = &joint_arms[a];

                /* Fold calibration channel mean into bias if arm->center == true (zero eval leakage!) */
                for (int m = 0; m < M_out; ++m) {
                    double bf = b_vec[m];
                    if (arm->center) {
                        for (int j = 0; j < K; ++j) bf += W[m * K + j] * ch_mean[j];
                    }
                    b_fold[m] = bf;
                }

                /* Rotate calibration activations (centered by cal mean if arm->center) */
                for (int t = 0; t < N_cal; ++t) {
                    for (int j = 0; j < K; ++j) {
                        tmp_v[j] = X_cal[t * K + j] - (arm->center ? ch_mean[j] : 0.0);
                    }
                    apply_rot_vec(tmp_v, X_rot_cal + t * K, K, arm->rot, perm, signs, false);
                }

                /* Rotate weight rows W_rot = W Q^T (same orthogonal transform on each row) */
                for (int m = 0; m < M_out; ++m) {
                    apply_rot_vec(W + m * K, W_rot + m * K, K, arm->rot, perm, signs, false);
                }

                /* Quantize weights in rotated basis (RTN or PC-WSC+DRQ) */
                if (arm->use_pcwsc) {
                    /* Build Hessian H = (1/N_cal) X_rot_cal^T X_rot_cal */
                    memset(H, 0, (size_t)K * (size_t)K * sizeof(double));
                    double inv_n = 1.0 / (double)N_cal;
                    for (int t = 0; t < N_cal; ++t) {
                        const double *xr = X_rot_cal + t * K;
                        for (int i = 0; i < K; ++i) {
                            double xi = xr[i] * inv_n;
                            for (int j = i; j < K; ++j) {
                                H[i * K + j] += xi * xr[j];
                            }
                        }
                    }
                    for (int i = 0; i < K; ++i) {
                        for (int j = 0; j < i; ++j) H[i * K + j] = H[j * K + i];
                    }
                    if (!build_pcwsc_chol_inv(H, pcwsc_a, Ha, U, K)) {
                        fprintf(stderr, "Cholesky failed in arm %s\n", arm->name);
                        return 1;
                    }
                    for (int m = 0; m < M_out; ++m) {
                        quantize_weight_row_pcwsc_drq(W_rot + m * K, Wq_rot + m * K, Ha, U, K);
                    }
                } else {
                    for (int m = 0; m < M_out; ++m) {
                        quantize_sym_int4(W_rot + m * K, Wq_rot + m * K, K);
                    }
                }

                /* Quantize held-out eval activations in rotated basis & compute Y_hat */
                double y_err_energy = 0.0;
                for (int t = 0; t < N_eval; ++t) {
                    for (int j = 0; j < K; ++j) {
                        tmp_v[j] = X_eval[t * K + j] - (arm->center ? ch_mean[j] : 0.0);
                    }
                    apply_rot_vec(tmp_v, q_v, K, arm->rot, perm, signs, false);
                    quantize_sym_int4(q_v, X_rot_eval + t * K, K);
                    const double *xq = X_rot_eval + t * K;
                    for (int m = 0; m < M_out; ++m) {
                        double s = b_fold[m];
                        const double *wq = Wq_rot + m * K;
                        for (int j = 0; j < K; ++j) s += xq[j] * wq[j];
                        Y_hat[t * M_out + m] = s;
                        double d = Y_ref[t * M_out + m] - s;
                        y_err_energy += d * d;
                    }
                }
                double out_snr = compute_snr_db(y_ref_energy, y_err_energy);
                double out_kl = softmax_kl_avg(Y_ref, Y_hat, N_eval, M_out);
                printf("            \"%s\": {\"snr_db\": %.6f, \"kl\": %.8f}%s\n",
                       arm->name, out_snr, out_kl, (a + 1 < 11) ? "," : "");
            }
            printf("          }\n");
            printf("        }%s\n", (sidx + 1 < N_seeds) ? "," : "");
        }
        printf("      ]\n");
        printf("    }%s\n", (reg + 1 < 3) ? "," : "");
    }
    printf("  },\n");

    /* Regime 4: Dyadic A = D Block-Periodic Spectral Lift Benchmark (16 OOD seeds, K = 16) */
    printf("  \"dyadic_ad_spectral\": {\n");
    printf("    \"seeds\": [\n");
    for (int sidx = 0; sidx < N_seeds; ++sidx) {
        uint64_t rng = 0xAD000000ULL + (uint64_t)(100 + sidx);
        /* Build exact symmetric PSD 8x8 covariance A and replicate as diag(A, A) */
        double A8[8][8];
        double G[8][8];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) G[i][j] = rng_normal(&rng) * (1.0 + 0.5 * (double)i);
        }
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                double s = 0.0;
                for (int k = 0; k < 8; ++k) s += G[i][k] * G[j][k];
                A8[i][j] = s / 8.0;
            }
        }
        double BD[16][16];
        memset(BD, 0, sizeof(BD));
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                BD[i][j] = A8[i][j];
                BD[i + 8][j + 8] = A8[i][j];
            }
        }
        /* Evaluate normalized 8x8 off-diagonal energy ratio ||Off8(Q BD Q^T)||_F^2 / ||BD||_F^2 */
        double total_f2 = 0.0;
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) total_f2 += BD[i][j] * BD[i][j];

        const char *qnames[4] = {"sylvester_h16", "had163_row", "had163_transpose", "h16_odd_swap09"};
        double ratios[4];
        for (int qk = 0; qk < 4; ++qk) {
            double Q[16][16], QB[16][16];
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 16; ++j) {
                    int e = 0;
                    if (qk == 0) e = sylvester_entry(i, j);
                    else if (qk == 1) e = had163_entry(i, j);
                    else if (qk == 2) e = had163t_entry(i, j);
                    else e = sylvester_entry(i, odd_swap09(j));
                    Q[i][j] = 0.25 * (double)e;
                }
            }
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 16; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < 16; ++k) s += Q[i][k] * BD[k][j];
                    QB[i][j] = s;
                }
            }
            double off_f2 = 0.0;
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 16; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < 16; ++k) s += QB[i][k] * Q[j][k];
                    if ((i < 8 && j >= 8) || (i >= 8 && j < 8)) off_f2 += s * s;
                }
            }
            ratios[qk] = off_f2 / total_f2;
        }
        printf("      {\"seed\": %d, \"%s\": %.12f, \"%s\": %.12f, \"%s\": %.12f, \"%s\": %.12f}%s\n",
               100 + sidx, qnames[0], ratios[0], qnames[1], ratios[1],
               qnames[2], ratios[2], qnames[3], ratios[3], (sidx + 1 < N_seeds) ? "," : "");
    }
    printf("    ]\n");
    printf("  }\n");
    printf("}\n");

    free(X_cal); free(X_eval); free(W); free(b_vec); free(Y_ref); free(Y_hat);
    free(X_rot_cal); free(X_rot_eval); free(W_rot); free(Wq_rot);
    free(H); free(Ha); free(U); free(ch_mean); free(ch_scale); free(ch_bias);
    free(b_fold); free(perm); free(signs); free(tmp_v); free(q_v); free(rec_v);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--exact-parity") == 0) {
        return run_exact_parity();
    }
    if (argc >= 2 && strcmp(argv[1], "--bench-synthetic") == 0) {
        return run_synthetic_bench();
    }
    fprintf(stderr, "Usage: %s [--exact-parity | --bench-synthetic]\n", argv[0]);
    return 2;
}
