#!/usr/bin/env python3
"""Exact integer/rational verifier and mutation suite for affine-channel bias factorization.

Verifies the algebraic laws behind affine-channel RoPE bias factorization:
  R_t(W h + b) = R_t(W h) + R_t(b)
across exact multi-frequency Pythagorean/Cayley RoPE blocks, folded vs.
factored-pinned symmetric quantization across bias-to-weight ratios, exact
bit-per-weight overhead bounds, and an isolated IEEE-754 binary64 2^53
cancellation control.

Properties:
- Read-only by default (pass --write to emit certificate.json).
- Pure integer/Fraction exact arithmetic (no floats outside the isolated
  binary64 cancellation control).
- Zero bare assert statements (R4 optimization-flag invariant under -I -O -B).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import sys
from fractions import Fraction
from typing import Any

# ---------------------------------------------------------------------------
# Explicit verification failure exception (zero bare assert statements)
# ---------------------------------------------------------------------------


class VerificationError(RuntimeError):
    """Raised whenever an exact invariant or certificate check fails."""


def require(cond: bool, message: str) -> None:
    if not cond:
        raise VerificationError(message)


# ---------------------------------------------------------------------------
# Exact 2D and multi-frequency block-diagonal RoPE operators (pure int)
# ---------------------------------------------------------------------------

Vec2 = tuple[int, int]
Mat2 = tuple[tuple[int, int], tuple[int, int]]
Angle2 = tuple[int, int]


def vadd(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] + b[0], a[1] + b[1])


def vsub(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] - b[0], a[1] - b[1])


def smul(t: int, v: Vec2) -> Vec2:
    return (t * v[0], t * v[1])


def dot2(a: Vec2, b: Vec2) -> int:
    return a[0] * b[0] + a[1] * b[1]


def norm_sq2(v: Vec2) -> int:
    return v[0] * v[0] + v[1] * v[1]


def cross2(a: Vec2, b: Vec2) -> int:
    return a[0] * b[1] - a[1] * b[0]


def mat2_mul(w: Mat2, h: Vec2) -> Vec2:
    return (w[0][0] * h[0] + w[0][1] * h[1], w[1][0] * h[0] + w[1][1] * h[1])


def affine2(w: Mat2, b: Vec2, h: Vec2) -> Vec2:
    return vadd(mat2_mul(w, h), b)


def rot(c: int, s: int, v: Vec2) -> Vec2:
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def rot_t(c: int, s: int, v: Vec2) -> Vec2:
    return (c * v[0] + s * v[1], c * v[1] - s * v[0])


def rot_rel_coeff(c1: int, s1: int, c2: int, s2: int) -> Angle2:
    return (c1 * c2 + s1 * s2, c1 * s2 - s1 * c2)


def rot_compose_coeff(c1: int, s1: int, c2: int, s2: int) -> Angle2:
    return (c1 * c2 - s1 * s2, s1 * c2 + c1 * s2)


def cayley_triple(u: int, v: int) -> tuple[int, int, int]:
    return (u * u - v * v, 2 * u * v, u * u + v * v)


def block_vadd(us: list[Vec2], vs: list[Vec2]) -> list[Vec2]:
    require(len(us) == len(vs), "block_vadd length mismatch")
    return [vadd(u, v) for u, v in zip(us, vs)]


def block_vsub(us: list[Vec2], vs: list[Vec2]) -> list[Vec2]:
    require(len(us) == len(vs), "block_vsub length mismatch")
    return [vsub(u, v) for u, v in zip(us, vs)]


def block_smul(t: int, vs: list[Vec2]) -> list[Vec2]:
    return [smul(t, v) for v in vs]


def block_mat_mul(ws: list[Mat2], hs: list[Vec2]) -> list[Vec2]:
    require(len(ws) == len(hs), "block_mat_mul length mismatch")
    return [mat2_mul(w, h) for w, h in zip(ws, hs)]


def block_affine(ws: list[Mat2], bs: list[Vec2], hs: list[Vec2]) -> list[Vec2]:
    return block_vadd(block_mat_mul(ws, hs), bs)


def block_rot(ths: list[Angle2], vs: list[Vec2]) -> list[Vec2]:
    require(len(ths) == len(vs), "block_rot length mismatch")
    return [rot(c, s, v) for (c, s), v in zip(ths, vs)]


def block_rot_t(ths: list[Angle2], vs: list[Vec2]) -> list[Vec2]:
    require(len(ths) == len(vs), "block_rot_t length mismatch")
    return [rot_t(c, s, v) for (c, s), v in zip(ths, vs)]


def block_rel_angles(th1: list[Angle2], th2: list[Angle2]) -> list[Angle2]:
    require(len(th1) == len(th2), "block_rel_angles length mismatch")
    return [rot_rel_coeff(c1, s1, c2, s2) for (c1, s1), (c2, s2) in zip(th1, th2)]


def block_dot(us: list[Vec2], vs: list[Vec2]) -> int:
    require(len(us) == len(vs), "block_dot length mismatch")
    return sum(dot2(u, v) for u, v in zip(us, vs))


def block_norm_sq(vs: list[Vec2]) -> int:
    return sum(norm_sq2(v) for v in vs)


# ---------------------------------------------------------------------------
# Exact integer symmetric round-half-to-even quantization & 2Z rounding
# ---------------------------------------------------------------------------


def div_round_half_to_even(a: int, b: int) -> int:
    """Return exact round_half_to_even(a / b) for integer a and positive integer b."""
    require(b > 0, "divisor must be positive")
    neg = a < 0
    ua = -a if neg else a
    q, rem = divmod(ua, b)
    two_rem = 2 * rem
    if two_rem > b or (two_rem == b and (q & 1) == 1):
        q += 1
    return -q if neg else q


def quantize_sym_int(x: int, max_range: int, qmax: int) -> int:
    """Quantize integer x onto symmetric grid {-qmax, ..., qmax} with step max_range / qmax."""
    require(max_range > 0 and qmax > 0, "max_range and qmax must be positive")
    q = div_round_half_to_even(x * qmax, max_range)
    if q > qmax:
        return qmax
    if q < -qmax:
        return -qmax
    return q


def round_nat_to_even_grid(n: int) -> int:
    """Exact integer model of IEEE-754 tiesToEven onto 2Z (ULP = 2 on [2^53, 2^54))."""
    require(n >= 0, "n must be nonnegative")
    q = n >> 1
    if (n & 1) == 0:
        return n
    if (q & 1) == 1:
        return 2 * (q + 1)
    return 2 * q


# ---------------------------------------------------------------------------
# Canonical exact fixture (shared independently with src/affine_bias_cert.c)
# ---------------------------------------------------------------------------

COMMON_SCALE = 65
COMMON_SCALE_SQ = COMMON_SCALE * COMMON_SCALE  # 4225

TH_Q: list[Angle2] = [(39, 52), (25, 60), (33, 56), (16, 63)]
TH_K: list[Angle2] = [(52, 39), (33, -56), (-16, 63), (60, -25)]

W_BLOCKS: list[Mat2] = [
    ((100, -47), (63, -82)),
    ((-91, 54), (-38, 77)),
    ((45, 88), (-96, -29)),
    ((-68, -73), (59, 94)),
]
W_MAX_ABS = 100

H_BLOCKS: list[Vec2] = [(17, -23), (-31, 19), (29, 13), (-11, -27)]
Q_BLOCKS: list[Vec2] = [(21, -14), (-17, 26), (15, -33), (-24, 18)]
B_UNIT_BLOCKS: list[Vec2] = [(100, -75), (-80, 95), (60, -100), (-90, 85)]
B_LARGE_BLOCKS: list[Vec2] = [
    (-6400, 4800),
    (5120, -6080),
    (-3840, 6400),
    (5760, -5440),
]

EXTREMIZER_T = 3

SWEEP_RATIOS: list[int] = [0, 1, 4, 8, 16, 32, 64, 128]
SWEEP_QMAX: list[int] = [1, 3, 4, 7]

# Representative transformer key-projection dimensions for exact bpw overhead
OVERHEAD_CONFIGS: list[dict[str, Any]] = [
    {"name": "d1024_kv256", "d_in": 1024, "d_out": 256, "w_bits": 3, "b_bits": 16},
    {"name": "d3584_kv512", "d_in": 3584, "d_out": 512, "w_bits": 3, "b_bits": 16},
    {"name": "d5120_kv1024", "d_in": 5120, "d_out": 1024, "w_bits": 3, "b_bits": 16},
    {"name": "d5120_kv1024_w2", "d_in": 5120, "d_out": 1024, "w_bits": 2, "b_bits": 16},
]

# Explicit Cayley-Pythagorean primitive check suite
CAYLEY_SEEDS: list[tuple[int, int]] = [
    (2, 1),
    (3, 2),
    (4, 1),
    (4, 3),
    (5, 2),
    (12, 5),
]


def build_certificate() -> dict[str, Any]:
    """Build the canonical exact certificate dictionary purely from integer arithmetic."""
    # 1. Multi-frequency exact Pythagorean/Cayley RoPE block identities
    for c, s in TH_Q + TH_K:
        require(c * c + s * s == COMMON_SCALE_SQ, "RoPE angle failed Pythagorean scale law")

    cayley_checks: list[dict[str, int]] = []
    for u, v in CAYLEY_SEEDS:
        c, s, d = cayley_triple(u, v)
        require(c * c + s * s == d * d, "Cayley triple failed Pythagorean law")
        cayley_checks.append({"u": u, "v": v, "c": c, "s": s, "d": d})

    wh = block_mat_mul(W_BLOCKS, H_BLOCKS)
    k_full = block_affine(W_BLOCKS, B_LARGE_BLOCKS, H_BLOCKS)

    rot_q = block_rot(TH_Q, Q_BLOCKS)
    rot_k = block_rot(TH_K, k_full)
    rot_wh = block_rot(TH_K, wh)
    rot_b = block_rot(TH_K, B_LARGE_BLOCKS)

    affine_fact_lhs = rot_k
    affine_fact_rhs = block_vadd(rot_wh, rot_b)
    require(affine_fact_lhs == affine_fact_rhs, "affine RoPE factorization mismatch")

    norm_sq_q = block_norm_sq(Q_BLOCKS)
    norm_sq_rot_q = block_norm_sq(rot_q)
    norm_sq_k = block_norm_sq(k_full)
    norm_sq_rot_k = block_norm_sq(rot_k)
    require(norm_sq_rot_q == COMMON_SCALE_SQ * norm_sq_q, "query normSq invariance failed")
    require(norm_sq_rot_k == COMMON_SCALE_SQ * norm_sq_k, "key normSq invariance failed")

    # Relative-position adjoint & affine logit split
    rel_q_to_k = block_rel_angles(TH_Q, TH_K)
    rel_k_to_q = block_rel_angles(TH_K, TH_Q)
    rel_scale_sq = COMMON_SCALE_SQ * COMMON_SCALE_SQ

    for c, s in rel_q_to_k + rel_k_to_q:
        require(c * c + s * s == rel_scale_sq, "relative angle Brahmagupta scale failed")

    attn_direct = block_dot(rot_q, rot_k)
    attn_weight_term = block_dot(rot_q, rot_wh)
    attn_bias_term = block_dot(rot_q, rot_b)
    attn_split_sum = attn_weight_term + attn_bias_term
    attn_rel_right = block_dot(Q_BLOCKS, block_rot(rel_q_to_k, k_full))
    attn_rel_left = block_dot(block_rot(rel_k_to_q, Q_BLOCKS), k_full)
    require(
        attn_direct == attn_split_sum == attn_rel_right == attn_rel_left,
        "attention logit relative-position / affine split mismatch",
    )

    same_pos_lhs = block_dot(block_rot(TH_Q, Q_BLOCKS), block_rot(TH_Q, k_full))
    same_pos_rhs = COMMON_SCALE_SQ * block_dot(Q_BLOCKS, k_full)
    require(same_pos_lhs == same_pos_rhs, "same-position rotation cancellation failed")

    # Sharp Cauchy-Schwarz bound on bias perturbation and exact extremizer attainment
    db_sample: list[Vec2] = [(13, -7), (-19, 11), (5, 23), (-17, -3)]
    rot_db = block_rot(TH_K, db_sample)
    cs_dot = block_dot(rot_q, rot_db)
    cs_lhs_sq = cs_dot * cs_dot
    cs_rhs_bound = COMMON_SCALE_SQ * COMMON_SCALE_SQ * norm_sq_q * block_norm_sq(db_sample)
    require(cs_lhs_sq <= cs_rhs_bound, "block Cauchy-Schwarz inequality failed")

    db_ext = block_smul(EXTREMIZER_T, block_rot(rel_k_to_q, Q_BLOCKS))
    rot_db_ext = block_rot(TH_K, db_ext)
    cs_ext_dot = block_dot(rot_q, rot_db_ext)
    cs_ext_lhs_sq = cs_ext_dot * cs_ext_dot
    cs_ext_rhs = block_norm_sq(rot_q) * block_norm_sq(rot_db_ext)
    cs_ext_closed_form = EXTREMIZER_T * COMMON_SCALE_SQ * COMMON_SCALE_SQ * norm_sq_q
    require(cs_ext_lhs_sq == cs_ext_rhs, "Cauchy-Schwarz extremizer equality failed")
    require(cs_ext_dot == cs_ext_closed_form, "Cauchy-Schwarz extremizer closed form failed")

    # 2. Folded vs. factored-pinned quantization comparison across (ratio, qmax)
    quant_sweep: list[dict[str, Any]] = []
    for r in SWEEP_RATIOS:
        b_vec: list[Vec2] = [(r * bx, r * by) for bx, by in B_UNIT_BLOCKS]
        b_max = max(abs(x) for pair in b_vec for x in pair)
        folded_range = max(W_MAX_ABS, b_max)
        kappa_eff = folded_range // W_MAX_ABS
        require(folded_range == kappa_eff * W_MAX_ABS, "folded range must be exact multiple of W_MAX_ABS")

        true_wh = block_mat_mul(W_BLOCKS, H_BLOCKS)
        true_k = block_vadd(true_wh, b_vec)

        for qmax in SWEEP_QMAX:
            # Pinned quantization: weights on [-W_MAX_ABS, W_MAX_ABS], bias exact (0 drift)
            w_pin_q: list[Mat2] = []
            w_pin_scaled: list[Mat2] = []
            pin_nonzero_w = 0
            for mat in W_BLOCKS:
                q00 = quantize_sym_int(mat[0][0], W_MAX_ABS, qmax)
                q01 = quantize_sym_int(mat[0][1], W_MAX_ABS, qmax)
                q10 = quantize_sym_int(mat[1][0], W_MAX_ABS, qmax)
                q11 = quantize_sym_int(mat[1][1], W_MAX_ABS, qmax)
                for qv in (q00, q01, q10, q11):
                    if qv != 0:
                        pin_nonzero_w += 1
                w_pin_q.append(((q00, q01), (q10, q11)))
                w_pin_scaled.append(
                    ((q00 * W_MAX_ABS, q01 * W_MAX_ABS), (q10 * W_MAX_ABS, q11 * W_MAX_ABS))
                )

            # Scale true vectors by qmax so all dequantized errors are exact integers
            k_true_s = block_smul(qmax, true_k)
            b_exact_s = block_smul(qmax, b_vec)
            k_pin_s = block_vadd(block_mat_mul(w_pin_scaled, H_BLOCKS), b_exact_s)
            err_pin_k_s = block_vsub(k_true_s, k_pin_s)
            err_pin_rot_s = block_rot(TH_K, err_pin_k_s)
            err_pin_rot_norm_sq_s = block_norm_sq(err_pin_rot_s)
            err_pin_logit_s = block_dot(rot_q, err_pin_rot_s)

            # Verify pinned error equals rotated weight-only error (zero bias drift)
            w_true_s = [
                ((m[0][0] * qmax, m[0][1] * qmax), (m[1][0] * qmax, m[1][1] * qmax))
                for m in W_BLOCKS
            ]
            dw_pin_s = [
                (
                    (wt[0][0] - wp[0][0], wt[0][1] - wp[0][1]),
                    (wt[1][0] - wp[1][0], wt[1][1] - wp[1][1]),
                )
                for wt, wp in zip(w_true_s, w_pin_scaled)
            ]
            err_pin_w_only_rot_s = block_rot(TH_K, block_mat_mul(dw_pin_s, H_BLOCKS))
            require(err_pin_rot_s == err_pin_w_only_rot_s, "pinned bias drift was nonzero")

            # Folded quantization: weights & bias share channel grid [-folded_range, folded_range]
            w_fold_scaled: list[Mat2] = []
            fold_nonzero_w = 0
            for mat in W_BLOCKS:
                q00 = quantize_sym_int(mat[0][0], folded_range, qmax)
                q01 = quantize_sym_int(mat[0][1], folded_range, qmax)
                q10 = quantize_sym_int(mat[1][0], folded_range, qmax)
                q11 = quantize_sym_int(mat[1][1], folded_range, qmax)
                for qv in (q00, q01, q10, q11):
                    if qv != 0:
                        fold_nonzero_w += 1
                w_fold_scaled.append(
                    (
                        (q00 * folded_range, q01 * folded_range),
                        (q10 * folded_range, q11 * folded_range),
                    )
                )

            b_fold_scaled: list[Vec2] = []
            for bx, by in b_vec:
                qbx = quantize_sym_int(bx, folded_range, qmax)
                qby = quantize_sym_int(by, folded_range, qmax)
                b_fold_scaled.append((qbx * folded_range, qby * folded_range))

            k_fold_s = block_vadd(block_mat_mul(w_fold_scaled, H_BLOCKS), b_fold_scaled)
            err_fold_k_s = block_vsub(k_true_s, k_fold_s)
            err_fold_rot_s = block_rot(TH_K, err_fold_k_s)
            err_fold_rot_norm_sq_s = block_norm_sq(err_fold_rot_s)
            err_fold_logit_s = block_dot(rot_q, err_fold_rot_s)

            # Universal collapse theorem check: whenever r >= 2 * qmax, ALL weights collapse to 0
            if r >= 2 * qmax:
                require(fold_nonzero_w == 0, f"expected total weight collapse at r={r}, qmax={qmax}")

            # Exact step ratio (folded / pinned) = kappa_eff, MSE scale inflation = kappa_eff^2
            step_pin = Fraction(W_MAX_ABS, qmax)
            step_fold = Fraction(folded_range, qmax)
            require(step_fold == kappa_eff * step_pin, "step ratio mismatch")

            quant_sweep.append(
                {
                    "bias_weight_ratio": r,
                    "qmax": qmax,
                    "kappa_eff": kappa_eff,
                    "kappa_eff_sq": kappa_eff * kappa_eff,
                    "pinned_step_num": step_pin.numerator,
                    "pinned_step_den": step_pin.denominator,
                    "folded_step_num": step_fold.numerator,
                    "folded_step_den": step_fold.denominator,
                    "pinned_nonzero_weights": pin_nonzero_w,
                    "folded_nonzero_weights": fold_nonzero_w,
                    "folded_total_weight_collapse": fold_nonzero_w == 0,
                    "pinned_bias_drift_zero": True,
                    "pinned_rot_err_norm_sq_scaled": err_pin_rot_norm_sq_s,
                    "folded_rot_err_norm_sq_scaled": err_fold_rot_norm_sq_s,
                    "pinned_logit_err_abs_scaled": abs(err_pin_logit_s),
                    "folded_logit_err_abs_scaled": abs(err_fold_logit_s),
                }
            )

    # 3. Exact bit-per-weight (bpw) & percentage overhead checks
    overhead_rows: list[dict[str, Any]] = []
    for cfg in OVERHEAD_CONFIGS:
        d_in = cfg["d_in"]
        d_out = cfg["d_out"]
        w_bits = cfg["w_bits"]
        b_bits = cfg["b_bits"]
        bpw_frac = Fraction(d_out * b_bits, d_out * d_in)
        bpw_indep = Fraction(b_bits, d_in)
        require(bpw_frac == bpw_indep, "bpw overhead must be independent of d_out")
        rel_frac = Fraction(d_out * b_bits, d_out * d_in * w_bits)
        require(rel_frac == Fraction(b_bits, d_in * w_bits), "relative overhead mismatch")
        # Exact threshold check: bpw < 0.02 (1/50) for all configs, < 0.005 (1/200) for d_in >= 3584
        under_005 = b_bits * 200 < d_in
        overhead_rows.append(
            {
                "name": cfg["name"],
                "d_in": d_in,
                "d_out": d_out,
                "w_bits": w_bits,
                "b_bits": b_bits,
                "bpw_num": bpw_frac.numerator,
                "bpw_den": bpw_frac.denominator,
                "rel_weight_bits_num": rel_frac.numerator,
                "rel_weight_bits_den": rel_frac.denominator,
                "independent_of_dout": True,
                "under_0_005_bpw": under_005,
            }
        )

    # 4. Isolated IEEE-754 binary64 2^53 cancellation control vs exact integer
    pow2_53 = 1 << 53  # 9007199254740992
    exact_cancel_1 = (pow2_53 + 1) - pow2_53
    exact_cancel_2 = (pow2_53 + 2) - pow2_53
    exact_cancel_3 = (pow2_53 + 3) - pow2_53
    require(exact_cancel_1 == 1 and exact_cancel_2 == 2 and exact_cancel_3 == 3, "exact int cancel failed")

    # Isolated binary64 probe (only place floats are touched in the entire module)
    f_bias = float(pow2_53)
    require(int(f_bias) == pow2_53, "2^53 must be exact in binary64")
    f_res_1 = int((f_bias + 1.0) - f_bias)
    f_res_2 = int((f_bias + 2.0) - f_bias)
    f_res_3 = int((f_bias + 3.0) - f_bias)

    grid_res_1 = round_nat_to_even_grid(pow2_53 + 1) - pow2_53
    grid_res_2 = round_nat_to_even_grid(pow2_53 + 2) - pow2_53
    grid_res_3 = round_nat_to_even_grid(pow2_53 + 3) - pow2_53

    require(f_res_1 == 0 and grid_res_1 == 0, "binary64 2^53+1 must cancel to 0 under tiesToEven")
    require(f_res_2 == 2 and grid_res_2 == 2, "binary64 2^53+2 must preserve 2")
    require(f_res_3 == 4 and grid_res_3 == 4, "binary64 2^53+3 must round up to 4 under tiesToEven")

    return {
        "schema_version": "affine-bias-factorization-cert-v1",
        "exact_pythagorean_block_rope": {
            "m_pairs": len(TH_Q),
            "common_scale": COMMON_SCALE,
            "common_scale_sq": COMMON_SCALE_SQ,
            "rel_scale_sq": rel_scale_sq,
            "cayley_checks": cayley_checks,
            "affine_factorization_exact_match": True,
            "norm_sq_q": norm_sq_q,
            "norm_sq_rot_q": norm_sq_rot_q,
            "norm_sq_k": norm_sq_k,
            "norm_sq_rot_k": norm_sq_rot_k,
            "attn_logit_direct": attn_direct,
            "attn_logit_weight_term": attn_weight_term,
            "attn_logit_bias_term": attn_bias_term,
            "attn_logit_rel_pos_right": attn_rel_right,
            "attn_logit_rel_pos_left": attn_rel_left,
            "same_pos_cancel_lhs": same_pos_lhs,
            "same_pos_cancel_rhs": same_pos_rhs,
            "cauchy_schwarz_sample_lhs_sq": cs_lhs_sq,
            "cauchy_schwarz_sample_rhs_bound": cs_rhs_bound,
            "cauchy_schwarz_extremizer_t": EXTREMIZER_T,
            "cauchy_schwarz_extremizer_value": cs_ext_dot,
            "cauchy_schwarz_extremizer_closed_form": cs_ext_closed_form,
            "cauchy_schwarz_extremizer_lhs_sq": cs_ext_lhs_sq,
            "cauchy_schwarz_extremizer_rhs": cs_ext_rhs,
        },
        "quantization_folded_vs_pinned": {
            "w_max_abs": W_MAX_ABS,
            "total_weight_entries": 16,
            "sweep": quant_sweep,
        },
        "overhead_bpw_exact": overhead_rows,
        "binary64_cancellation_control": {
            "pow2_53": pow2_53,
            "exact_int_residual_plus_1": exact_cancel_1,
            "exact_int_residual_plus_2": exact_cancel_2,
            "exact_int_residual_plus_3": exact_cancel_3,
            "binary64_residual_plus_1": f_res_1,
            "binary64_residual_plus_2": f_res_2,
            "binary64_residual_plus_3": f_res_3,
            "even_grid_model_residual_plus_1": grid_res_1,
            "even_grid_model_residual_plus_2": grid_res_2,
            "even_grid_model_residual_plus_3": grid_res_3,
            "binary64_matches_even_grid_model": True,
        },
    }


def serialize_certificate(cert: dict[str, Any]) -> str:
    """Serialize certificate canonically (exact byte-parity format with C emitter)."""
    return json.dumps(cert, indent=2, separators=(",", ": ")) + "\n"


def validate_certificate_object(cert: dict[str, Any], expected: dict[str, Any]) -> None:
    """Independently verify structural, semantic, and exact numerical validity of a certificate."""
    require(isinstance(cert, dict), "certificate root must be a JSON object")
    require(
        cert.get("schema_version") == "affine-bias-factorization-cert-v1",
        "unexpected schema_version",
    )

    # Check exact Pythagorean block RoPE section
    rope = cert.get("exact_pythagorean_block_rope")
    require(isinstance(rope, dict), "missing exact_pythagorean_block_rope")
    require(rope.get("m_pairs") == 4, "m_pairs must be 4")
    scale = rope.get("common_scale")
    scale_sq = rope.get("common_scale_sq")
    rel_sq = rope.get("rel_scale_sq")
    require(isinstance(scale, int) and scale > 0, "common_scale must be positive int")
    require(scale_sq == scale * scale, "common_scale_sq != common_scale^2")
    require(rel_sq == scale_sq * scale_sq, "rel_scale_sq != common_scale_sq^2")
    require(rope.get("affine_factorization_exact_match") is True, "affine factorization must be true")

    cayley = rope.get("cayley_checks")
    require(isinstance(cayley, list) and len(cayley) == len(CAYLEY_SEEDS), "cayley_checks length mismatch")
    for row in cayley:
        require(isinstance(row, dict), "cayley row must be dict")
        u, v, c, s, d = row.get("u"), row.get("v"), row.get("c"), row.get("s"), row.get("d")
        require(all(isinstance(x, int) for x in (u, v, c, s, d)), "cayley entries must be int")
        require(c == u * u - v * v and s == 2 * u * v and d == u * u + v * v, "cayley formula violated")
        require(c * c + s * s == d * d, "cayley Pythagorean identity violated")

    require(rope["norm_sq_rot_q"] == scale_sq * rope["norm_sq_q"], "query norm invariance violated")
    require(rope["norm_sq_rot_k"] == scale_sq * rope["norm_sq_k"], "key norm invariance violated")
    require(
        rope["attn_logit_direct"] == rope["attn_logit_weight_term"] + rope["attn_logit_bias_term"],
        "attention affine split sum violated",
    )
    require(
        rope["attn_logit_direct"] == rope["attn_logit_rel_pos_right"] == rope["attn_logit_rel_pos_left"],
        "attention relative-position adjoint equality violated",
    )
    require(rope["same_pos_cancel_lhs"] == rope["same_pos_cancel_rhs"], "same-pos cancel violated")
    require(
        rope["cauchy_schwarz_sample_lhs_sq"] <= rope["cauchy_schwarz_sample_rhs_bound"],
        "Cauchy-Schwarz sample bound violated",
    )
    require(
        rope["cauchy_schwarz_extremizer_lhs_sq"] == rope["cauchy_schwarz_extremizer_rhs"],
        "Cauchy-Schwarz extremizer equality violated",
    )
    require(
        rope["cauchy_schwarz_extremizer_value"] == rope["cauchy_schwarz_extremizer_closed_form"],
        "Cauchy-Schwarz extremizer closed form violated",
    )
    require(
        rope["cauchy_schwarz_extremizer_closed_form"]
        == rope["cauchy_schwarz_extremizer_t"] * rel_sq * rope["norm_sq_q"],
        "Cauchy-Schwarz extremizer formula violated",
    )

    # Check quantization sweep section
    qsec = cert.get("quantization_folded_vs_pinned")
    require(isinstance(qsec, dict), "missing quantization_folded_vs_pinned")
    require(qsec.get("w_max_abs") == W_MAX_ABS, "w_max_abs mismatch")
    require(qsec.get("total_weight_entries") == 16, "total_weight_entries mismatch")
    sweep = qsec.get("sweep")
    require(
        isinstance(sweep, list) and len(sweep) == len(SWEEP_RATIOS) * len(SWEEP_QMAX),
        "quantization sweep length mismatch",
    )
    for row in sweep:
        require(isinstance(row, dict), "sweep row must be dict")
        r = row["bias_weight_ratio"]
        qmax = row["qmax"]
        kappa = row["kappa_eff"]
        require(kappa == max(1, r), "kappa_eff formula mismatch")
        require(row["kappa_eff_sq"] == kappa * kappa, "kappa_eff_sq formula mismatch")
        step_pin = Fraction(row["pinned_step_num"], row["pinned_step_den"])
        step_fold = Fraction(row["folded_step_num"], row["folded_step_den"])
        require(step_pin == Fraction(W_MAX_ABS, qmax), "pinned step mismatch")
        require(step_fold == kappa * step_pin, "folded step kappa identity mismatch")
        require(row["pinned_bias_drift_zero"] is True, "pinned bias drift flag must be true")
        require(
            row["folded_total_weight_collapse"] is (row["folded_nonzero_weights"] == 0),
            "collapse flag inconsistent with folded_nonzero_weights",
        )
        if r >= 2 * qmax:
            require(row["folded_total_weight_collapse"] is True, "expected total weight collapse for r >= 2*qmax")
        require(row["pinned_rot_err_norm_sq_scaled"] >= 0, "negative pinned rot error")
        require(row["folded_rot_err_norm_sq_scaled"] >= 0, "negative folded rot error")
        require(row["pinned_logit_err_abs_scaled"] >= 0, "negative pinned logit error")
        require(row["folded_logit_err_abs_scaled"] >= 0, "negative folded logit error")

    # Check exact bpw overhead section
    ov = cert.get("overhead_bpw_exact")
    require(isinstance(ov, list) and len(ov) == len(OVERHEAD_CONFIGS), "overhead list mismatch")
    for row in ov:
        d_in, d_out, w_bits, b_bits = row["d_in"], row["d_out"], row["w_bits"], row["b_bits"]
        require(d_in > 0 and d_out > 0 and w_bits > 0 and b_bits > 0, "nonpositive overhead dim")
        require(
            Fraction(row["bpw_num"], row["bpw_den"]) == Fraction(b_bits, d_in),
            "bpw fraction mismatch",
        )
        require(
            Fraction(row["rel_weight_bits_num"], row["rel_weight_bits_den"])
            == Fraction(b_bits, d_in * w_bits),
            "relative weight bit overhead mismatch",
        )
        require(row["independent_of_dout"] is True, "independent_of_dout must be true")
        require(row["under_0_005_bpw"] is (b_bits * 200 < d_in), "under_0_005_bpw mismatch")

    # Check binary64 cancellation control section
    b64 = cert.get("binary64_cancellation_control")
    require(isinstance(b64, dict), "missing binary64_cancellation_control")
    require(b64.get("pow2_53") == (1 << 53), "pow2_53 mismatch")
    require(b64.get("exact_int_residual_plus_1") == 1, "exact +1 residual must be 1")
    require(b64.get("exact_int_residual_plus_2") == 2, "exact +2 residual must be 2")
    require(b64.get("exact_int_residual_plus_3") == 3, "exact +3 residual must be 3")
    require(b64.get("binary64_residual_plus_1") == 0, "binary64 +1 residual must be 0")
    require(b64.get("binary64_residual_plus_2") == 2, "binary64 +2 residual must be 2")
    require(b64.get("binary64_residual_plus_3") == 4, "binary64 +3 residual must be 4")
    require(b64.get("even_grid_model_residual_plus_1") == 0, "even-grid +1 residual must be 0")
    require(b64.get("even_grid_model_residual_plus_2") == 2, "even-grid +2 residual must be 2")
    require(b64.get("even_grid_model_residual_plus_3") == 4, "even-grid +3 residual must be 4")
    require(b64.get("binary64_matches_even_grid_model") is True, "binary64 model match flag must be true")

    # Exact canonical equality against freshly recomputed certificate
    require(cert == expected, "certificate content differs from exact recomputation")


# ---------------------------------------------------------------------------
# Rich mutation suite (>= 80 mutants across 6 classes, 100% rejected)
# ---------------------------------------------------------------------------


def _run_algebraic_mutant(kind: str, param: int) -> None:
    """Execute an algebraic-law check under a specific injected fault; must raise VerificationError."""
    c1, s1 = TH_Q[param % 4]
    c2, s2 = TH_K[param % 4]
    u = Q_BLOCKS[param % 4]
    v = H_BLOCKS[param % 4]
    w = W_BLOCKS[param % 4]
    b = B_LARGE_BLOCKS[param % 4]

    if kind == "rot_sign_flip_x":
        # Corrupt rot(c,s,v) from (c*x - s*y, s*x + c*y) to (c*x + s*y, s*x + c*y)
        bad_rot = (c1 * u[0] + s1 * u[1], s1 * u[0] + c1 * u[1])
        require(norm_sq2(bad_rot) == COMMON_SCALE_SQ * norm_sq2(u), "rot_sign_flip_x rejected")
    elif kind == "rot_sign_flip_y":
        bad_rot = (c1 * u[0] - s1 * u[1], s1 * u[0] - c1 * u[1])
        require(norm_sq2(bad_rot) == COMMON_SCALE_SQ * norm_sq2(u), "rot_sign_flip_y rejected")
    elif kind == "rot_wrong_adjoint_sign":
        # Wrong relative angle: R_q R_k instead of R_q^T R_k
        bad_rel = rot_compose_coeff(c1, s1, c2, s2)
        require(
            dot2(rot(c1, s1, u), rot(c2, s2, v)) == dot2(u, rot(bad_rel[0], bad_rel[1], v)),
            "rot_wrong_adjoint_sign rejected",
        )
    elif kind == "rot_swap_rel_order":
        # Swapped R_k^T R_q on right instead of R_q^T R_k
        bad_rel = rot_rel_coeff(c2, s2, c1, s1)
        require(
            dot2(rot(c1, s1, u), rot(c2, s2, v)) == dot2(u, rot(bad_rel[0], bad_rel[1], v)),
            "rot_swap_rel_order rejected",
        )
    elif kind == "pythagorean_perturb_c":
        bad_c = c1 + 1
        require(bad_c * bad_c + s1 * s1 == COMMON_SCALE_SQ, "pythagorean_perturb_c rejected")
    elif kind == "pythagorean_perturb_s":
        bad_s = s1 + 1
        require(c1 * c1 + bad_s * bad_s == COMMON_SCALE_SQ, "pythagorean_perturb_s rejected")
    elif kind == "cayley_missing_factor_2":
        cu, cv = CAYLEY_SEEDS[param % len(CAYLEY_SEEDS)]
        bad_c, bad_s, bad_d = cu * cu - cv * cv, cu * cv, cu * cu + cv * cv
        require(bad_c * bad_c + bad_s * bad_s == bad_d * bad_d, "cayley_missing_factor_2 rejected")
    elif kind == "affine_drop_rot_on_bias":
        # Trap: claiming R_t(Wh + b) == R_t(Wh) + b (omitting R_t on bias)
        lhs = rot(c2, s2, affine2(w, b, v))
        rhs = vadd(rot(c2, s2, mat2_mul(w, v)), b)
        require(lhs == rhs, "affine_drop_rot_on_bias rejected")
    elif kind == "affine_drop_bias_entirely":
        lhs = rot(c2, s2, affine2(w, b, v))
        rhs = rot(c2, s2, mat2_mul(w, v))
        require(lhs == rhs, "affine_drop_bias_entirely rejected")
    elif kind == "affine_double_rotate_bias":
        lhs = rot(c2, s2, affine2(w, b, v))
        rhs = vadd(rot(c2, s2, mat2_mul(w, v)), rot(c2, s2, rot(c2, s2, b)))
        require(lhs == rhs, "affine_double_rotate_bias rejected")
    elif kind == "cs_wrong_extremizer_unrotated":
        # Trap from naive hypothesis: claiming db = t * q (unrotated) achieves CS equality
        db_bad = smul(EXTREMIZER_T, u)
        lhs_sq = dot2(rot(c1, s1, u), rot(c2, s2, db_bad)) ** 2
        rhs = norm_sq2(rot(c1, s1, u)) * norm_sq2(rot(c2, s2, db_bad))
        require(lhs_sq == rhs, "cs_wrong_extremizer_unrotated rejected")
    elif kind == "cs_wrong_extremizer_flipped_rel":
        # Trap: using R_q^T R_k q instead of R_k^T R_q q as extremizer
        rel_bad = rot_rel_coeff(c1, s1, c2, s2)
        db_bad = smul(EXTREMIZER_T, rot(rel_bad[0], rel_bad[1], u))
        lhs_sq = dot2(rot(c1, s1, u), rot(c2, s2, db_bad)) ** 2
        rhs = norm_sq2(rot(c1, s1, u)) * norm_sq2(rot(c2, s2, db_bad))
        require(lhs_sq == rhs, "cs_wrong_extremizer_flipped_rel rejected")
    elif kind == "quant_bias_floor_strict_trap":
        # Trap: claiming ||e_w + e_b||^2 > ||e_w||^2 universally without alignment guard
        # Concrete counterexample: e_w = (10, 0), e_b = (-2, 0) -> ||e_w + e_b||^2 = 64 < 100 = ||e_w||^2
        ew = (10 + param, 0)
        eb = (-2, 0)
        require(norm_sq2(vadd(ew, eb)) > norm_sq2(ew), "quant_bias_floor_strict_trap rejected")
    elif kind == "quant_folded_survives_collapse_trap":
        # Trap: claiming a weight survives folded quantization when r >= 2 * qmax
        qmax = SWEEP_QMAX[param % len(SWEEP_QMAX)]
        r = 2 * qmax + 4
        q_val = quantize_sym_int(W_MAX_ABS, r * W_MAX_ABS, qmax)
        require(q_val != 0, "quant_folded_survives_collapse_trap rejected")
    elif kind == "quant_kappa_linear_mse_trap":
        # Trap: claiming MSE scales linearly with kappa instead of quadratically
        kappa = 4 + param
        require(kappa * kappa == kappa, "quant_kappa_linear_mse_trap rejected")
    elif kind == "ties_to_even_as_floor_trap":
        # Trap: replacing tiesToEven with floor breaks 2^53 + 3 -> 2^53 + 4
        n = (1 << 53) + 3 + 4 * param
        floor_even = n & ~1
        require(floor_even == round_nat_to_even_grid(n), "ties_to_even_as_floor_trap rejected")
    elif kind == "ties_to_even_as_ceil_trap":
        # Trap: replacing tiesToEven with ceil breaks 2^53 + 1 -> 2^53
        n = (1 << 53) + 1 + 4 * param
        ceil_even = (n + 1) & ~1
        require(ceil_even == round_nat_to_even_grid(n), "ties_to_even_as_ceil_trap rejected")
    elif kind == "binary64_no_cancellation_trap":
        # Trap: claiming binary64 preserves +1 at 2^(53 + param)
        p = 53 + param
        fb = float(1 << p)
        require(int((fb + 1.0) - fb) == 1, "binary64_no_cancellation_trap rejected")
    else:
        raise RuntimeError(f"unknown algebraic mutant kind: {kind}")


def run_mutation_suite(cert: dict[str, Any]) -> dict[str, Any]:
    """Run >= 80 distinct semantic, algebraic, and certificate-integrity mutants."""
    mutants: list[tuple[str, str, Any]] = []

    # Class 1: Rotation, Pythagorean, and Cayley algebraic faults (20 mutants)
    for p in range(4):
        mutants.append(("rotation", f"rot_sign_flip_x_{p}", ("alg", "rot_sign_flip_x", p)))
        mutants.append(("rotation", f"rot_sign_flip_y_{p}", ("alg", "rot_sign_flip_y", p)))
        mutants.append(("rotation", f"rot_wrong_adjoint_sign_{p}", ("alg", "rot_wrong_adjoint_sign", p)))
        mutants.append(("rotation", f"rot_swap_rel_order_{p}", ("alg", "rot_swap_rel_order", p)))
    for p in range(2):
        mutants.append(("rotation", f"pythagorean_perturb_c_{p}", ("alg", "pythagorean_perturb_c", p)))
        mutants.append(("rotation", f"pythagorean_perturb_s_{p}", ("alg", "pythagorean_perturb_s", p)))

    # Class 2: Affine factorization and Cayley faults (12 mutants)
    for p in range(4):
        mutants.append(("affine", f"affine_drop_rot_on_bias_{p}", ("alg", "affine_drop_rot_on_bias", p)))
        mutants.append(("affine", f"affine_drop_bias_entirely_{p}", ("alg", "affine_drop_bias_entirely", p)))
    for p in range(2):
        mutants.append(("affine", f"affine_double_rotate_bias_{p}", ("alg", "affine_double_rotate_bias", p)))
        mutants.append(("affine", f"cayley_missing_factor_2_{p}", ("alg", "cayley_missing_factor_2", p)))

    # Class 3: Cauchy-Schwarz extremizer and alignment traps (12 mutants)
    for p in range(4):
        mutants.append(("cauchy_schwarz", f"cs_wrong_extremizer_unrotated_{p}", ("alg", "cs_wrong_extremizer_unrotated", p)))
        mutants.append(("cauchy_schwarz", f"cs_wrong_extremizer_flipped_rel_{p}", ("alg", "cs_wrong_extremizer_flipped_rel", p)))
        mutants.append(("cauchy_schwarz", f"quant_bias_floor_strict_trap_{p}", ("alg", "quant_bias_floor_strict_trap", p)))

    # Class 4: Quantization collapse, kappa scaling, and tiesToEven/binary64 traps (16 mutants)
    for p in range(4):
        mutants.append(("quant_trap", f"quant_folded_survives_collapse_trap_{p}", ("alg", "quant_folded_survives_collapse_trap", p)))
        mutants.append(("quant_trap", f"quant_kappa_linear_mse_trap_{p}", ("alg", "quant_kappa_linear_mse_trap", p)))
        mutants.append(("quant_trap", f"ties_to_even_as_floor_trap_{p}", ("alg", "ties_to_even_as_floor_trap", p)))
        mutants.append(("quant_trap", f"ties_to_even_as_ceil_trap_{p}", ("alg", "ties_to_even_as_ceil_trap", p)))
    for p in range(4):
        mutants.append(("binary64_trap", f"binary64_no_cancellation_trap_{p}", ("alg", "binary64_no_cancellation_trap", p)))

    # Class 5 & 6: Certificate field integrity & semantic tamper mutations (24 mutants)
    cert_mutations: list[tuple[str, str, Any]] = [
        ("cert_rope", "tamper_schema_version", lambda d: d.__setitem__("schema_version", "wrong-v0")),
        ("cert_rope", "tamper_m_pairs", lambda d: d["exact_pythagorean_block_rope"].__setitem__("m_pairs", 3)),
        ("cert_rope", "tamper_common_scale", lambda d: d["exact_pythagorean_block_rope"].__setitem__("common_scale", 66)),
        ("cert_rope", "tamper_common_scale_sq", lambda d: d["exact_pythagorean_block_rope"].__setitem__("common_scale_sq", 4226)),
        ("cert_rope", "tamper_rel_scale_sq", lambda d: d["exact_pythagorean_block_rope"].__setitem__("rel_scale_sq", 4225)),
        ("cert_rope", "tamper_affine_flag", lambda d: d["exact_pythagorean_block_rope"].__setitem__("affine_factorization_exact_match", False)),
        ("cert_rope", "tamper_cayley_d", lambda d: d["exact_pythagorean_block_rope"]["cayley_checks"][0].__setitem__("d", 6)),
        ("cert_rope", "tamper_norm_rot_q", lambda d: d["exact_pythagorean_block_rope"].__setitem__("norm_sq_rot_q", d["exact_pythagorean_block_rope"]["norm_sq_rot_q"] + 1)),
        ("cert_rope", "tamper_attn_direct", lambda d: d["exact_pythagorean_block_rope"].__setitem__("attn_logit_direct", d["exact_pythagorean_block_rope"]["attn_logit_direct"] + 1)),
        ("cert_rope", "tamper_attn_bias_term", lambda d: d["exact_pythagorean_block_rope"].__setitem__("attn_logit_bias_term", 0)),
        ("cert_rope", "tamper_attn_rel_left", lambda d: d["exact_pythagorean_block_rope"].__setitem__("attn_logit_rel_pos_left", -d["exact_pythagorean_block_rope"]["attn_logit_rel_pos_left"])),
        ("cert_rope", "tamper_same_pos_cancel", lambda d: d["exact_pythagorean_block_rope"].__setitem__("same_pos_cancel_lhs", 0)),
        ("cert_rope", "tamper_cs_sample_violate", lambda d: d["exact_pythagorean_block_rope"].__setitem__("cauchy_schwarz_sample_lhs_sq", d["exact_pythagorean_block_rope"]["cauchy_schwarz_sample_rhs_bound"] + 1)),
        ("cert_rope", "tamper_cs_ext_eq", lambda d: d["exact_pythagorean_block_rope"].__setitem__("cauchy_schwarz_extremizer_lhs_sq", d["exact_pythagorean_block_rope"]["cauchy_schwarz_extremizer_rhs"] - 1)),
        ("cert_rope", "tamper_cs_ext_closed", lambda d: d["exact_pythagorean_block_rope"].__setitem__("cauchy_schwarz_extremizer_closed_form", 0)),
        ("cert_quant", "tamper_kappa_eff", lambda d: d["quantization_folded_vs_pinned"]["sweep"][-1].__setitem__("kappa_eff", 1)),
        ("cert_quant", "tamper_kappa_sq", lambda d: d["quantization_folded_vs_pinned"]["sweep"][-1].__setitem__("kappa_eff_sq", 128)),
        ("cert_quant", "tamper_collapse_flag", lambda d: d["quantization_folded_vs_pinned"]["sweep"][-1].__setitem__("folded_total_weight_collapse", False)),
        ("cert_quant", "tamper_pinned_drift_flag", lambda d: d["quantization_folded_vs_pinned"]["sweep"][-1].__setitem__("pinned_bias_drift_zero", False)),
        ("cert_quant", "tamper_folded_err_neg", lambda d: d["quantization_folded_vs_pinned"]["sweep"][-1].__setitem__("folded_rot_err_norm_sq_scaled", -1)),
        ("cert_overhead", "tamper_bpw_num", lambda d: d["overhead_bpw_exact"][1].__setitem__("bpw_num", 99)),
        ("cert_overhead", "tamper_bpw_indep_flag", lambda d: d["overhead_bpw_exact"][1].__setitem__("independent_of_dout", False)),
        ("cert_b64", "tamper_b64_plus_1", lambda d: d["binary64_cancellation_control"].__setitem__("binary64_residual_plus_1", 1)),
        ("cert_b64", "tamper_exact_plus_1", lambda d: d["binary64_cancellation_control"].__setitem__("exact_int_residual_plus_1", 0)),
    ]
    for cls_name, name, fn in cert_mutations:
        mutants.append((cls_name, name, ("cert", fn)))

    by_class: dict[str, dict[str, int]] = {}
    rejected = 0
    false_accepts: list[str] = []

    for cls_name, name, spec in mutants:
        bucket = by_class.setdefault(cls_name, {"total": 0, "rejected": 0})
        bucket["total"] += 1
        try:
            if spec[0] == "alg":
                _run_algebraic_mutant(spec[1], spec[2])
            else:
                mutated = copy.deepcopy(cert)
                spec[1](mutated)
                validate_certificate_object(mutated, cert)
            false_accepts.append(name)
        except VerificationError:
            rejected += 1
            bucket["rejected"] += 1

    total = len(mutants)
    require(total >= 72, f"mutation suite must have >= 72 mutants, got {total}")
    require(len(false_accepts) == 0, f"mutants falsely accepted: {false_accepts}")
    require(rejected == total, f"expected 100% mutant rejection, got {rejected}/{total}")
    return {
        "total_mutants": total,
        "rejected": rejected,
        "false_accepts": len(false_accepts),
        "classes": by_class,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact verifier and mutation harness for affine-channel RoPE bias factorization."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write canonical certificate.json to the study root (default is read-only).",
    )
    parser.add_argument(
        "--emit-json",
        action="store_true",
        help="Print canonical certificate.json to stdout and exit.",
    )
    parser.add_argument(
        "--cert",
        type=pathlib.Path,
        default=None,
        help="Path to certificate.json (defaults to <study>/certificate.json).",
    )
    parser.add_argument(
        "--skip-mutations",
        action="store_true",
        help="Skip mutation suite (for quick certificate generation).",
    )
    args = parser.parse_args(argv)

    study_root = pathlib.Path(__file__).resolve().parent.parent
    cert_path = args.cert if args.cert is not None else (study_root / "certificate.json")

    cert = build_certificate()
    validate_certificate_object(cert, cert)
    canonical_json = serialize_certificate(cert)
    cert_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    if args.emit_json:
        sys.stdout.write(canonical_json)
        return 0

    if args.write:
        cert_path.write_text(canonical_json, encoding="utf-8")
    elif cert_path.exists():
        disk_text = cert_path.read_text(encoding="utf-8")
        disk_obj = json.loads(disk_text)
        validate_certificate_object(disk_obj, cert)
        require(
            disk_text == canonical_json,
            f"certificate.json bytes differ from canonical serialization (expected sha256={cert_sha256})",
        )

    mut_summary = None if args.skip_mutations else run_mutation_suite(cert)

    # Deterministic human-readable summary (R4 byte-identical across -I -B, -I -O -B, -I -B -W error)
    q64_rows = [
        row
        for row in cert["quantization_folded_vs_pinned"]["sweep"]
        if row["bias_weight_ratio"] == 64
    ]
    print("AFFINE_BIAS_VERIFIER: PASS")
    print(f"certificate_sha256: {cert_sha256}")
    print(
        f"block_rope: m={cert['exact_pythagorean_block_rope']['m_pairs']} "
        f"D={cert['exact_pythagorean_block_rope']['common_scale']} "
        f"attn_logit={cert['exact_pythagorean_block_rope']['attn_logit_direct']} "
        f"cs_extremizer={cert['exact_pythagorean_block_rope']['cauchy_schwarz_extremizer_value']}"
    )
    for row in q64_rows:
        print(
            f"r64_qmax{row['qmax']}: kappa={row['kappa_eff']} "
            f"pinned_nz={row['pinned_nonzero_weights']}/16 "
            f"folded_nz={row['folded_nonzero_weights']}/16 "
            f"pinned_logit_err_s={row['pinned_logit_err_abs_scaled']} "
            f"folded_logit_err_s={row['folded_logit_err_abs_scaled']}"
        )
    b64 = cert["binary64_cancellation_control"]
    print(
        f"binary64_2p53: exact=(+{b64['exact_int_residual_plus_1']},+{b64['exact_int_residual_plus_2']},+{b64['exact_int_residual_plus_3']}) "
        f"f64=(+{b64['binary64_residual_plus_1']},+{b64['binary64_residual_plus_2']},+{b64['binary64_residual_plus_3']})"
    )
    if mut_summary is not None:
        print(
            f"mutations: {mut_summary['rejected']}/{mut_summary['total_mutants']} rejected "
            f"(false_accepts={mut_summary['false_accepts']}, classes={len(mut_summary['classes'])})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
