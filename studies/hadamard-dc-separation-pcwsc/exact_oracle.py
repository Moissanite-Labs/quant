#!/usr/bin/env python3
"""Independent pure-stdlib exact-Q (int / fractions.Fraction) oracle for
Hadamard DC separation, non-dyadic Had.16.3^T orientation asymmetry on A = D,
and PC-WSC+DRQ (H_a = H + a I) orthogonal coupling.

Zero third-party dependencies, zero bare assert statements, deterministic
across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import sys
from typing import List, Sequence, Tuple


HAD163_MASKS: Tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666,
    0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C,
    0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def sylvester_matrix(n: int) -> List[List[int]]:
    if n <= 0 or (n & (n - 1)) != 0:
        fail(f"sylvester_matrix requires power of two, got {n}")
    return [
        [1 if ((i & j).bit_count() & 1) == 0 else -1 for j in range(n)]
        for i in range(n)
    ]


def had163_matrix() -> List[List[int]]:
    return [
        [-1 if ((HAD163_MASKS[i] >> j) & 1) else 1 for j in range(16)]
        for i in range(16)
    ]


def transpose(m: Sequence[Sequence[int]]) -> List[List[int]]:
    n = len(m)
    return [[m[j][i] for j in range(n)] for i in range(n)]


def matmul_int(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> List[List[int]]:
    n = len(a)
    return [
        [sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def check_scaled_orthog(m: Sequence[Sequence[int]]) -> bool:
    n = len(m)
    mt = transpose(m)
    mmt = matmul_int(m, mt)
    mtm = matmul_int(mt, m)
    for i in range(n):
        for j in range(n):
            want = n if i == j else 0
            if mmt[i][j] != want or mtm[i][j] != want:
                return False
    return True


def check_fraction_orthog(m: Sequence[Sequence[int]]) -> bool:
    """Verify Q * Q^T == I in exact Q using squared scale 1/n."""
    n = len(m)
    inv_n = Fraction(1, n)
    for i in range(n):
        for j in range(n):
            dot = Fraction(sum(m[i][k] * m[j][k] for k in range(n)), 1) * inv_n
            want = Fraction(1, 1) if i == j else Fraction(0, 1)
            if dot != want:
                return False
    return True


def offdiag8_l1_and_f2_diag16(
    q: Sequence[Sequence[int]], d: Sequence[int]
) -> Tuple[int, int]:
    l1 = 0
    f2 = 0
    for i in range(8):
        for j in range(8, 16):
            v = sum(q[i][k] * d[k] * q[j][k] for k in range(16))
            l1 += abs(v)
            f2 += v * v
    return l1, f2


def offdiag8_l1_sym16(
    q: Sequence[Sequence[int]], b: Sequence[Sequence[int]]
) -> int:
    qb = matmul_int(q, b)
    qt = transpose(q)
    c = matmul_int(qb, qt)
    total = 0
    for i in range(8):
        for j in range(8, 16):
            total += abs(c[i][j])
    return total


def build_exact_parity_payload() -> dict:
    h16 = sylvester_matrix(16)
    h64 = sylvester_matrix(64)
    h163 = had163_matrix()
    h163t = transpose(h163)
    h16_shift1 = [[h16[i][(j + 1) & 15] for j in range(16)] for i in range(16)]

    def odd_swap09(j: int) -> int:
        if j == 0:
            return 9
        if j == 9:
            return 0
        return j

    h16_swap = [[h16[i][odd_swap09(j)] for j in range(16)] for i in range(16)]

    orth_h16 = check_scaled_orthog(h16) and check_fraction_orthog(h16)
    orth_h64 = check_scaled_orthog(h64) and check_fraction_orthog(h64)
    orth_h163 = check_scaled_orthog(h163) and check_fraction_orthog(h163)
    orth_h163t = check_scaled_orthog(h163t) and check_fraction_orthog(h163t)
    orth_shift1 = check_scaled_orthog(h16_shift1) and check_fraction_orthog(h16_shift1)
    orth_swap = check_scaled_orthog(h16_swap) and check_fraction_orthog(h16_swap)

    # Exact DC separation + bias folding on x16, w16, b16
    x16 = [12, 7, 19, 3, 15, 22, 5, 11, 8, 17, 4, 25, 13, 9, 6, 16]
    w16 = [3, -5, 2, 7, -1, 4, -6, 2, 5, -3, 8, -2, 1, -4, 6, -3]
    b16 = 41

    sx = sum(x16)
    sw = sum(w16)
    wx = sum(w16[i] * x16[i] for i in range(16))
    x_norm2 = sum(v * v for v in x16)

    # Exact Fraction centering check
    mu_q = Fraction(sx, 16)
    z_q = [Fraction(v, 1) - mu_q for v in x16]
    if sum(z_q) != Fraction(0, 1):
        fail("Exact Fraction mean-centering failed to zero sum")
    x_norm2_q = sum(Fraction(v * v, 1) for v in x16)
    z_norm2_q = sum(v * v for v in z_q)
    if x_norm2_q != Fraction(16, 1) * mu_q * mu_q + z_norm2_q:
        fail("Exact Fraction Pythagorean energy split failed")

    # Scaled integer representation z16 = 16*x - sx
    z16 = [16 * v - sx for v in x16]
    z_norm2 = sum(v * v for v in z16)
    pyth_lhs = 16 * 16 * x_norm2
    pyth_rhs = 16 * sx * sx + z_norm2

    hz_h163t = [sum(h163t[i][j] * z16[j] for j in range(16)) for i in range(16)]
    hw_h163t = [sum(h163t[i][j] * w16[j] for j in range(16)) for i in range(16)]
    hx_h163t = [sum(h163t[i][j] * x16[j] for j in range(16)) for i in range(16)]
    hz_norm2 = sum(v * v for v in hz_h163t)
    hw_hz_dot = sum(hw_h163t[i] * hz_h163t[i] for i in range(16))
    ac_invariance_ok = all(hz_h163t[i] == 16 * hx_h163t[i] for i in range(1, 16))
    fold_lhs = 16 * 16 * (wx + b16)
    fold_rhs = hw_hz_dot + 16 * (16 * b16 + sx * sw)

    # Exact Fraction bias-fold identity check
    # (1/16) * (H163T w)^T (H163T (x - mu*1)) + (b + mu * sum(w)) == w^T x + b
    hw_q = [Fraction(v, 1) for v in hw_h163t]
    hz_q = [sum(Fraction(h163t[i][j], 1) * z_q[j] for j in range(16)) for i in range(16)]
    if hz_q[0] != Fraction(0, 1):
        fail("Exact Fraction DC coordinate after centering is nonzero")
    fold_q = Fraction(1, 16) * sum(hw_q[i] * hz_q[i] for i in range(16)) + Fraction(b16, 1) + mu_q * Fraction(sw, 1)
    if fold_q != Fraction(wx + b16, 1):
        fail("Exact Fraction bias-fold identity failed")

    # Exact A = D dead-zone & Had.16.3^T / odd-swap lift
    diag_aa = [1, 2, 3, 5, 7, 11, 13, 17, 1, 2, 3, 5, 7, 11, 13, 17]
    period4 = [1, 2, 3, 5, 1, 2, 3, 5, 1, 2, 3, 5, 1, 2, 3, 5]
    scalar7 = [7] * 16

    sym_aa = [[0] * 16 for _ in range(16)]
    for i in range(8):
        for j in range(8):
            v = ((i + j) % 5) - 2
            if i == j:
                v = (i + 1) * 3
            sym_aa[i][j] = v
            sym_aa[i + 8][j + 8] = v

    l1_h16_aa, _ = offdiag8_l1_and_f2_diag16(h16, diag_aa)
    l1_h163_aa, _ = offdiag8_l1_and_f2_diag16(h163, diag_aa)
    l1_h163t_aa, f2_h163t_aa = offdiag8_l1_and_f2_diag16(h163t, diag_aa)
    l1_shift1_aa, _ = offdiag8_l1_and_f2_diag16(h16_shift1, diag_aa)
    l1_swap09_aa, f2_swap09_aa = offdiag8_l1_and_f2_diag16(h16_swap, diag_aa)
    l1_h16_p4, _ = offdiag8_l1_and_f2_diag16(h16, period4)
    l1_h163t_p4, _ = offdiag8_l1_and_f2_diag16(h163t, period4)
    l1_h16_sym = offdiag8_l1_sym16(h16, sym_aa)
    l1_h163_sym = offdiag8_l1_sym16(h163, sym_aa)
    l1_h163t_sym = offdiag8_l1_sym16(h163t, sym_aa)
    l1_h163t_scalar, _ = offdiag8_l1_and_f2_diag16(h163t, scalar7)

    # Exact PC-WSC+DRQ orthogonal coupling
    x_mat = [[((t * 7 + j * 3) % 11) + 2 for j in range(16)] for t in range(8)]
    s_vec = [sum(x_mat[t][j] for t in range(8)) for j in range(16)]
    ridge_a = 5
    h_gram = [
        [sum(x_mat[t][i] * x_mat[t][j] for t in range(8)) for j in range(16)]
        for i in range(16)
    ]
    h_a = [
        [h_gram[i][j] + (ridge_a if i == j else 0) for j in range(16)]
        for i in range(16)
    ]
    tr_h = sum(h_gram[i][i] for i in range(16))
    tr_ha = sum(h_a[i][i] for i in range(16))

    q_t = transpose(h163t)
    qhaq = matmul_int(matmul_int(q_t, h_a), h163t)
    qhq = matmul_int(matmul_int(q_t, h_gram), h163t)
    tr_qhaq = sum(qhaq[i][i] for i in range(16))
    ridge_commute_ok = all(
        qhaq[i][j] == qhq[i][j] + (ridge_a * 16 if i == j else 0)
        for i in range(16)
        for j in range(16)
    )

    err_e = [2, -1, 3, -2, 1, 0, -3, 2, -1, 4, -2, 1, -3, 2, 1, -1]
    ha_e = [sum(h_a[i][j] * err_e[j] for j in range(16)) for i in range(16)]
    e_ha_e = sum(err_e[i] * ha_e[i] for i in range(16))

    qe = [sum(h163t[i][j] * err_e[j] for j in range(16)) for i in range(16)]
    qhaqt = matmul_int(matmul_int(h163t, h_a), q_t)
    rot_quad = sum(
        qe[i] * sum(qhaqt[i][j] * qe[j] for j in range(16))
        for i in range(16)
    )

    # Exact Fraction trace & quadratic form invariance check
    tr_qhaq_q = Fraction(tr_qhaq, 16)
    if tr_qhaq_q != Fraction(tr_ha, 1):
        fail("Exact Fraction trace invariance failed")
    if Fraction(rot_quad, 256) != Fraction(e_ha_e, 1):
        fail("Exact Fraction quadratic form isometry failed")

    # Exact centered-Gram rank-1 DC drop
    e_s = sum(err_e[j] * s_vec[j] for j in range(16))
    s_norm2 = sum(v * v for v in s_vec)
    raw_q = 0
    cent_q = 0
    cent_tr = 0
    for t in range(8):
        ex = sum(err_e[j] * x_mat[t][j] for j in range(16))
        ecx = sum(err_e[j] * (8 * x_mat[t][j] - s_vec[j]) for j in range(16))
        raw_q += ex * ex
        cent_q += ecx * ecx
        cent_tr += sum((8 * x_mat[t][j] - s_vec[j]) ** 2 for j in range(16))
    rank1_drop_lhs = 64 * raw_q - cent_q
    rank1_drop_rhs = 8 * e_s * e_s
    trace_drop_lhs = 64 * tr_h - cent_tr
    trace_drop_rhs = 8 * s_norm2

    # Exact DRQ rank-1 objective delta
    k_idx = 3
    delta_step = -1
    e_new = list(err_e)
    e_new[k_idx] += delta_step
    e_new_ha_e_new = sum(
        e_new[i] * sum(h_a[i][j] * e_new[j] for j in range(16))
        for i in range(16)
    )
    drq_actual_delta = e_new_ha_e_new - e_ha_e
    drq_pred_delta = 2 * delta_step * ha_e[k_idx] + delta_step * delta_step * h_a[k_idx][k_idx]

    # Negative control: flipping sign of H163T[0][0] breaks orthogonality
    h163t_pert = [list(row) for row in h163t]
    h163t_pert[0][0] = -h163t_pert[0][0]
    negctrl_pert_caught = not check_scaled_orthog(h163t_pert)

    # Exact FP16 scale overhead savings (Fraction) & grouped power ratios
    bpw_per32 = Fraction(16, 32)
    bpw_per64 = Fraction(16, 64)
    bpw_saved = bpw_per32 - bpw_per64
    if bpw_saved != Fraction(1, 4):
        fail(f"Expected 1/4 bpw saved, got {bpw_saved}")
    fp16_scale_bits_saved_per_64 = int(bpw_saved * 64)
    grouped_power_ratios = [int(Fraction(k, 64)) for k in (256, 768, 1536, 3072)]

    # Verify all exact identities hold
    checks = [
        ("orth_h16", orth_h16),
        ("orth_h64", orth_h64),
        ("orth_h163", orth_h163),
        ("orth_h163t", orth_h163t),
        ("orth_shift1", orth_shift1),
        ("orth_swap", orth_swap),
        ("centered_dc_coord == 0", hz_h163t[0] == 0),
        ("uncentered_dc_coord == sx", hx_h163t[0] == sx),
        ("ac_invariance_ok", ac_invariance_ok),
        ("pyth_lhs == pyth_rhs", pyth_lhs == pyth_rhs),
        ("hz_norm2 == 16 * z_norm2", hz_norm2 == 16 * z_norm2),
        ("fold_lhs == fold_rhs", fold_lhs == fold_rhs),
        ("l1_h16_aa == 0", l1_h16_aa == 0),
        ("l1_h163_aa == 0", l1_h163_aa == 0),
        ("l1_h163t_aa > 0", l1_h163t_aa > 0),
        ("l1_shift1_aa == 0", l1_shift1_aa == 0),
        ("l1_swap09_aa > 0", l1_swap09_aa > 0),
        ("l1_h16_p4 == 0", l1_h16_p4 == 0),
        ("l1_h163t_p4 > 0", l1_h163t_p4 > 0),
        ("l1_h16_sym == 0", l1_h16_sym == 0),
        ("l1_h163_sym == 0", l1_h163_sym == 0),
        ("l1_h163t_sym > 0", l1_h163t_sym > 0),
        ("l1_h163t_scalar == 0", l1_h163t_scalar == 0),
        ("ridge_commute_ok", ridge_commute_ok),
        ("tr_qhaq == 16 * tr_ha", tr_qhaq == 16 * tr_ha),
        ("rot_quad == 256 * e_ha_e", rot_quad == 256 * e_ha_e),
        ("rank1_drop_lhs == rank1_drop_rhs", rank1_drop_lhs == rank1_drop_rhs),
        ("trace_drop_lhs == trace_drop_rhs", trace_drop_lhs == trace_drop_rhs),
        ("drq_actual_delta == drq_pred_delta", drq_actual_delta == drq_pred_delta),
        ("negctrl_pert_caught", negctrl_pert_caught),
    ]
    for name, ok in checks:
        if not ok:
            fail(f"Exact oracle check failed: {name}")

    return {
        "ac_invariance_ok": ac_invariance_ok,
        "centered_dc_coord": hz_h163t[0],
        "drq_actual_delta": drq_actual_delta,
        "drq_pred_delta": drq_pred_delta,
        "eHaE": e_ha_e,
        "f2_h163t_aa": f2_h163t_aa,
        "f2_swap09_aa": f2_swap09_aa,
        "fold_lhs": fold_lhs,
        "fold_rhs": fold_rhs,
        "fp16_scale_bits_saved_per_64": fp16_scale_bits_saved_per_64,
        "grouped_power_ratios": grouped_power_ratios,
        "hz_norm2": hz_norm2,
        "l1_h163_aa": l1_h163_aa,
        "l1_h163_sym": l1_h163_sym,
        "l1_h163t_aa": l1_h163t_aa,
        "l1_h163t_p4": l1_h163t_p4,
        "l1_h163t_scalar": l1_h163t_scalar,
        "l1_h163t_sym": l1_h163t_sym,
        "l1_h16_aa": l1_h16_aa,
        "l1_h16_p4": l1_h16_p4,
        "l1_h16_sym": l1_h16_sym,
        "l1_shift1_aa": l1_shift1_aa,
        "l1_swap09_aa": l1_swap09_aa,
        "negctrl_pert_caught": negctrl_pert_caught,
        "orth_h16": orth_h16,
        "orth_h163": orth_h163,
        "orth_h163t": orth_h163t,
        "orth_h64": orth_h64,
        "orth_shift1": orth_shift1,
        "orth_swap": orth_swap,
        "parseval_rhs": 16 * z_norm2,
        "pyth_lhs": pyth_lhs,
        "pyth_rhs": pyth_rhs,
        "rank1_drop_lhs": rank1_drop_lhs,
        "rank1_drop_rhs": rank1_drop_rhs,
        "ridge_commute_ok": ridge_commute_ok,
        "rot_quad": rot_quad,
        "rot_quad_expected": 256 * e_ha_e,
        "tr_H": tr_h,
        "tr_Ha": tr_ha,
        "tr_QHaQ": tr_qhaq,
        "tr_QHaQ_expected": 16 * tr_ha,
        "trace_drop_lhs": trace_drop_lhs,
        "trace_drop_rhs": trace_drop_rhs,
        "uncentered_dc_coord": hx_h163t[0],
    }


def build_rational_audit() -> dict:
    """Exact Fraction closed-form thresholds and FP16 scale-overhead table."""
    bpw_32 = Fraction(16, 32)
    bpw_64 = Fraction(16, 64)
    bpw_saved = bpw_32 - bpw_64
    thresholds = {}
    for k in (256, 768, 1536, 3072):
        # For M_AC = c * sigma, centered H_K strictly dominates uncentered H_K iff
        # (mu / sigma)^2 > c^2 / K. Report exact rational threshold c^2 / K for c = 3.
        c = Fraction(3, 1)
        mu_over_sigma_sq = (c * c) / Fraction(k, 1)
        # Grouped H_64 reduces DC power by exact ratio K / 64.
        power_ratio = Fraction(k, 64)
        # Example DC-dominated regime: mu/sigma = 1/2 (typical GELU/ReLU regime), c = 3:
        # Uncentered MSE / Centered MSE = K * (mu/sigma)^2 / c^2 when > 1.
        mu_sig = Fraction(1, 2)
        dc_vs_ac_power = Fraction(k, 1) * mu_sig * mu_sig / (c * c)
        thresholds[str(k)] = {
            "K": k,
            "g": 64,
            "dc_power_reduction_exact": str(power_ratio),
            "mu_over_sigma_sq_crossover_at_c3": str(mu_over_sigma_sq),
            "dc_to_ac_sq_ratio_at_mu_half_c3": str(dc_vs_ac_power),
            "centered_strictly_dominates_at_mu_half_c3": dc_vs_ac_power > Fraction(1, 1),
        }
    return {
        "fp16_scale_overhead": {
            "per_32_bpw": str(bpw_32),
            "per_64_bpw": str(bpw_64),
            "bpw_saved": str(bpw_saved),
            "bits_saved_per_64_weights": int(bpw_saved * 64),
            "relative_scale_reduction": str(bpw_saved / bpw_32),
        },
        "uniform_mse_crossover_thresholds": thresholds,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exact-Q parity and threshold oracle")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--exact-parity", action="store_true", help="Emit canonical exact parity JSON")
    mode.add_argument("--rational-audit", action="store_true", help="Emit exact Fraction threshold/scale audit JSON")
    args = parser.parse_args(argv)

    if args.rational_audit:
        payload = build_rational_audit()
    else:
        payload = build_exact_parity_payload()
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
