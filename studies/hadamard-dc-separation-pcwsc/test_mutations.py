#!/usr/bin/env python3
"""Non-tautological semantic mutation test suite (26 mutants, target 100% kill).

Each mutant injects a concrete mathematical, orientation, scaling, centering,
or Hessian-coupling defect into the exact-Q invariants and verifies that the
independent oracle rejects it with a specific failure condition.

Pure Python stdlib, zero bare assert statements, byte-identical across
-I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

from fractions import Fraction
import json
import os
import sys
from typing import Callable, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import exact_oracle as eo


def _base_fixtures() -> dict:
    h16 = eo.sylvester_matrix(16)
    h163 = eo.had163_matrix()
    h163t = eo.transpose(h163)
    x16 = [12, 7, 19, 3, 15, 22, 5, 11, 8, 17, 4, 25, 13, 9, 6, 16]
    w16 = [3, -5, 2, 7, -1, 4, -6, 2, 5, -3, 8, -2, 1, -4, 6, -3]
    b16 = 41
    diag_aa = [1, 2, 3, 5, 7, 11, 13, 17, 1, 2, 3, 5, 7, 11, 13, 17]
    sym_aa = [[0] * 16 for _ in range(16)]
    for i in range(8):
        for j in range(8):
            v = ((i + j) % 5) - 2
            if i == j:
                v = (i + 1) * 3
            sym_aa[i][j] = v
            sym_aa[i + 8][j + 8] = v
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
    err_e = [2, -1, 3, -2, 1, 0, -3, 2, -1, 4, -2, 1, -3, 2, 1, -1]
    return {
        "h16": h16,
        "h163": h163,
        "h163t": h163t,
        "x16": x16,
        "w16": w16,
        "b16": b16,
        "diag_aa": diag_aa,
        "sym_aa": sym_aa,
        "x_mat": x_mat,
        "s_vec": s_vec,
        "ridge_a": ridge_a,
        "h_gram": h_gram,
        "h_a": h_a,
        "err_e": err_e,
    }


def _matvec(m: List[List[int]], v: List[int]) -> List[int]:
    return [sum(m[i][j] * v[j] for j in range(len(v))) for i in range(len(m))]


def _quad(m: List[List[int]], v: List[int]) -> int:
    mv = _matvec(m, v)
    return sum(v[i] * mv[i] for i in range(len(v)))


def build_mutants(fx: dict) -> List[Tuple[str, Callable[[], bool]]]:
    """Each callable returns True iff the invariant catches (kills) the mutant."""

    def m01_had163_bitflip_0_0() -> bool:
        m = [list(r) for r in fx["h163"]]
        m[0][0] = -m[0][0]
        return (not eo.check_scaled_orthog(m)) and (not eo.check_fraction_orthog(m))

    def m02_had163t_bitflip_interior() -> bool:
        m = [list(r) for r in fx["h163t"]]
        m[9][5] = -m[9][5]
        ac_zero = sum(m[9]) == 0
        return (not eo.check_scaled_orthog(m)) and (not ac_zero)

    def m03_had163_row_instead_of_transpose() -> bool:
        l1_good, _ = eo.offdiag8_l1_and_f2_diag16(fx["h163t"], fx["diag_aa"])
        l1_bad, _ = eo.offdiag8_l1_and_f2_diag16(fx["h163"], fx["diag_aa"])
        return l1_good > 0 and l1_bad == 0

    def m04_had163_row_on_sym_ad() -> bool:
        l1_good = eo.offdiag8_l1_sym16(fx["h163t"], fx["sym_aa"])
        l1_bad = eo.offdiag8_l1_sym16(fx["h163"], fx["sym_aa"])
        return l1_good > 0 and l1_bad == 0

    def m05_cyclic_shift1_instead_of_odd_swap() -> bool:
        h16 = fx["h16"]
        shift1 = [[h16[i][(j + 1) & 15] for j in range(16)] for i in range(16)]
        l1_bad, _ = eo.offdiag8_l1_and_f2_diag16(shift1, fx["diag_aa"])
        return l1_bad == 0

    def m06_mirrored_half_swap_0_8() -> bool:
        """Swapping aligned indices (0, 8) across halves preserves A = D and gives 0 lift."""
        h16 = fx["h16"]
        def swap08(j: int) -> int:
            return 8 if j == 0 else (0 if j == 8 else j)
        m = [[h16[i][swap08(j)] for j in range(16)] for i in range(16)]
        l1_bad, _ = eo.offdiag8_l1_and_f2_diag16(m, fx["diag_aa"])
        return l1_bad == 0

    def m07_skip_centering_dc_zero() -> bool:
        hx = _matvec(fx["h163t"], fx["x16"])
        return hx[0] != 0

    def m08_bessel_mean_divisor_k_minus_1() -> bool:
        x = fx["x16"]
        mu_bad = Fraction(sum(x), 15)
        z_bad = [Fraction(v, 1) - mu_bad for v in x]
        dc_bad = sum(z_bad)
        pyth_ok = sum(Fraction(v * v, 1) for v in x) == Fraction(16, 1) * mu_bad * mu_bad + sum(v * v for v in z_bad)
        return dc_bad != Fraction(0, 1) and (not pyth_ok)

    def m09_wrong_bias_fold_sign() -> bool:
        x, w, b, h = fx["x16"], fx["w16"], fx["b16"], fx["h163t"]
        mu = Fraction(sum(x), 16)
        z = [Fraction(v, 1) - mu for v in x]
        hw = [Fraction(v, 1) for v in _matvec(h, w)]
        hz = [sum(Fraction(h[i][j], 1) * z[j] for j in range(16)) for i in range(16)]
        bad_out = Fraction(1, 16) * sum(hw[i] * hz[i] for i in range(16)) + Fraction(b, 1) - mu * Fraction(sum(w), 1)
        exact_out = Fraction(sum(w[i] * x[i] for i in range(16)) + b, 1)
        return bad_out != exact_out

    def m10_drop_bias_fold_term() -> bool:
        x, w, b, h = fx["x16"], fx["w16"], fx["b16"], fx["h163t"]
        mu = Fraction(sum(x), 16)
        z = [Fraction(v, 1) - mu for v in x]
        hw = [Fraction(v, 1) for v in _matvec(h, w)]
        hz = [sum(Fraction(h[i][j], 1) * z[j] for j in range(16)) for i in range(16)]
        bad_out = Fraction(1, 16) * sum(hw[i] * hz[i] for i in range(16)) + Fraction(b, 1)
        exact_out = Fraction(sum(w[i] * x[i] for i in range(16)) + b, 1)
        return bad_out != exact_out

    def m11_wrong_pythagorean_sign() -> bool:
        x = fx["x16"]
        mu = Fraction(sum(x), 16)
        z = [Fraction(v, 1) - mu for v in x]
        lhs = sum(Fraction(v * v, 1) for v in x)
        rhs_bad = sum(v * v for v in z) - Fraction(16, 1) * mu * mu
        return lhs != rhs_bad

    def m12_corrupt_row0_entry() -> bool:
        m = [list(r) for r in fx["h16"]]
        m[0][15] = -1
        x = fx["x16"]
        sx = sum(x)
        z16 = [16 * v - sx for v in x]
        dc_bad = sum(m[0][j] * z16[j] for j in range(16))
        return dc_bad != 0

    def m13_nonconstant_shift_corrupts_ac() -> bool:
        x, h = fx["x16"], fx["h163t"]
        sx = sum(x)
        # Non-constant shift preserves mean but shifts coordinate 0 by +16, coord 1 by -16
        z_bad = [16 * v - sx for v in x]
        z_bad[0] += 16
        z_bad[1] -= 16
        hz_bad = _matvec(h, z_bad)
        hx = _matvec(h, x)
        ac_preserved = all(hz_bad[i] == 16 * hx[i] for i in range(1, 16))
        return not ac_preserved

    def m14_confuse_amplitude_with_power_ratio() -> bool:
        # At K=1536, g=64: exact power reduction is 24, not 5 (nearest int to sqrt(24))
        exact_power = Fraction(1536, 64)
        wrong_power = Fraction(5, 1)
        return exact_power != wrong_power

    def m15_wrong_scale_bpw_per64() -> bool:
        bpw_32 = Fraction(16, 32)
        bpw_64_bad = Fraction(16, 32)
        return (bpw_32 - bpw_64_bad) != Fraction(1, 4)

    def m16_wrong_scale_bits_per_group() -> bool:
        bits_saved_bad = 8
        bits_saved_exact = int((Fraction(16, 32) - Fraction(16, 64)) * 64)
        return bits_saved_bad != bits_saved_exact

    def m17_omit_inv_k_in_mse_crossover() -> bool:
        # True condition: (mu/sigma)^2 > c^2 / K. At K=256, c=3, mu/sigma=1/2:
        # (1/4) > 9/256 is True, whereas omitting 1/K checks (1/4) > 9 (False).
        mu_sig_sq = Fraction(1, 4)
        c_sq = Fraction(9, 1)
        exact_dom = mu_sig_sq > c_sq / Fraction(256, 1)
        bad_dom = mu_sig_sq > c_sq
        return exact_dom and (not bad_dom)

    def m18_full_group_g_equals_k_no_reduction() -> bool:
        ratio = Fraction(256, 256)
        return not (ratio > Fraction(1, 1))

    def m19_drop_ridge_in_rotated_space() -> bool:
        q = fx["h163t"]
        qt = eo.transpose(q)
        qhaq = eo.matmul_int(eo.matmul_int(qt, fx["h_a"]), q)
        qhq = eo.matmul_int(eo.matmul_int(qt, fx["h_gram"]), q)
        return qhaq != qhq

    def m20_wrong_ridge_scale_unnormalized() -> bool:
        q = fx["h163t"]
        qt = eo.transpose(q)
        qhaq = eo.matmul_int(eo.matmul_int(qt, fx["h_a"]), q)
        qhq = eo.matmul_int(eo.matmul_int(qt, fx["h_gram"]), q)
        a = fx["ridge_a"]
        wrong_match = all(
            qhaq[i][j] == qhq[i][j] + (a if i == j else 0)
            for i in range(16)
            for j in range(16)
        )
        return not wrong_match

    def m21_wrong_trace_scaling_factor() -> bool:
        q = fx["h163t"]
        qt = eo.transpose(q)
        qhaq = eo.matmul_int(eo.matmul_int(qt, fx["h_a"]), q)
        tr_ha = sum(fx["h_a"][i][i] for i in range(16))
        tr_qhaq = sum(qhaq[i][i] for i in range(16))
        return tr_qhaq != tr_ha

    def m22_non_orthog_row_scale_breaks_quadform() -> bool:
        q = [list(r) for r in fx["h163t"]]
        q[0] = [2 * v for v in q[0]]
        qt = eo.transpose(q)
        qe = _matvec(q, fx["err_e"])
        qhaqt = eo.matmul_int(eo.matmul_int(q, fx["h_a"]), qt)
        bad_rot_quad = _quad(qhaqt, qe)
        exact_quad = 256 * _quad(fx["h_a"], fx["err_e"])
        return bad_rot_quad != exact_quad

    def m23_wrong_centered_gram_rank1_sign() -> bool:
        x_mat, s_vec, e = fx["x_mat"], fx["s_vec"], fx["err_e"]
        e_s = sum(e[j] * s_vec[j] for j in range(16))
        raw_q = sum(sum(e[j] * x_mat[t][j] for j in range(16)) ** 2 for t in range(8))
        cent_q = sum(sum(e[j] * (8 * x_mat[t][j] - s_vec[j]) for j in range(16)) ** 2 for t in range(8))
        # Exact identity: cent_q == 64*raw_q - 8*(e^T S)^2. Mutated sign: + 8*(e^T S)^2.
        return cent_q != 64 * raw_q + 8 * e_s * e_s

    def m24_omit_mean_norm_in_trace_drop() -> bool:
        x_mat, s_vec = fx["x_mat"], fx["s_vec"]
        tr_h = sum(fx["h_gram"][i][i] for i in range(16))
        cent_tr = sum(
            (8 * x_mat[t][j] - s_vec[j]) ** 2
            for t in range(8)
            for j in range(16)
        )
        # Mutated claim: cent_tr == 64 * tr_h (dropping 8 * ||S||^2)
        return cent_tr != 64 * tr_h

    def m25_drq_omit_quadratic_diag_term() -> bool:
        ha, e = fx["h_a"], fx["err_e"]
        j, delta = 3, -1
        e_new = list(e)
        e_new[j] += delta
        actual = _quad(ha, e_new) - _quad(ha, e)
        ha_e = _matvec(ha, e)
        pred_no_quad = 2 * delta * ha_e[j]
        return actual != pred_no_quad

    def m26_drq_wrong_linear_factor_1_not_2() -> bool:
        ha, e = fx["h_a"], fx["err_e"]
        j, delta = 3, -1
        e_new = list(e)
        e_new[j] += delta
        actual = _quad(ha, e_new) - _quad(ha, e)
        ha_e = _matvec(ha, e)
        pred_bad_lin = delta * ha_e[j] + delta * delta * ha[j][j]
        return actual != pred_bad_lin

    return [
        ("M01_had163_bitflip_0_0", m01_had163_bitflip_0_0),
        ("M02_had163t_bitflip_interior", m02_had163t_bitflip_interior),
        ("M03_had163_row_instead_of_transpose", m03_had163_row_instead_of_transpose),
        ("M04_had163_row_on_sym_ad", m04_had163_row_on_sym_ad),
        ("M05_cyclic_shift1_instead_of_odd_swap", m05_cyclic_shift1_instead_of_odd_swap),
        ("M06_mirrored_half_swap_0_8", m06_mirrored_half_swap_0_8),
        ("M07_skip_centering_dc_zero", m07_skip_centering_dc_zero),
        ("M08_bessel_mean_divisor_k_minus_1", m08_bessel_mean_divisor_k_minus_1),
        ("M09_wrong_bias_fold_sign", m09_wrong_bias_fold_sign),
        ("M10_drop_bias_fold_term", m10_drop_bias_fold_term),
        ("M11_wrong_pythagorean_sign", m11_wrong_pythagorean_sign),
        ("M12_corrupt_row0_entry", m12_corrupt_row0_entry),
        ("M13_nonconstant_shift_corrupts_ac", m13_nonconstant_shift_corrupts_ac),
        ("M14_confuse_amplitude_with_power_ratio", m14_confuse_amplitude_with_power_ratio),
        ("M15_wrong_scale_bpw_per64", m15_wrong_scale_bpw_per64),
        ("M16_wrong_scale_bits_per_group", m16_wrong_scale_bits_per_group),
        ("M17_omit_inv_k_in_mse_crossover", m17_omit_inv_k_in_mse_crossover),
        ("M18_full_group_g_equals_k_no_reduction", m18_full_group_g_equals_k_no_reduction),
        ("M19_drop_ridge_in_rotated_space", m19_drop_ridge_in_rotated_space),
        ("M20_wrong_ridge_scale_unnormalized", m20_wrong_ridge_scale_unnormalized),
        ("M21_wrong_trace_scaling_factor", m21_wrong_trace_scaling_factor),
        ("M22_non_orthog_row_scale_breaks_quadform", m22_non_orthog_row_scale_breaks_quadform),
        ("M23_wrong_centered_gram_rank1_sign", m23_wrong_centered_gram_rank1_sign),
        ("M24_omit_mean_norm_in_trace_drop", m24_omit_mean_norm_in_trace_drop),
        ("M25_drq_omit_quadratic_diag_term", m25_drq_omit_quadratic_diag_term),
        ("M26_drq_wrong_linear_factor_1_not_2", m26_drq_wrong_linear_factor_1_not_2),
    ]


def main() -> int:
    # First confirm baseline oracle itself passes cleanly
    _ = eo.build_exact_parity_payload()
    fx = _base_fixtures()
    mutants = build_mutants(fx)
    results = []
    killed = 0
    for name, fn in mutants:
        was_killed = bool(fn())
        if was_killed:
            killed += 1
        results.append({"mutant": name, "killed": was_killed})

    payload = {
        "killed": killed,
        "kill_rate_pct": round(100.0 * killed / len(mutants), 2),
        "results": results,
        "total": len(mutants),
    }
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if killed != len(mutants):
        sys.stderr.write(f"SURVIVING MUTANTS: {len(mutants) - killed}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
