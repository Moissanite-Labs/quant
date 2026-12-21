#!/usr/bin/env python3
"""Exact verifier for quantized Birkhoff mixing x Schur-Cohn stability braid.

All trust-path arithmetic uses int and fractions.Fraction.  The only use of
binary64 floating point is the isolated binary64 failure witness at the end
of the computation, which demonstrates (rather than certifies) how a float
check misclassifies boundary cases.  Every internal invariant is enforced
with an explicit raise.
"""

import json
import struct
import sys
from fractions import Fraction
from pathlib import Path

DEN35 = 1 << 35
DEN36 = 1 << 36
DELTA24 = Fraction(1, 1 << 24)
SHRINK23 = Fraction(1, 1 << 23)
GAIN_LIMIT = Fraction(53, 50)
REPAIRED_LIMIT = Fraction(1001, 1000)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def frac_str(value):
    return str(Fraction(value))


def mat_from_ints(rows, denominator):
    return [[Fraction(v, denominator) for v in row] for row in rows]


def transpose(mat):
    n = len(mat)
    return [[mat[j][i] for j in range(n)] for i in range(n)]


def symmetrize(mat):
    n = len(mat)
    return [[(mat[i][j] + mat[j][i]) / 2 for j in range(n)] for i in range(n)]


def mat_vec(mat, vec):
    n = len(mat)
    return [sum(mat[i][j] * vec[j] for j in range(n)) for i in range(n)]


def mat_pow_vec(mat, vec, passes):
    out = list(vec)
    for _ in range(passes):
        out = mat_vec(mat, out)
    return out


def norm_sq(vec):
    total = Fraction(0)
    for x in vec:
        total += x * x
    return total


def is_symmetric(mat):
    n = len(mat)
    for i in range(n):
        for j in range(n):
            if mat[i][j] != mat[j][i]:
                return False
    return True


def charpoly(mat):
    """Monic characteristic polynomial (ascending coeffs) via Faddeev-LeVerrier."""
    n = len(mat)
    coeffs = [Fraction(0)] * (n + 1)
    coeffs[n] = Fraction(1)
    m_mat = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for k in range(1, n + 1):
        shifted = [[m_mat[i][j] for j in range(n)] for i in range(n)]
        c_prev = coeffs[n - k + 1]
        for i in range(n):
            shifted[i][i] += c_prev
        new_m = [[Fraction(0) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                total = Fraction(0)
                for t in range(n):
                    total += mat[i][t] * shifted[t][j]
                new_m[i][j] = total
        trace = Fraction(0)
        for i in range(n):
            trace += new_m[i][i]
        coeffs[n - k] = -trace / Fraction(k)
        m_mat = new_m
    return coeffs


def trim_poly(poly):
    out = list(poly)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    require(len(out) >= 1 and out[-1] != 0, "zero polynomial")
    return out


def schur_stable(poly):
    """Exact Schur-Cohn recursion. Returns (strictly_stable, first_margin_sign).

    first_margin_sign is the sign of |a_n| - |a_0| at the first recursion
    level (1 positive, 0 boundary, -1 negative).
    """
    p = trim_poly([Fraction(c) for c in poly])
    n = len(p) - 1
    if n == 0:
        return True, 1
    a0 = p[0]
    an = p[n]
    margin = abs(an) - abs(a0)
    sign = 0
    if margin > 0:
        sign = 1
    elif margin < 0:
        sign = -1
    if abs(a0) >= abs(an):
        return False, sign
    if n == 1:
        return True, sign
    reduced = [an * p[k + 1] - a0 * p[n - 1 - k] for k in range(n)]
    stable, _ = schur_stable(reduced)
    return stable, sign


def dilated_stable(poly, radius):
    """True iff every root of poly lies strictly inside the disc of given radius."""
    p = [Fraction(c) for c in poly]
    scaled = []
    power = Fraction(1)
    for c in p:
        scaled.append(c * power)
        power *= radius
    stable, _ = schur_stable(scaled)
    return stable


def gershgorin_bound(mat):
    n = len(mat)
    bound = Fraction(0)
    for i in range(n):
        row_total = Fraction(0)
        for j in range(n):
            row_total += abs(mat[i][j])
        if row_total > bound:
            bound = row_total
    return bound


def row_sums(mat):
    return [sum(row) for row in mat]


def col_sums(mat):
    n = len(mat)
    return [sum(mat[i][j] for i in range(n)) for j in range(n)]


def repair(mat):
    """Symmetrize exactly, then contract by (1 - 2^-23) / R, R = Gershgorin bound."""
    sym = symmetrize(mat)
    bound = gershgorin_bound(sym)
    require(bound > 0, "repair bound must be positive")
    alpha = (Fraction(1) - SHRINK23) / bound
    repaired = [[alpha * sym[i][j] for j in range(len(sym))] for i in range(len(sym))]
    return sym, bound, alpha, repaired


def ones_eigenvalue_ratio_sq(mat, passes):
    """Exact ||M^passes * 1||^2 / ||1||^2 for the ones vector."""
    n = len(mat)
    vec = mat_pow_vec(mat, [Fraction(1)] * n, passes)
    return norm_sq(vec) / Fraction(n)


def build_cases():
    """Witness battery. Each entry: id, kind, H ints, H den, Hq ints, Hq den.

    kind 0: row-sum spectral radius (nonnegative, ones eigenvector,
            Gershgorin-tight). kind 1: non-normal triangular. kind 2: identity.
    """
    s32 = 1 << 30
    a3 = (1 << 33) + 1
    b3 = (1 << 34) - 2
    u4 = (1 << 33) + 1
    v4 = (1 << 33) - 1
    nn_diag = DEN35 - (1 << 12)
    nn_off = DEN35 // 2
    return [
        ("W2C", 0,
         [[17, 15], [15, 17]], 32,
         [[9 * (1 << 31), 8 * (1 << 31)], [8 * (1 << 31), 9 * (1 << 31)]], DEN35),
        ("W3C", 0,
         [[11, 11, 10], [10, 11, 11], [11, 10, 11]], 32,
         [[12 * s32, 12 * s32, 10 * s32],
          [10 * s32, 12 * s32, 12 * s32],
          [12 * s32, 10 * s32, 12 * s32]], DEN35),
        ("W4C", 0,
         [[11, 11, 5, 5], [5, 11, 11, 5], [5, 5, 11, 11], [11, 5, 5, 11]], 32,
         [[12 * s32, 12 * s32, 6 * s32, 6 * s32],
          [6 * s32, 12 * s32, 12 * s32, 6 * s32],
          [6 * s32, 6 * s32, 12 * s32, 12 * s32],
          [12 * s32, 6 * s32, 6 * s32, 12 * s32]], DEN35),
        ("B2", 0,
         [[(1 << 34) + 1, (1 << 34) - 1], [(1 << 34) - 1, (1 << 34) + 1]], DEN35,
         [[(1 << 34) + 2, 1 << 34], [1 << 34, (1 << 34) + 2]], DEN35),
        ("B2K1", 0,
         [[(1 << 35) + 1, (1 << 35) - 1], [(1 << 35) - 1, (1 << 35) + 1]], DEN36,
         [[(1 << 35) + 2, 1 << 35], [1 << 35, (1 << 35) + 2]], DEN36),
        ("B3", 0,
         [[a3, a3, b3], [b3, a3, a3], [a3, b3, a3]], DEN35,
         [[a3 + 1, a3 + 1, b3], [b3, a3 + 1, a3 + 1], [a3 + 1, b3, a3 + 1]], DEN35),
        ("B4", 0,
         [[u4, u4, v4, v4], [v4, u4, u4, v4], [v4, v4, u4, u4], [u4, v4, v4, u4]], DEN35,
         [[u4 + 1, u4 + 1, v4 + 1, v4 + 1],
          [v4 + 1, u4 + 1, u4 + 1, v4 + 1],
          [v4 + 1, v4 + 1, u4 + 1, u4 + 1],
          [u4 + 1, v4 + 1, v4 + 1, u4 + 1]], DEN35),
        ("NN2", 1,
         [[nn_diag, nn_off], [0, nn_diag]], DEN35,
         [[nn_diag, nn_off], [0, nn_diag]], DEN35),
        ("I2", 2,
         [[DEN35, 0], [0, DEN35]], DEN35,
         [[DEN35, 0], [0, DEN35]], DEN35),
    ]


def spectral_radius_frac(case_id, kind, hq):
    """Exact spectral radius for the constructed families.

    kind 0: ones eigenvector gives the row sum; Gershgorin discs of a
    nonnegative row-constant matrix are contained in the closed disc of
    that radius, so the row sum is the exact spectral radius.
    kind 1: triangular, eigenvalues are the diagonal entries.
    kind 2: identity, spectral radius 1.
    """
    if kind == 1:
        return abs(hq[0][0])
    rows = row_sums(hq)
    require(all(r == rows[0] for r in rows), case_id + ": rowsums must be constant")
    require(all(hq[i][j] >= 0 for i in range(len(hq)) for j in range(len(hq))),
            case_id + ": kind0 matrix must be nonnegative")
    return rows[0]


def evaluate_case(case):
    case_id, kind, h_ints, h_den, hq_ints, hq_den = case
    n = len(hq_ints)
    h_mat = mat_from_ints(h_ints, h_den)
    hq = mat_from_ints(hq_ints, hq_den)
    doubly = False
    if kind == 0:
        doubly = all(s == 1 for s in row_sums(h_mat)) and all(s == 1 for s in col_sums(h_mat))
        require(doubly, case_id + ": unquantized matrix must be doubly stochastic")
        require(gershgorin_bound(h_mat) <= 1, case_id + ": unquantized Gershgorin bound")
    rho = spectral_radius_frac(case_id, kind, hq)
    excess_frac = rho - 1
    excess_scaled = excess_frac * DEN35
    require(excess_scaled.denominator == 1, case_id + ": excess must be integral over DEN35")
    excess_num = excess_scaled.numerator
    poly_hq = charpoly(hq)
    schur_hq, margin = schur_stable(poly_hq)
    require(schur_hq == (rho < 1), case_id + ": Schur verdict vs exact radius")
    require(dilated_stable(poly_hq, Fraction(1) - DELTA24) == (rho < Fraction(1) - DELTA24),
            case_id + ": dilated24 verdict vs exact radius")
    if kind == 1:
        vec8 = mat_pow_vec(hq, [Fraction(0), Fraction(1)], 8)
        gain_sq = norm_sq(vec8)
        gain_gt = gain_sq > GAIN_LIMIT * GAIN_LIMIT
    else:
        gain_sq = ones_eigenvalue_ratio_sq(hq, 8)
        gain_gt = gain_sq > GAIN_LIMIT * GAIN_LIMIT
    sym, bound, alpha, repaired = repair(hq)
    poly_rep = charpoly(repaired)
    rep_diluted, _ = schur_stable(
        [c * (Fraction(1) - DELTA24) ** k for k, c in enumerate(poly_rep)])
    require(rep_diluted, case_id + ": repaired dilated Schur must pass")
    rep_stable, _ = schur_stable(poly_rep)
    require(rep_stable, case_id + ": repaired Schur must pass")
    rep_gain_sq = ones_eigenvalue_ratio_sq(repaired, 8)
    rep_gain_lt = rep_gain_sq < REPAIRED_LIMIT * REPAIRED_LIMIT
    require(rep_gain_lt, case_id + ": repaired ones-ratio gain must be below limit")
    require(alpha * bound == Fraction(1) - SHRINK23, case_id + ": contraction identity")
    truth = {
        "id": case_id,
        "kind": kind,
        "n": n,
        "denominator_exp": 35 if hq_den == DEN35 else 36,
        "excess_num": excess_num,
        "schur_stable": schur_hq,
        "margin_sign": margin,
        "gain_gt_106": gain_gt,
        "symmetric": is_symmetric(hq),
        "repaired_dilated_stable": rep_diluted,
        "repaired_gain_lt_1001": rep_gain_lt,
    }
    record = {
        "id": case_id,
        "kind": kind,
        "n": n,
        "h_denominator": str(h_den),
        "hq_denominator": str(hq_den),
        "h_doubly_stochastic": doubly if kind == 0 else None,
        "rho_hq": frac_str(rho),
        "excess_num_over_2pow35": excess_num,
        "charpoly_hq": [frac_str(c) for c in poly_hq],
        "schur_stable_hq": schur_hq,
        "schur_first_margin_sign": margin,
        "gain8_sq_witness": frac_str(gain_sq),
        "gain8_gt_53_50": gain_gt,
        "symmetric_hq": is_symmetric(hq),
        "repair_gershgorin_bound": frac_str(bound),
        "repair_alpha": frac_str(alpha),
        "repair_schur_stable": rep_stable,
        "repair_dilated24_stable": rep_diluted,
        "repair_ones_gain8_sq": frac_str(rep_gain_sq),
        "repair_gain_lt_1001_1000": rep_gain_lt,
        "sym_unscaled_schur_stable": schur_stable(charpoly(sym))[0],
        "sym_unscaled_rho_lower_ones": frac_str(
            ones_eigenvalue_ratio_sq(sym, 1)) if kind != 1 else None,
    }
    return truth, record


def verify_claim(claim, truth):
    if claim["id"] != truth["id"]:
        return False
    if claim["excess_num"] != truth["excess_num"]:
        return False
    if claim["schur_stable"] != truth["schur_stable"]:
        return False
    if claim["margin_sign"] != truth["margin_sign"]:
        return False
    if claim["gain_gt_106"] != truth["gain_gt_106"]:
        return False
    if claim["symmetric"] != truth["symmetric"]:
        return False
    if claim["repaired_dilated_stable"] != truth["repaired_dilated_stable"]:
        return False
    if claim["repaired_gain_lt_1001"] != truth["repaired_gain_lt_1001"]:
        return False
    if claim["denominator_exp"] != truth["denominator_exp"]:
        return False
    if claim["denominator_exp"] > 36 or claim["denominator_exp"] < 0:
        return False
    if abs(claim["excess_num"]) >= (1 << 62):
        return False
    return True


def tamper_mutants(truths):
    mutants = []
    for truth in truths:
        variants = []
        v = dict(truth); v["excess_num"] = truth["excess_num"] + 1; variants.append(v)
        v = dict(truth); v["excess_num"] = truth["excess_num"] - 1; variants.append(v)
        v = dict(truth)
        v["excess_num"] = -truth["excess_num"] if truth["excess_num"] != 0 else 1
        variants.append(v)
        v = dict(truth); v["schur_stable"] = not truth["schur_stable"]; variants.append(v)
        v = dict(truth); v["gain_gt_106"] = not truth["gain_gt_106"]; variants.append(v)
        v = dict(truth); v["symmetric"] = not truth["symmetric"]; variants.append(v)
        v = dict(truth)
        v["repaired_dilated_stable"] = not truth["repaired_dilated_stable"]
        variants.append(v)
        v = dict(truth)
        v["repaired_gain_lt_1001"] = not truth["repaired_gain_lt_1001"]
        variants.append(v)
        v = dict(truth)
        v["margin_sign"] = -truth["margin_sign"] if truth["margin_sign"] != 0 else 1
        variants.append(v)
        v = dict(truth); v["denominator_exp"] = 63; variants.append(v)
        for idx, variant in enumerate(variants):
            mutants.append((truth["id"] + "-M" + str(idx), variant, truth))
    return mutants


def binary64_witness():
    """Isolated binary64 demonstration. This is the only float code path.

    Case 1: the exact root 1 + 2^-53 rounds to exactly 1.0 in binary64
    (ties-to-even at the spacing above 1), so a float Jury evaluation sees
    the boundary value 0 where the exact value is negative.
    Case 2: the exact product (1 + 2^-35)(1 - 2^-35) = 1 - 2^-70 rounds
    to 1.0 in binary64, so the float constant term collapses and the float
    Jury sum is 0 where the exact value is -2^-70.
    """
    root1_exact = Fraction(1) + Fraction(1, 1 << 53)
    half = Fraction(1, 2)
    poly1 = [root1_exact * half, -(root1_exact + half), Fraction(1)]
    exact_stable1, _ = schur_stable(poly1)
    f_root1 = 1.0 + 2.0 ** -53
    f_f1_case1 = 1.0 - (f_root1 + 0.5) + f_root1 * 0.5
    misclassify1 = (not exact_stable1) and f_f1_case1 == 0.0 and f_root1 == 1.0

    hi_exact = Fraction(1) + Fraction(1, 1 << 35)
    lo_exact = Fraction(1) - Fraction(1, 1 << 35)
    poly2 = [hi_exact * lo_exact, -(hi_exact + lo_exact), Fraction(1)]
    exact_f1_case2 = poly2[0] + poly2[1] + poly2[2]
    exact_stable2, _ = schur_stable(poly2)
    f_hi = 1.0 + 2.0 ** -35
    f_lo = 1.0 - 2.0 ** -35
    f_prod = f_hi * f_lo
    f_f1_case2 = 1.0 - (f_hi + f_lo) + f_prod
    misclassify2 = (not exact_stable2) and f_f1_case2 == 0.0 and f_prod == 1.0
    require(exact_f1_case2 == -(Fraction(1, 1 << 70)), "binary64 case2 exact F(1)")
    return {
        "case1_exact_root": frac_str(root1_exact),
        "case1_exact_schur_stable": exact_stable1,
        "case1_float_root_bits": struct.pack(">d", f_root1).hex(),
        "case1_float_root_is_one": f_root1 == 1.0,
        "case1_float_F1_bits": struct.pack(">d", f_f1_case1).hex(),
        "case1_misclassifies": misclassify1,
        "case2_exact_F1": frac_str(exact_f1_case2),
        "case2_exact_schur_stable": exact_stable2,
        "case2_float_product_is_one": f_prod == 1.0,
        "case2_float_F1_bits": struct.pack(">d", f_f1_case2).hex(),
        "case2_misclassifies": misclassify2,
    }


def bool_int(value):
    return 1 if value else 0


def main():
    cases = build_cases()
    truths = []
    records = []
    for case in cases:
        truth, record = evaluate_case(case)
        truths.append(truth)
        records.append(record)
    mutants = tamper_mutants(truths)
    killed = 0
    for _mutant_id, variant, truth in mutants:
        if not verify_claim(variant, truth):
            killed += 1
    require(killed == len(mutants), "mutant kill gate")
    require(len(mutants) >= 64, "mutant count gate")
    for truth in truths:
        require(verify_claim(dict(truth), truth), "valid claim must verify: " + truth["id"])
    b64 = binary64_witness()
    require(b64["case1_misclassifies"], "binary64 case1 witness")
    require(b64["case2_misclassifies"], "binary64 case2 witness")
    coarse = [r for r in records if r["id"] in ("W2C", "W3C", "W4C")]
    require(all(r["gain8_gt_53_50"] for r in coarse), "coarse INT4 gain gate")
    require(all(r["schur_stable_hq"] is False for r in coarse), "coarse INT4 instability gate")
    nn_record = [r for r in records if r["id"] == "NN2"][0]
    require(nn_record["schur_stable_hq"] is True, "non-normal Schur stability")
    require(nn_record["gain8_gt_53_50"] is True, "non-normal transient gain")
    require(nn_record["sym_unscaled_schur_stable"] is False,
            "non-normal symmetrized unscaled must be unstable")
    certificate = {
        "denominator_2pow35": str(DEN35),
        "repair_delta": frac_str(DELTA24),
        "repair_shrink": frac_str(SHRINK23),
        "cases": records,
        "binary64_witness": b64,
        "mutants": {
            "total": len(mutants),
            "killed": killed,
            "false_accepts": len(mutants) - killed,
        },
        "summary": {
            "case_count": len(records),
            "all_repaired_dilated24_stable": all(r["repair_dilated24_stable"] for r in records),
            "all_repaired_gain_lt_1001_1000": all(r["repair_gain_lt_1001_1000"] for r in records),
        },
    }
    out_path = Path(__file__).resolve().parent.parent / "certificate.json"
    text = json.dumps(certificate, sort_keys=True, indent=2) + "\n"
    out_path.write_text(text, encoding="utf-8")
    for truth in truths:
        print("CASE " + truth["id"]
              + " EXCESS " + str(truth["excess_num"])
              + " SCHUR " + str(bool_int(truth["schur_stable"]))
              + " GAIN106 " + str(bool_int(truth["gain_gt_106"]))
              + " SYM " + str(bool_int(truth["symmetric"]))
              + " REPDIL " + str(bool_int(truth["repaired_dilated_stable"]))
              + " REPG1001 " + str(bool_int(truth["repaired_gain_lt_1001"]))
              + " MARGIN " + str(truth["margin_sign"]))
    print("B64 MISCLASSIFY1 " + str(bool_int(b64["case1_misclassifies"]))
          + " MISCLASSIFY2 " + str(bool_int(b64["case2_misclassifies"])))
    print("MUTANTS TOTAL " + str(len(mutants)) + " KILLED " + str(killed)
          + " FALSE_ACCEPTS " + str(len(mutants) - killed))
    return 0


if __name__ == "__main__":
    sys.exit(main())


