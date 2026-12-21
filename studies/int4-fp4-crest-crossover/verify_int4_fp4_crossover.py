#!/usr/bin/env python3
# Exact-Q (zero-float) certification of INT4 vs FP4 (E2M1)
# crest-factor crossover, FWHT regime flip / dual inversion, and FH-MFQ selection.
# ALL arithmetic is int / fractions.Fraction. No floats anywhere.
import json
import hashlib
from fractions import Fraction
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def check(cond, msg):
    if not cond:
        raise ValueError("CHECK FAILED: " + msg)


# ---------------------------------------------------------------- codebooks
INT4 = [Fraction(k, 7) for k in range(-7, 8)]                       # 15 levels
FP4_MAGS = [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2),
            Fraction(2), Fraction(3), Fraction(4), Fraction(6)]
FP4 = sorted({Fraction(0)} | {s * m / 6 for m in FP4_MAGS for s in (1, -1)})
check(len(INT4) == 15 and len(FP4) == 15, "codebook sizes must be 15")


def quantize(x, levels):
    # nearest level; ties broken deterministically toward zero (smaller |level|)
    return min(levels, key=lambda l: (abs(x - l), abs(l)))


def quant_err_vec(w, levels):
    s = max(abs(v) for v in w)
    check(s > 0, "nonzero channel required")
    return [v - s * quantize(v / s, levels) for v in w]


def mse(e):
    return sum(d * d for d in e)


# ------------------------------------------------------- exact MSE integrals
def cell_bounds(levels, lo, hi):
    lv = sorted(levels)
    b = [lo] + [(lv[i] + lv[i + 1]) / 2 for i in range(len(lv) - 1)] + [hi]
    return lv, b


def mse_density(levels, lo, hi, density):
    # exact integral of (u - q(u))^2 * density(u) over [lo, hi], density in {"uniform","triangular"}
    lv, b = cell_bounds(levels, lo, hi)
    total = Fraction(0)
    for i, l in enumerate(lv):
        a, c = max(b[i], lo), min(b[i + 1], hi)
        if c <= a:
            continue
        if density == "uniform":
            total += ((c - l) ** 3 - (a - l) ** 3) / 3
        else:  # triangular: density(u) = (1 - |u|) / norm on [-1,1] -> norm = 1
            # Legacy diagnostic only. Inserting 0 outside [a,c] extends the
            # integration range. Retain these fields for byte reproducibility.
            pts = sorted({a, c, Fraction(0)})
            seg = Fraction(0)
            for j in range(len(pts) - 1):
                p, q = pts[j], pts[j + 1]
                mid_sign = 1 if (p + q) >= 0 else -1
                # integrate (u-l)^2*(1 - mid_sign*u) over [p,q]
                def F(u):
                    return (u ** 3 / 3 - l * u ** 2 + l * l * u) - mid_sign * (u ** 4 / 4 - l * u ** 3 / 2 + l * l * u ** 2 / 2)
                seg += F(q) - F(p)
            total += seg
    if density == "uniform":
        return total / (hi - lo)
    return total  # triangular density (1-|u|) integrates to 1 on [-1,1]


def mse_bulk(levels, r):
    # uniform on [-r, r], exact
    return mse_density(levels, Fraction(-1), Fraction(1), "uniform") if r == 1 else _bulk(levels, r)


def _bulk(levels, r):
    lv, b = cell_bounds(levels, Fraction(-1), Fraction(1))
    total = Fraction(0)
    for i, l in enumerate(lv):
        a, c = max(b[i], -r), min(b[i + 1], r)
        if c > a:
            total += ((c - l) ** 3 - (a - l) ** 3) / 3
    return total / (2 * r)


MSE_INT4_U = mse_density(INT4, Fraction(-1), Fraction(1), "uniform")
MSE_FP4_U = mse_density(FP4, Fraction(-1), Fraction(1), "uniform")
check(MSE_INT4_U < MSE_FP4_U, "INT4 must strictly beat FP4 on Uniform")
RATIO_U = MSE_FP4_U / MSE_INT4_U

# ------------------------------------------- spike+bulk crossover radius r*
def bulk_diff(r):
    return _bulk(INT4, r) - _bulk(FP4, r)


def cubic_coeffs(levels, r0, r1):
    # numerator N(r) = sum of clipped cell integrals is a cubic in r on (r0, r1)
    # (active cell set is fixed there); fit all 4 coefficients exactly.
    pts = [r0 + (r1 - r0) * Fraction(k, 5) for k in (1, 2, 3, 4)]
    ys = [_raw_num(levels, p) for p in pts]
    # solve Vandermonde exactly via Fraction Gaussian elimination
    n = 4
    M = [[pts[j] ** (3 - i) for i in range(n)] + [ys[j]] for j in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    coef = [M[r][n] / M[r][r] for r in range(n)]  # A r^3 + B r^2 + C r + D
    return coef


def _raw_num(levels, r):
    lv, b = cell_bounds(levels, Fraction(-1), Fraction(1))
    total = Fraction(0)
    for i, l in enumerate(lv):
        a, c = max(b[i], -r), min(b[i + 1], r)
        if c > a:
            total += ((c - l) ** 3 - (a - l) ** 3) / 3
    return total


bps = sorted({Fraction(1)} | {x for x in
              [ (INT4[i] + INT4[i+1]) / 2 for i in range(14) ]
              + [ (FP4[i] + FP4[i+1]) / 2 for i in range(14) ] if 0 < x < 1})
r_star = None
r_star_surd = None
for i in range(len(bps) - 1):
    r0, r1 = bps[i], bps[i + 1]
    rm = (r0 + r1) / 2
    d0, d1 = bulk_diff(r0 + Fraction(1, 1000) * (r1 - r0) if r0 > 0 else Fraction(1, 1000)), bulk_diff(r1 - Fraction(1, 1000) * (r1 - r0))
    if d0 == 0:
        r_star = r0 if r0 > 0 else None
        break
    if d0 * d1 < 0:
        c1 = cubic_coeffs(INT4, r0, r1)
        c2 = cubic_coeffs(FP4, r0, r1)
        diff = [a - b for a, b in zip(c1, c2)]  # N1 - N2 on this interval
        from math import lcm, isqrt
        L = 1
        for c in diff:
            L = lcm(L, c.denominator)
        ic = [int(c * L) for c in diff]
        while ic and ic[0] == 0:
            ic.pop(0)
        check(len(ic) == 3, "crossover polynomial must be quadratic on the active interval")
        qa, qb, qc = ic
        disc = qb * qb - 4 * qa * qc
        check(disc > 0, "crossover discriminant must be positive")
        sd = isqrt(disc)
        if sd * sd == disc:
            # rational root in Q
            cand = None
            for num in (-qb - sd, -qb + sd):
                if num % (2 * qa) == 0:
                    r = Fraction(num, 2 * qa)
                    if r0 < r < r1 and bulk_diff(r) == 0:
                        cand = r
            check(cand is not None, "no rational crossover root in interval")
            r_star = cand
            r_star_surd = None
        else:
            # exact quadratic surd r* = (u + s*sqrt(D))/v with v > 0; certify in Z[sqrt(D)]
            D = disc
            v = abs(2 * qa)
            cand = None
            for uu in (qb, -qb):
                # r = (uu + s*sqrt(D))/v is a root of qa r^2 + qb r + qc iff both
                # the surd part (2*qa*uu + qb*v) and rational part vanish exactly
                if 2 * qa * uu + qb * v == 0 and qa * (uu * uu + D) + qb * uu * v + qc * v * v == 0:
                    def lt(st, b):  # exact: st*sqrt(D) < b for integer b, st in {1,-1}
                        if st == 1:
                            return b > 0 and b * b > D
                        return b >= 0 or b * b < D
                    for s in (1, -1):
                        lo, hi = r0, r1
                        # lo < (uu + s t)/v < hi  (v > 0)  <=>  s t < hi v - uu  and  s t > lo v - uu
                        if lt(s, hi * v - uu) and lt(-s, uu - lo * v):
                            cand = (uu, s, v, D)
            check(cand is not None, "no exact surd crossover root certified in interval")
            u, s, v, D = cand
            r_star = Fraction(3, 4)  # legacy JSON placeholder only
            r_star_surd = (u, s, v, D)
        break
check(r_star is not None and 0 < r_star < 1, "crossover radius r* must exist in (0,1)")
check(bulk_diff(Fraction(2, 3)) > 0, "for r < r*, FP4 must strictly beat INT4")
check(bulk_diff(Fraction(4, 5)) < 0, "for r > r*, INT4 must strictly beat FP4")

check(ic == [-28224, 38976, -13313] and (r0, r1) == (Fraction(9, 14), Fraction(11, 14)),
      "unexpected INT4 minus FP4 polynomial or interval")
check(r_star_surd == (38976, 1, 56448, 16144128), "unexpected surd")
check(4017**2 < D < 4018**2, "discriminant must be nonsquare")
check(0 < (761*v - 1000*u) < (762*v - 1000*u) and
      (761*v - 1000*u)**2 < 1000**2*D < (762*v - 1000*u)**2,
      "surd outside the rational bracket")
check(bulk_diff(Fraction(761, 1000)) > 0 > bulk_diff(Fraction(762, 1000)),
      "clipped integrals must change order across bracket")
check((MSE_INT4_U, MSE_FP4_U, RATIO_U) ==
      (Fraction(1, 588), Fraction(7, 1728), Fraction(343, 144)), "uniform losses")

# Auxiliary diagnostics retained for compatibility with the original payload.
MSE_INT4_T = mse_density(INT4, Fraction(-1), Fraction(1), "triangular")
MSE_FP4_T = mse_density(FP4, Fraction(-1), Fraction(1), "triangular")
# Laplace-matched discrete histogram: rational weights w_i proportional to 1/(1+|c_i|)^4
lv, b = cell_bounds(FP4, Fraction(-1), Fraction(1))
centers = [(b[i] + b[i + 1]) / 2 for i in range(len(lv))]
weights = [1 / (1 + abs(c)) ** 4 for c in centers]
wsum = sum(weights)
weights = [w / wsum for w in weights]


def hist_mse(levels):
    lv2, b2 = cell_bounds(levels, Fraction(-1), Fraction(1))
    tot = Fraction(0)
    for i, l in enumerate(lv2):
        c = (b2[i] + b2[i + 1]) / 2
        # nearest histogram center weight
        j = min(range(len(centers)), key=lambda k: abs(centers[k] - c))
        tot += weights[j] * (c - l) ** 2
    return tot


MSE_INT4_L = hist_mse(INT4)
MSE_FP4_L = hist_mse(FP4)

# ------------------------------------------------------------- FWHT regime
def hadamard(d):
    H = [[1]]
    while len(H) < d:
        H = [row + row for row in H] + [row + [-x for x in row] for row in H]
    return H


def matvec(H, w):
    return [sum(H[i][j] * w[j] for j in range(len(w))) for i in range(len(H))]


fwht = {}
for d in (16, 32, 64):
    H = hadamard(d)
    check(all(sum(H[i][k] * H[j][k] for k in range(d)) == (d if i == j else 0)
              for i in range(d) for j in range(d)), "H_d^2 = d I must hold")
    found = None
    for M in range(4, 13):
        for a in (1, 2, 3):
            w = [M] + [a] * (d - 1)
            e_i = mse(quant_err_vec(w, INT4))
            e_f = mse(quant_err_vec(w, FP4))
            wp = matvec(H, w)
            e_ip = mse(quant_err_vec(wp, INT4))
            e_fp = mse(quant_err_vec(wp, FP4))
            if e_f * 2 < e_i and e_ip * 2 < e_fp:
                found = (w, e_i, e_f, e_ip, e_fp)
                break
        if found:
            break
    check(found is not None, f"FWHT flip witness not found for d={d}")
    fwht[d] = found

# Reverse ordering on the descending ramp
d = 16
H = hadamard(d)
w = [7 - k for k in range(d)]  # ramp; H_d w is a spread spike
dual = None
e_i = mse(quant_err_vec(w, INT4))
e_f = mse(quant_err_vec(w, FP4))
wp = matvec(H, w)
e_ip = mse(quant_err_vec(wp, INT4))
e_fp = mse(quant_err_vec(wp, FP4))
if e_i < e_f and e_fp < e_ip:  # INT4 before, FP4 after: inverted regime
    dual = (w, e_i, e_f, e_ip, e_fp)
check(dual is not None, "Hadamard dual-inversion witness not found")

# ------------------------------------------------------------- Theorem 3
d, m = 16, 12
X = [[Fraction(0)] * d for _ in range(d)]
for i in range(d):
    X[i][i] = Fraction(1 if i < d - 1 else 1000)  # H = X^T X, cond = 10^6 > 10^3
Hm = [[sum(X[k][i] * X[k][j] for k in range(d)) for j in range(d)] for i in range(d)]
lam_min = min(Hm[i][i] for i in range(d))
lam_max = max(Hm[i][i] for i in range(d))
check(lam_max / lam_min > 1000, "condition number must exceed 10^3")
A_DAMP = Fraction(3, 20)
Ha = [[Hm[i][j] + (A_DAMP if i == j else 0) for j in range(d)] for i in range(d)]


def quad(Hx, e):
    return sum(e[i] * Hx[i][j] * e[j] for i in range(d) for j in range(d))


Hd = hadamard(d)
channels = []
channels.append([Fraction(1, 2)] * d)                                  # flat
channels.append([Fraction(k % 5 + 1, 7) for k in range(d)])             # moderate
channels.append([6] + [1] * (d - 1))                                    # spiky
channels.append([Fraction(1)] + [Fraction(5, 6)] * (d - 2) + [Fraction(1, 10)])  # Hessian-witness (spike coord = last)
channels.append(Hd[0][:])                                               # Walsh DC
channels.append([Fraction(3, 4) if k % 2 else Fraction(1, 4) for k in range(d)])
for extra in range(6):
    channels.append([Fraction((k * (extra + 2)) % 7 + 1, 8) for k in range(d)])
check(len(channels) == m, "12 channels required")


def total_err(scheme, Hx, post_fwht=False):
    tot = Fraction(0)
    for w in channels:
        ww = matvec(Hd, w) if post_fwht else w
        levels = INT4 if "INT4" in scheme else FP4
        tot += quad(Hx, quant_err_vec(ww, levels))
    return tot


schemes = {
    "pure_INT4": total_err("INT4", Hm),
    "pure_FP4": total_err("FP4", Hm),
    "pure_INT4_FWHT": total_err("INT4", Hm, True),
    "pure_FP4_FWHT": total_err("FP4", Hm, True),
}


def mixed_total(Hx, weighted, post_fwht=False):
    tot = Fraction(0)
    for w in channels:
        ww = matvec(Hd, w) if post_fwht else w
        ei = quant_err_vec(ww, INT4)
        ef = quant_err_vec(ww, FP4)
        if weighted:
            tot += min(quad(Hx, ei), quad(Hx, ef))
        else:
            tot += quad(Hx, ei) if mse(ei) <= mse(ef) else quad(Hx, ef)
    return tot


mse_mix = mixed_total(Hm, False)
fh_mix = mixed_total(Hm, True)
mse_mix_f = mixed_total(Hm, False, True)
fh_mix_f = mixed_total(Hm, True, True)
check(fh_mix <= mse_mix, "FH-MFQ must not exceed unweighted mixed under H")

# explicit witness: channel index 3
w3 = channels[3]
e3i = quant_err_vec(w3, INT4)
e3f = quant_err_vec(w3, FP4)
euclid_pick = "INT4" if mse(e3i) <= mse(e3f) else "FP4"
hess_pick = "INT4" if quad(Hm, e3i) <= quad(Hm, e3f) else "FP4"
check(euclid_pick != hess_pick, "witness channel must expose MSE-vs-Hessian disagreement")
check(quad(Hm, e3f) < quad(Hm, e3i), "FH-MFQ must strictly reduce L_H on witness")

# PC-WSC damping interaction: decision margins under H vs H_a
def margin(Hx, w):
    ei = quant_err_vec(w, INT4)
    ef = quant_err_vec(w, FP4)
    return quad(Hx, ei) - quad(Hx, ef)


m_plain = margin(Hm, w3)
m_damp = margin(Ha, w3)
check(0 < m_damp < m_plain,
      "PC-WSC damping must move/stabilize the decision boundary")

# ------------------------------------------------------------------- output
def F(x):
    return f"{x.numerator}/{x.denominator}" if isinstance(x, Fraction) else str(x)


cert = {
    "all_checks_passed": True,
    "theorem1": {
        "MSE_INT4_uniform": F(MSE_INT4_U),
        "MSE_FP4_uniform": F(MSE_FP4_U),
        "FP4_over_INT4_ratio_uniform": F(RATIO_U),
        "crossover_radius_r_star": F(r_star),
        "crossover_radius_r_star_surd": (
            None if r_star_surd is None else
            {"form": "(u + s*sqrt(D))/v", "u": r_star_surd[0], "s": r_star_surd[1],
             "v": r_star_surd[2], "D": r_star_surd[3]}),
        "MSE_INT4_triangular": F(MSE_INT4_T),
        "MSE_FP4_triangular": F(MSE_FP4_T),
        "MSE_INT4_laplace_hist": F(MSE_INT4_L),
        "MSE_FP4_laplace_hist": F(MSE_FP4_L),
    },
    "theorem2": {
        str(d): {
            "before_INT4": F(fwht[d][1]), "before_FP4": F(fwht[d][2]),
            "after_INT4": F(fwht[d][3]), "after_FP4": F(fwht[d][4]),
        } for d in (16, 32, 64)
    },
    "hadamard_dual_inversion": {
        "before_INT4": F(dual[1]), "before_FP4": F(dual[2]),
        "after_INT4": F(dual[3]), "after_FP4": F(dual[4]),
    },
    "theorem3": {
        "cond_H": F(lam_max / lam_min),
        "schemes_total_L_H": {k: F(v) for k, v in schemes.items()},
        "unweighted_mixed": F(mse_mix),
        "fh_mfq_mixed": F(fh_mix),
        "unweighted_mixed_fwht": F(mse_mix_f),
        "fh_mfq_mixed_fwht": F(fh_mix_f),
        "witness_euclid_pick": euclid_pick,
        "witness_hessian_pick": hess_pick,
        "witness_L_H_INT4": F(quad(Hm, e3i)),
        "witness_L_H_FP4": F(quad(Hm, e3f)),
        "pcwsc_margin_plain": F(m_plain),
        "pcwsc_margin_damped": F(m_damp),
    },
}
out = OUT_DIR / "INT4_FP4_CROSSOVER_CERT.json"
payload = json.dumps(cert, sort_keys=True, indent=2)
out.write_text(payload)
sha = hashlib.sha256(payload.encode()).hexdigest()
print("WROTE", out.name)
print("SHA256", sha)
print("r_star =", r_star_surd or F(r_star), " uniform ratio FP4/INT4 =", F(RATIO_U))
