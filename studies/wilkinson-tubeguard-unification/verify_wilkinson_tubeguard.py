#!/usr/bin/env python3
"""Exact rational (Q) analytical verifier and telemetry receipt auditor for the
Macroscopic Wilkinson Tube Unification study.

Pure Python standard library (fractions.Fraction, int, math.isqrt, json, hashlib).
Zero bare `assert` statements so `python3 -I -B`, `python3 -I -O -B`, and
`python3 -I -B -W error` execute identically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence


class VerificationError(RuntimeError):
    """Raised whenever an exact algebraic or receipt check fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


# ---------------------------------------------------------------------------
# 1. Exact Q Linear Algebra Helpers (0 floating point)
# ---------------------------------------------------------------------------

def mat_vec_q(A: Sequence[Sequence[Fraction]], x: Sequence[Fraction]) -> list[Fraction]:
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def dot_q(x: Sequence[Fraction], y: Sequence[Fraction]) -> Fraction:
    require(len(x) == len(y), "dot_q length mismatch")
    return sum((a * b for a, b in zip(x, y)), Fraction(0))


def sylvester_h16_exact() -> list[list[Fraction]]:
    """Exact orthonormal H_16 = (1/4) S_16 over Q."""
    S: list[list[int]] = [[1]]
    for _ in range(4):
        n = len(S)
        top = [S[i] + S[i] for i in range(n)]
        bot = [S[i] + [-v for v in S[i]] for i in range(n)]
        S = top + bot
    return [[Fraction(v, 4) for v in row] for row in S]


def schur_pivots_2x2_q(M: Sequence[Sequence[Fraction]]) -> tuple[Fraction, Fraction]:
    """Exact Cholesky/Schur pivots (s1, s2) for a 2x2 symmetric rational matrix."""
    s1 = M[0][0]
    require(s1 != 0, "first pivot is zero")
    s2 = M[1][1] - (M[0][1] * M[1][0]) / s1
    return s1, s2


def phi16_sq_q(x: Sequence[Fraction]) -> Fraction:
    """Exact squared NVFP4 block-16 tube factor Phi_16(x)^2 = 16 * ||x||_inf^2 / ||x||_2^2."""
    require(len(x) == 16, "phi16_sq_q requires length 16")
    norm_sq = sum((v * v for v in x), Fraction(0))
    require(norm_sq > 0, "phi16_sq_q requires nonzero vector")
    linf = max(abs(v) for v in x)
    return Fraction(16) * linf * linf / norm_sq


E2M1_LEVELS_Q: tuple[Fraction, ...] = (
    Fraction(-6), Fraction(-4), Fraction(-3), Fraction(-2),
    Fraction(-3, 2), Fraction(-1), Fraction(-1, 2), Fraction(0),
    Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2),
    Fraction(3), Fraction(4), Fraction(6),
)


def quantize_e2m1_exact_q(x: Sequence[Fraction]) -> tuple[list[Fraction], Fraction]:
    """Exact nearest-grid E2M1 quantization with ideal scale s = ||x||_inf / 6."""
    linf = max(abs(v) for v in x)
    if linf == 0:
        return [Fraction(0)] * len(x), Fraction(0)
    s = linf / Fraction(6)
    out: list[Fraction] = []
    for v in x:
        u = v / s
        # Nearest grid point (ties to even magnitude / smaller abs for determinism)
        best = min(E2M1_LEVELS_Q, key=lambda lv: (abs(u - lv), abs(lv)))
        out.append(s * best)
    return out, s


# ---------------------------------------------------------------------------
# 2. Exact Q Theorem & Witness Suite (Sections 1-5)
# ---------------------------------------------------------------------------

def verify_section1_pcwsc_cholesky() -> dict[str, Any]:
    """Verify exact Cholesky/Schur cliff, damping monotonicity, W1, W2, W3, and minimax dual W4."""
    # W1: H = [[1, 1], [1, 1]] (singular PSD, rank 1)
    H1 = [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]]
    s1_0, s2_0 = schur_pivots_2x2_q(H1)
    require(s1_0 == Fraction(1) and s2_0 == Fraction(0), "W1 zero-pivot witness failed")

    # Admissible perturbation Delta = diag(0, -1/100) triggers negative Schur pivot
    H1_pert = [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(99, 100)]]
    _, s2_pert = schur_pivots_2x2_q(H1_pert)
    require(s2_pert == Fraction(-1, 100) and s2_pert < 0, "W1 sign-flip witness failed")

    # Damping a = 1/100 ejects H1 + Delta + aI cleanly to s2 = 1/101 > 0
    a1 = Fraction(1, 100)
    H1_damp = [[H1_pert[0][0] + a1, H1_pert[0][1]], [H1_pert[1][0], H1_pert[1][1] + a1]]
    _, s2_damp = schur_pivots_2x2_q(H1_damp)
    require(s2_damp == Fraction(1, 101) and s2_damp > 0, "W1 ejection witness failed")

    # Damping monotonicity Lemma 1.3: s_k(a) >= s_k(0) + a across rational PSD grid
    for h11 in (Fraction(1), Fraction(2), Fraction(5, 2)):
        for h12 in (Fraction(0), Fraction(1, 2), Fraction(1)):
            for h22 in (h12 * h12 / h11 + Fraction(1, 4), h12 * h12 / h11 + Fraction(2)):
                _, base_s2 = schur_pivots_2x2_q([[h11, h12], [h12, h22]])
                for a in (Fraction(1, 10), Fraction(1, 2), Fraction(3)):
                    _, damp_s2 = schur_pivots_2x2_q([[h11 + a, h12], [h12, h22 + a]])
                    require(damp_s2 >= base_s2 + a, "Lemma 1.3 monotonicity violated")

    # W2: Fixed a=0.15 over-damps well-conditioned scalar layer H=[1], g=[1], eps_b^2=1/100
    def J_scalar(a: Fraction, eps_sq: Fraction) -> Fraction:
        return (a * a + eps_sq) / ((Fraction(1) + a) * (Fraction(1) + a))

    eps_sq_w2 = Fraction(1, 100)
    a_opt_w2 = eps_sq_w2  # Theorem 1.6: a* = eps_b^2 / w^2 = 1/100
    a_heur_w2 = Fraction(3, 20)
    j_opt = J_scalar(a_opt_w2, eps_sq_w2)
    j_heur = J_scalar(a_heur_w2, eps_sq_w2)
    require(j_opt == Fraction(1, 101), f"W2 J(a*) mismatch: {j_opt}")
    require(j_heur == Fraction(13, 529), f"W2 J(a_heur) mismatch: {j_heur}")
    ratio_w2 = j_heur / j_opt
    require(ratio_w2 == Fraction(1313, 529), f"W2 ratio mismatch: {ratio_w2}")
    # Verify a_opt strictly beats local neighbours
    for delta in (Fraction(-1, 1000), Fraction(1, 1000)):
        require(J_scalar(a_opt_w2 + delta, eps_sq_w2) > j_opt, "W2 optimality failed")

    # W2 asymptotic check at eps_b^2 = 1/10000: (9/400 + 1/10000)/(23/20)^2 = (226/10000)/(529/400) = 226/13225
    eps_sq_hi = Fraction(1, 10000)
    j_opt_hi = J_scalar(eps_sq_hi, eps_sq_hi)
    j_heur_hi = J_scalar(a_heur_w2, eps_sq_hi)
    require(j_opt_hi == Fraction(1, 10001), "W2 high-bit J(a*) mismatch")
    require(j_heur_hi == Fraction(226, 13225), f"W2 high-bit J(a_heur) mismatch: {j_heur_hi}")
    require(j_heur_hi / j_opt_hi == Fraction(2260226, 13225), "W2 unbounded asymptotic ratio failed")

    # W3: Fixed a=0.15 * mean(diag) under-damps pathological H = diag(1, 0), eps_H = 1/10
    lam1_w3, lamd_w3 = Fraction(1), Fraction(0)
    lam_bar_w3 = (lam1_w3 + lamd_w3) / Fraction(2)
    a_heur_w3 = Fraction(3, 20) * lam_bar_w3
    eps_h_w3 = Fraction(1, 10)
    require(a_heur_w3 == Fraction(3, 40), "W3 a_heur mismatch")
    # Aligned worst-case perturbation Delta = diag(0, -eps_H * lam1) = diag(0, -1/10)
    eig2_heur = lamd_w3 + a_heur_w3 - eps_h_w3 * lam1_w3
    require(eig2_heur == Fraction(-1, 40) and eig2_heur < 0, "W3 heuristic sign-flip failed")
    a_c_w3 = max(Fraction(0), eps_h_w3 * lam1_w3 - lamd_w3)
    require(a_c_w3 == Fraction(1, 10), "W3 exact stability floor mismatch")
    a_safe_w3 = a_c_w3 + Fraction(1, 100)
    require(lamd_w3 + a_safe_w3 - eps_h_w3 * lam1_w3 == Fraction(1, 100), "W3 safe margin failed")

    # Minimax spectral dual W4 (exact rational discriminant square!):
    # eps_b = 1/2, lam1 = 1, lam_sig = 4/13 => a_mm = 1/8, equioscillation e(lam1, a) == e(lam_sig, a) == 17/81
    def mode_err(lam: Fraction, a: Fraction, eps_sq: Fraction) -> Fraction:
        return (a * a + eps_sq * lam * lam) / ((lam + a) * (lam + a))

    lam1_mm, lams_mm, eps_sq_mm = Fraction(1), Fraction(4, 13), Fraction(1, 4)
    # Quadratic: 2 a^2 + (1 - eps_sq)(lam1 + lams) a - 2 eps_sq lam1 lams = 0
    B_q = (Fraction(1) - eps_sq_mm) * (lam1_mm + lams_mm)
    disc_q = B_q * B_q + Fraction(16) * eps_sq_mm * lam1_mm * lams_mm
    # Exact rational square root via math.isqrt
    num_rt = math.isqrt(disc_q.numerator)
    den_rt = math.isqrt(disc_q.denominator)
    require(num_rt * num_rt == disc_q.numerator and den_rt * den_rt == disc_q.denominator,
            "Minimax discriminant is not a perfect rational square")
    a_mm = (-B_q + Fraction(num_rt, den_rt)) / Fraction(4)
    require(a_mm == Fraction(1, 8), f"Minimax a_mm mismatch: {a_mm}")
    e_hi = mode_err(lam1_mm, a_mm, eps_sq_mm)
    e_lo = mode_err(lams_mm, a_mm, eps_sq_mm)
    require(e_hi == Fraction(17, 81) and e_lo == Fraction(17, 81),
            f"Minimax equioscillation failed: {e_hi} vs {e_lo}")
    a_heur_mm = Fraction(3, 20) * (lam1_mm + lams_mm) / Fraction(2)
    require(a_heur_mm == Fraction(51, 520), "Minimax heuristic value mismatch")
    worst_heur_mm = max(mode_err(lam1_mm, a_heur_mm, eps_sq_mm), mode_err(lams_mm, a_heur_mm, eps_sq_mm))
    require(worst_heur_mm == Fraction(70201, 326041) and worst_heur_mm > e_hi,
            f"Minimax heuristic comparison failed: {worst_heur_mm}")

    return {
        "W1_s2_pert": str(s2_pert),
        "W1_s2_ejected": str(s2_damp),
        "W2_subopt_ratio": str(ratio_w2),
        "W3_heur_eig2": str(eig2_heur),
        "W3_exact_floor": str(a_c_w3),
        "W4_minimax_a": str(a_mm),
        "W4_minimax_err": str(e_hi),
        "W4_heur_err": str(worst_heur_mm),
    }


def verify_section2_moe_router_cliff() -> dict[str, Any]:
    """Verify MoE top-k braid distance, sharp split-gap witness, boundary jump, and softmax Jacobian."""
    # Exact cross-pair count for E=256, k=8
    E, k = 256, 8
    cross_pairs = k * (E - k)
    total_braid = (E * (E - 1)) // 2
    require(cross_pairs == 1984 and total_braid == 32640, "Braid pair counts failed")

    # Sharp split-gap witness in Q: Delta = 1/5 => dist_inf = 1/10, exact tie at ||dg||_inf = 1/10
    delta = Fraction(1, 5)
    g_k, g_kp1 = delta / Fraction(2), -delta / Fraction(2)
    dg_k, dg_kp1 = -delta / Fraction(2), delta / Fraction(2)
    require(max(abs(dg_k), abs(dg_kp1)) == delta / Fraction(2), "L_inf distance witness failed")
    require((g_k + dg_k) == (g_kp1 + dg_kp1), "Exact boundary tie failed")
    # Strict sufficiency for any perturbation with ||dg||_inf < delta/2
    eps_safe = Fraction(99, 1000)
    require((g_k - eps_safe) > (g_kp1 + eps_safe), "Invariance certificate failed")

    # Exact L2 distance squared: dist_2^2 = Delta^2 / 2 attained at (-Delta/2, +Delta/2)
    dist2_sq = dg_k * dg_k + dg_kp1 * dg_kp1
    require(dist2_sq == (delta * delta) / Fraction(2), "L2 distance squared witness failed")

    # Exact crossing jump shock & pre- vs post-top-k attenuation ratio (Theorem 2.4 & 5.5)
    # Choose rational exponential weights u = v = 1 (crossing), common C = 7, leaked tail L_tail = 8
    u, v, C, tail = Fraction(1), Fraction(1), Fraction(7), Fraction(8)
    Z_post = C + u
    Z_all = C + u + tail
    p_post = u / Z_post  # 1/8 (flat top-8 gating)
    p_pre = u / Z_all    # 1/16 (half mass leaked outside top-8)
    ratio_post_pre = p_post / p_pre
    require(p_post == Fraction(1, 8) and p_pre == Fraction(1, 16), "Softmax placement weights failed")
    require(ratio_post_pre == Z_all / Z_post and ratio_post_pre == Fraction(2), "Post/Pre ratio failed")

    # Exact L1 probability jump formula at u != v and limit at u = v
    l1_cross = u / (C + u) + v / (C + v) + (C * abs(u - v)) / ((C + u) * (C + v))
    require(l1_cross == Fraction(2) * p_post, "Crossing L1 jump identity failed")

    # Exact sharp softmax Jacobian spectral norm ||diag(p) - p p^T||_2 = 1/2 at p = (1/2, 1/2)
    p = [Fraction(1, 2), Fraction(1, 2)]
    J = [[(p[i] if i == j else Fraction(0)) - p[i] * p[j] for j in range(2)] for i in range(2)]
    # Eigenvector (1, -1) has eigenvalue 1/2
    Jv = mat_vec_q(J, [Fraction(1), Fraction(-1)])
    require(Jv == [Fraction(1, 2), Fraction(-1, 2)], "Softmax Jacobian sharp norm 1/2 failed")

    return {
        "E": E,
        "k": k,
        "cross_pairs": cross_pairs,
        "total_braid_hyperplanes": total_braid,
        "p_post_flat_k8": str(p_post),
        "post_over_pre_ratio": str(ratio_post_pre),
        "softmax_jacobian_sharp_norm": "1/2",
    }


def verify_section3_and_5_tubeguard_and_h5() -> dict[str, Any]:
    """Verify autoregressive path survival bounds, order-stat Lipschitz, and H5 W6 impossibility."""
    # Exact two-sided path survival inequality: e^{-pL/(1-p)} <= (1-p)^L <= e^{-pL}
    # Check exact rational binomial lower bound 1 - Lp <= (1-p)^L and exact identity at L=4, p=1/100
    p = Fraction(1, 100)
    L = 4
    surv = (Fraction(1) - p) ** L
    require(surv == Fraction(96059601, 100000000), "Exact (1-p)^4 mismatch")
    require(surv >= Fraction(1) - Fraction(L) * p, "Bernoulli lower bound failed")
    # Also check exponential envelope in high-precision float at L=512, p=1/512
    p_c = 1.0 / 512.0
    s_512 = (1.0 - p_c) ** 512
    require(math.exp(-p_c * 512.0 / (1.0 - p_c)) <= s_512 <= math.exp(-p_c * 512.0),
            "Two-sided exponential envelope failed at L=512")

    # Order-statistic 1-Lipschitz sharpness (Lemma 3.3): z=(3, 1), dz=(-1, +1) => tie at 2
    z = [Fraction(3), Fraction(1)]
    dz = [Fraction(-1), Fraction(1)]
    zt = [z[0] + dz[0], z[1] + dz[1]]
    require(max(abs(v) for v in dz) == Fraction(1), "Order-stat pert norm mismatch")
    require(zt[0] == zt[1] == Fraction(2), "Order-stat tie sharpness failed")

    # W6 (H5 Impossibility of output-only guards, Theorem 5.3):
    # W_head = [[1], [-1]], Delta_W = 0
    # Instance A (clean): h_A = -1 => z_A = (-1, 1), argmax = 1, margin = 2, NO flip
    # Instance B (drifted): h_ref = +1 => z_ref = (1, -1), argmax = 0; h_tilde = -1 => z_tilde = (-1, 1),
    #   argmax = 1 (FLIP!), yet quantized observable z_tilde, margin=2, ||h_tilde||=1, rho_head=0 are IDENTICAL!
    W_head = [Fraction(1), Fraction(-1)]
    h_clean = Fraction(-1)
    h_ref = Fraction(1)
    h_drifted = Fraction(-1)
    z_A = [w * h_clean for w in W_head]
    z_B_ref = [w * h_ref for w in W_head]
    z_B_tilde = [w * h_drifted for w in W_head]
    require(z_A == z_B_tilde, "W6 indistinguishability failed")
    require(z_B_ref[0] > z_B_ref[1] and z_B_tilde[1] > z_B_tilde[0], "W6 flip witness failed")
    margin_obs = max(z_B_tilde) - min(z_B_tilde)
    require(margin_obs == Fraction(2), "W6 false-safe margin mismatch")

    return {
        "exact_surv_L4_p001": str(surv),
        "p_crit_512_99pct_approx": round(-math.log(0.99) / 512.0, 8),
        "W6_false_safe_margin": str(margin_obs),
        "W6_indistinguishable_observables": True,
    }


def verify_section4_nvfp4_and_mcfwht() -> dict[str, Any]:
    """Verify Phi_16 in [1,4], bent-function Hadamard uncertainty equality, W4 dead-zone, and W5 MC-FWHT."""
    H = sylvester_h16_exact()
    # Verify exact orthonormality H^T H = I_16 over Q
    for i in range(16):
        for j in range(16):
            val = sum((H[k][i] * H[k][j] for k in range(16)), Fraction(0))
            expected = Fraction(1) if i == j else Fraction(0)
            require(val == expected, f"H_16 orthonormality failed at ({i},{j})")

    # Spike-flat duality (Theorem 4.4)
    e1 = [Fraction(1)] + [Fraction(0)] * 15
    ones = [Fraction(1)] * 16
    He1 = mat_vec_q(H, e1)
    Hones = mat_vec_q(H, ones)
    require(phi16_sq_q(e1) == Fraction(16), "Phi_16(e1)^2 != 16")
    require(phi16_sq_q(He1) == Fraction(1), "Phi_16(H e1)^2 != 1")
    require(phi16_sq_q(ones) == Fraction(1), "Phi_16(1)^2 != 1")
    require(phi16_sq_q(Hones) == Fraction(16), "Phi_16(H 1)^2 != 16")

    # 4-bit bent function equality witness for Hadamard uncertainty Phi_16(x)*Phi_16(Hx) == 1:
    # f(u0, u1, u2, u3) = (-1)^(u0*u1 + u2*u3) for u in {0,1}^4
    bent = []
    for idx in range(16):
        u0, u1, u2, u3 = (idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1
        bent.append(Fraction(-1 if ((u0 & u1) ^ (u2 & u3)) else 1))
    Hbent = mat_vec_q(H, bent)
    require(phi16_sq_q(bent) == Fraction(1) and phi16_sq_q(Hbent) == Fraction(1),
            "4-bit bent function Hadamard uncertainty equality witness failed")

    # W4: Dead-zone annihilation witness x = e1 + (1/100) * sum_{i=2..16} e_i
    x_w4 = [Fraction(1)] + [Fraction(1, 100)] * 15
    xq_w4, s_w4 = quantize_e2m1_exact_q(x_w4)
    require(s_w4 == Fraction(1, 6), "W4 scale mismatch")
    require(xq_w4[0] == Fraction(1) and all(v == Fraction(0) for v in xq_w4[1:]),
            "W4 dead-zone annihilation failed")
    mse_w4 = sum(((a - b) * (a - b) for a, b in zip(x_w4, xq_w4)), Fraction(0))
    energy_w4 = dot_q(x_w4, x_w4)
    rel_mse_w4 = mse_w4 / energy_w4
    require(mse_w4 == Fraction(15, 10000) and rel_mse_w4 == Fraction(15, 10015),
            f"W4 MSE mismatch: {mse_w4}, rel={rel_mse_w4}")
    # Verify exact upper bound rel_mse <= Phi_16^2 / 36 (Theorem 4.3)
    require(rel_mse_w4 <= phi16_sq_q(x_w4) / Fraction(36), "Theorem 4.3 bound violated on W4")

    # W5: Mean-Centered FWHT exact infinite improvement ratio
    # x = 1_16 + (1/8)(e1 - e2)
    x_w5 = [Fraction(1) + Fraction(1, 8), Fraction(1) - Fraction(1, 8)] + [Fraction(1)] * 14
    xbar = sum(x_w5, Fraction(0)) / Fraction(16)
    require(xbar == Fraction(1), "W5 mean mismatch")
    xc_w5 = [v - xbar for v in x_w5]
    y_unc = mat_vec_q(H, x_w5)
    y_cen = mat_vec_q(H, xc_w5)
    d_dc = abs(y_unc[0])
    m_ac = max(abs(v) for v in y_cen)
    require(d_dc == Fraction(4) and m_ac == Fraction(1, 16) and d_dc > m_ac,
            f"W5 Walsh-DC dominance failed: d={d_dc}, m={m_ac}")

    # Un-centered quantization in Hadamard domain wipes all AC -> MSE = 1/32
    yq_unc, s_unc = quantize_e2m1_exact_q(y_unc)
    require(s_unc == Fraction(2, 3), f"W5 s_unc mismatch: {s_unc}")
    xrec_unc = mat_vec_q(H, yq_unc)
    mse_unc = sum(((a - b) * (a - b) for a, b in zip(x_w5, xrec_unc)), Fraction(0))
    require(mse_unc == Fraction(1, 32), f"W5 un-centered MSE mismatch: {mse_unc}")

    # Mean-centered quantization in Hadamard domain + exact DC -> MSE = 0!
    yq_cen, s_cen = quantize_e2m1_exact_q(y_cen)
    require(s_cen == Fraction(1, 96), f"W5 s_cen mismatch: {s_cen}")
    xrec_cen = [v + xbar for v in mat_vec_q(H, yq_cen)]
    mse_cen = sum(((a - b) * (a - b) for a, b in zip(x_w5, xrec_cen)), Fraction(0))
    require(mse_cen == Fraction(0), f"W5 centered MSE mismatch: {mse_cen}")
    require(phi16_sq_q(y_cen) == Fraction(2), f"W5 centered Phi^2 mismatch: {phi16_sq_q(y_cen)}")

    # Obstruction check (Theorem 4.9 part 3): when 4|xbar| <= ||H x_c||_inf, scale does NOT shrink
    x_ac = [Fraction(2), Fraction(-2)] + [Fraction(0)] * 14
    xbar_ac = sum(x_ac, Fraction(0)) / Fraction(16)
    require(xbar_ac == Fraction(0), "AC witness mean nonzero")
    _, s_ac_unc = quantize_e2m1_exact_q(mat_vec_q(H, x_ac))
    _, s_ac_cen = quantize_e2m1_exact_q(mat_vec_q(H, [v - xbar_ac for v in x_ac]))
    require(s_ac_unc == s_ac_cen, "Theorem 4.9 obstruction check failed")

    return {
        "H16_orthonormal_Q": True,
        "bent_uncertainty_product_sq": "1",
        "W4_rel_mse": str(rel_mse_w4),
        "W5_mse_uncentered": str(mse_unc),
        "W5_mse_meancentered": str(mse_cen),
        "W5_phi_sq_meancentered": str(phi16_sq_q(y_cen)),
    }


# ---------------------------------------------------------------------------
# 3. Telemetry Receipt & Holm-Bonferroni Statistical Audit
# ---------------------------------------------------------------------------

def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running = max(running, val)
        adj[idx] = running
    return adj


def verify_receipts_dir(receipts_dir: Path) -> dict[str, Any]:
    """Verify NVML completeness, schema invariants, and SHA-256 digests if receipts exist."""
    r1a = receipts_dir / "tubeguard_1a_siligoedel_receipt.json"
    r1b = receipts_dir / "tubeguard_1b_qwen4_moe_receipt.json"
    checked: dict[str, Any] = {}
    required_nvml = ("nvml_avg_power_w", "energy_j_per_tok", "energy_tok_per_j", "energy_wh_run")

    for label, path in (("study_1a", r1a), ("study_1b", r1b)):
        if not path.exists():
            raise VerificationError(f"Missing required receipt file: {path}")
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        require(isinstance(data, dict), f"{label}: receipt root must be JSON object")
        nvml = data.get("nvml_telemetry")
        require(isinstance(nvml, dict), f"{label}: missing nvml_telemetry object")
        for key in required_nvml:
            require(key in nvml and nvml[key] is not None, f"{label}: missing NVML field '{key}'")
        disc = nvml.get("nvml_methodology_disclaimer") or nvml.get("disclaimer")
        require(isinstance(disc, str) and len(disc) >= 20, f"{label}: missing NVML methodology disclaimer")
        require(float(nvml["nvml_avg_power_w"]) > 0.0, f"{label}: non-positive NVML power")
        require(float(nvml["energy_wh_run"]) > 0.0, f"{label}: non-positive NVML Wh")
        require(int(nvml.get("nvml_samples", 0)) >= 10, f"{label}: insufficient NVML samples")
        checked[label] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "nvml_avg_power_w": nvml["nvml_avg_power_w"],
            "energy_wh_run": nvml["energy_wh_run"],
            "energy_j_per_tok": nvml["energy_j_per_tok"],
            "energy_tok_per_j": nvml["energy_tok_per_j"],
        }

    # Optional SHA256SUMS manifest check
    sums_file = receipts_dir.parent / "SHA256SUMS"
    if sums_file.exists():
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split(None, 1)
            target = receipts_dir.parent / rel.strip()
            require(target.exists(), f"SHA256SUMS target missing: {rel}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            require(actual == digest, f"SHA256 mismatch for {rel}: expected {digest}, got {actual}")
        checked["sha256sums_verified"] = True

    return checked


def run_all_checks(receipts_dir: Path | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "section1_pcwsc": verify_section1_pcwsc_cholesky(),
        "section2_moe_router": verify_section2_moe_router_cliff(),
        "section3_5_tubeguard_h5": verify_section3_and_5_tubeguard_and_h5(),
        "section4_nvfp4_mcfwht": verify_section4_nvfp4_and_mcfwht(),
    }
    # Sanity verify Holm-Bonferroni monotonicity
    hb = holm_bonferroni_adjust([0.001, 0.04, 0.02, 0.50, 0.005])
    require(hb == [0.005, 0.08, 0.06, 0.5, 0.02], f"Holm-Bonferroni mismatch: {hb}")
    if receipts_dir is not None:
        report["receipts"] = verify_receipts_dir(receipts_dir)
    report["status"] = "PASS"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Wilkinson Tube Unification exact-Q bounds & receipts.")
    parser.add_argument("--receipts-dir", type=str, default=None, help="Optional receipts directory to audit.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    args = parser.parse_args()
    rdir = Path(args.receipts_dir) if args.receipts_dir else None
    report = run_all_checks(receipts_dir=rdir)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("WILKINSON_TUBEGUARD_EXACT_Q_VERIFY: PASS")


if __name__ == "__main__":
    main()
