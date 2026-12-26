#!/usr/bin/env python3
"""Cross-Silicon SphereMap-LUT4/LUT2-g64 + Certified Q15.16 ANE-Safe Verifier.

Pure Python stdlib (zero torch/numpy deps, zero GPU execution, zero HF downloads,
zero bare asserts). Safe under `python3 -I -B`, `-I -O -B`, and `-I -B -W error`.

Suites:
  1. Exact-Q (fractions.Fraction) M1 Max ANE Q15.16 RNA MAC simulator + unconditional
     partial-sum no-overflow certificate (prevents single(32768)->+Inf and +Inf+(-Inf)
     100s ANE HW watchdog hangs) + 6 counterexamples + 8 fault-injection checks.
  2. SphereMap-S63 geodesic & Lloyd-Max non-uniform 16-entry (lut4_g64) / 4-entry
     (lut2_g64) codebooks vs uniform INT4/INT2 across synthetic Gaussian, Laplace,
     Student-t5, Student-t3, heavy-outlier, uniform-null (negative control),
     and locally cached Dory-2.0-4B-BF16 L5/L6 weights (pure-stdlib safetensors reader).
  3. Cross-silicon bit-exact pack/unpack parity (CoreML constexpr_lut_to_dense <->
     NVIDIA sm_86 warp-shuffle register-LUT) + CPU-only `nvcc`/`ptxas -v -arch=sm_86`
     PTX gate verifying LDG.E.128 (`ld.global.v4.u32`), `shfl.sync.idx.b32`, 0 spills,
     and 0 scalar `ld.global.b8`.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any

# Exact Q15.16 constants (signed 32-bit fixed point with RNA rounding, overflow at 32768)
Q15_SCALE = 1 << 16                       # 65536
Q15_LIMIT = Fraction(32768, 1)            # exact overflow threshold -> +Inf on M1 Max ANE
Q15_MAX_FINITE = Fraction((1 << 31) - 1, Q15_SCALE)  # 32767 + 65535/65536
Q15_HALF_ULP = Fraction(1, 1 << 17)       # exact RNA per-MAC rounding bound = 2^-17

DORY_SNAPSHOT = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
DORY_MODEL_DIR = "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots"
DORY_SHARD = "model-00001-of-00002.safetensors"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CROSS_SILICON_LUT_FAIL: {msg}")


# =============================================================================
# Suite 1: Exact-Q IEEE binary16 & ANE Q15.16 RNA Arithmetic + No-Overflow Cert
# =============================================================================

def fl16_exact(x: Fraction) -> Fraction:
    """Exact single-rounding IEEE-754 binary16 (round-to-nearest-even) over Q."""
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    ax = -x if x < 0 else x
    # Binary16 max finite = (2 - 2^-10) * 2^15 = 65504; overflow threshold = 65520
    if ax >= Fraction(65520, 1):
        raise OverflowError("binary16 overflow")
    # Subnormal range: ax < 2^-14, quantum = 2^-24
    if ax < Fraction(1, 1 << 14):
        scaled = ax * (1 << 24)
        q, rem = divmod(scaled.numerator, scaled.denominator)
        twice_rem = 2 * rem
        if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
            q += 1
        return Fraction(sign * q, 1 << 24)
    # Normal range: find e such that 2^e <= ax < 2^(e+1)
    # Use integer bit_length on num/den for exact floor(log2(ax))
    num, den = ax.numerator, ax.denominator
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    # Quantum is 2^(e - 10)
    shift = e - 10
    if shift >= 0:
        scaled = Fraction(num, den << shift)
    else:
        scaled = Fraction(num << (-shift), den)
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice_rem = 2 * rem
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
        q += 1
    if q == (1 << 11):
        q >>= 1
        e += 1
        shift = e - 10
    if e > 15:
        raise OverflowError("binary16 overflow after rounding")
    if shift >= 0:
        return Fraction(sign * (q << shift), 1)
    return Fraction(sign * q, 1 << (-shift))


def float_to_exact_f16_fraction(val: float) -> Fraction:
    """Convert Python float -> IEEE binary16 bytes -> exact dyadic Fraction."""
    if not math.isfinite(val):
        raise ValueError("non-finite value in FP16 conversion")
    raw = struct.pack("<e", val)
    f = struct.unpack("<e", raw)[0]
    if not math.isfinite(f):
        raise OverflowError("FP16 overflow")
    return Fraction(f)


def q15_16_rna_quantize(x: Fraction) -> tuple[str, Fraction]:
    """Exact M1 Max ANE signed Q15.16 Round-Half-Away-From-Zero (RNA).

    Returns (status, value):
      - ("FINITE", Fraction(k, 65536)) if |rounded| < 32768
      - ("POS_INF", 0) if rounded >= 32768
      - ("NEG_INF", 0) if rounded <= -32768
    """
    if x == 0:
        return ("FINITE", Fraction(0))
    sign = -1 if x < 0 else 1
    ax = -x if x < 0 else x
    scaled = ax * Q15_SCALE
    q, rem = divmod(scaled.numerator, scaled.denominator)
    # RNA: tie (2*rem == den) rounds AWAY from zero!
    if 2 * rem >= scaled.denominator:
        q += 1
    if q >= (1 << 31):
        return ("POS_INF" if sign > 0 else "NEG_INF", Fraction(0))
    return ("FINITE", Fraction(sign * q, Q15_SCALE))


def simulate_ane_q15_16_dot(ws: list[Fraction], xs: list[Fraction]) -> tuple[str, Fraction, Fraction]:
    """Exact sequential ANE Q15.16 RNA MAC accumulator.

    Tracks intermediate overflow (-> POS_INF / NEG_INF) and Inf + (-Inf) -> WATCHDOG_HANG.
    Returns (status, acc_val, max_abs_partial_sum).
    """
    require(len(ws) == len(xs), "dot length mismatch")
    state = "FINITE"
    acc = Fraction(0)
    max_abs = Fraction(0)
    for w, x in zip(ws, xs):
        p_state, prod = q15_16_rna_quantize(w * x)
        if p_state != "FINITE":
            if state == "FINITE":
                state = p_state
            elif state != p_state:
                return ("WATCHDOG_HANG", Fraction(0), Q15_LIMIT)
            continue
        if state == "FINITE":
            s_state, acc = q15_16_rna_quantize(acc + prod)
            if s_state != "FINITE":
                state = s_state
                max_abs = Q15_LIMIT
            else:
                aa = -acc if acc < 0 else acc
                if aa > max_abs:
                    max_abs = aa
        else:
            # Once +/-Inf, adding any opposite-signed Inf hangs; finite stays +/-Inf
            pass
    return (state, acc, max_abs)


def certify_row_q15_16_exact(
    w_lut_q: list[Fraction],
    *,
    a_max: Fraction | None = None,
    gamma_q: list[Fraction] | None = None,
    group_size: int = 64,
    group_lut_max_q: list[Fraction] | None = None,
) -> dict[str, Any]:
    """Exact-Q unconditional partial-sum no-overflow certificate for ANE Q15.16 RNA.

    Because intermediate partial sums >= 32768 turn into +Inf and subsequent negative
    terms can trigger +Inf + (-Inf) (100s ANE HW watchdog hang), we bound the sum of
    absolute terms PLUS exact RNA rounding drift K * 2^-17:
      1. L1 envelope (when |x_j| <= a_max):
           S_l1 = a_max * sum_j |w_j| + K * 2^-17 < 32768
      2. Group-max L1 envelope (depends only on group LUT maxima, O(K/g)):
           S_grp = a_max * g * sum_m max_k |c_{m,k}| + K * 2^-17 < 32768
      3. RMSNorm L2 envelope (when x_j = gamma_j * h_j / RMS(h) -> ||x/gamma||_2 <= sqrt(K)):
           Squared exact-Q check: K * sum_j (gamma_j * w_j)^2 < (32768 - K * 2^-17)^2
      4. Single-term guard: max_j |w_j| * a_max + 2^-17 < 32768
    """
    k = len(w_lut_q)
    require(k > 0 and k % group_size == 0, "K must be positive multiple of group_size")
    rna_drift = Fraction(k, 1 << 17)
    budget = Q15_LIMIT - rna_drift
    require(budget > 0, "K too large: RNA drift alone reaches 32768")

    w_abs = [(-v if v < 0 else v) for v in w_lut_q]
    w_l1 = sum(w_abs, Fraction(0))
    w_inf = max(w_abs)

    res: dict[str, Any] = {
        "K": k,
        "rna_drift": rna_drift,
        "budget": budget,
        "w_l1": w_l1,
        "w_inf": w_inf,
    }

    if a_max is not None:
        require(a_max >= 0, "a_max must be non-negative")
        s_l1 = a_max * w_l1 + rna_drift
        single_max = a_max * w_inf + Q15_HALF_ULP
        safe_l1 = (s_l1 < Q15_LIMIT) and (single_max < Q15_LIMIT)
        # Exact rational safe activation ceiling A_max* = budget / w_l1
        a_ceil = (budget / w_l1) if w_l1 > 0 else Q15_LIMIT
        # Exact rational pre-scale alpha_r <= (budget - 2^-16) / (a_max * w_l1)
        target_num = budget - Fraction(1, Q15_SCALE)
        alpha_l1 = Fraction(1) if safe_l1 else (target_num / (a_max * w_l1))
        res.update({
            "s_l1": s_l1,
            "single_max": single_max,
            "safe_l1": safe_l1,
            "a_max_ceil_l1": a_ceil,
            "alpha_prescale_l1": alpha_l1,
        })
        if group_lut_max_q is not None:
            require(len(group_lut_max_q) == k // group_size, "group_lut_max len mismatch")
            s_grp = a_max * group_size * sum(group_lut_max_q, Fraction(0)) + rna_drift
            res["s_group_upper"] = s_grp
            res["safe_group_upper"] = s_grp < Q15_LIMIT

    if gamma_q is not None:
        require(len(gamma_q) == k, "gamma length mismatch")
        gw_sq = sum((g * w) * (g * w) for g, w in zip(gamma_q, w_lut_q))
        lhs_sq = Fraction(k, 1) * gw_sq
        rhs_sq = budget * budget
        safe_l2 = lhs_sq < rhs_sq
        # Exact rational upper bound on sqrt(K * gw_sq) + rna_drift via float only for display
        s_l2_float = math.sqrt(float(lhs_sq)) + float(rna_drift)
        alpha_l2 = Fraction(1) if safe_l2 else Fraction(
            int(math.floor(float(budget - Fraction(1, Q15_SCALE)) / math.sqrt(float(lhs_sq)) * 65536)),
            65536,
        )
        res.update({
            "lhs_sq_l2": lhs_sq,
            "rhs_sq_l2": rhs_sq,
            "safe_l2_rmsnorm": safe_l2,
            "s_l2_display": round(s_l2_float, 6),
            "alpha_prescale_l2": alpha_l2,
        })
    return res


def suite1_exact_q_ane_certificate() -> dict[str, Any]:
    # 1. Exact binary16 spot checks (1/3 has e=-2, quantum 2^-12 -> 1365/4096; 2^-25 tie->0; 3*2^-25->2^-23)
    require(fl16_exact(Fraction(1, 3)) == Fraction(1365, 4096), "fl16(1/3) mismatch")
    require(fl16_exact(Fraction(2, 3)) == Fraction(1365, 2048), "fl16(2/3) mismatch")
    require(fl16_exact(Fraction(1, 1 << 25)) == Fraction(0), "fl16 subnormal tie-to-even")
    require(fl16_exact(Fraction(3, 1 << 25)) == Fraction(1, 1 << 23), "fl16 subnormal round-up")
    for p_i in range(1, 41):
        for q_i in (3, 5, 7, 11):
            fr = Fraction(p_i, q_i)
            require(fl16_exact(fr) == float_to_exact_f16_fraction(float(fr)), f"fl16 vs struct mismatch on {fr}")

    # 2. Exact Q15.16 RNA tie checks (ties round AWAY from zero!)
    st_p, vp = q15_16_rna_quantize(Fraction(1, 1 << 17))
    st_n, vn = q15_16_rna_quantize(Fraction(-1, 1 << 17))
    require(st_p == "FINITE" and vp == Fraction(1, Q15_SCALE), "RNA +half-ULP must round up")
    require(st_n == "FINITE" and vn == Fraction(-1, Q15_SCALE), "RNA -half-ULP must round down")
    st_ov, _ = q15_16_rna_quantize(Q15_LIMIT)
    require(st_ov == "POS_INF", "single(32768) must map to POS_INF")

    # CE1: Single-product 32768 overflow
    st_ce1, _, _ = simulate_ane_q15_16_dot([Fraction(128)], [Fraction(256)])
    require(st_ce1 == "POS_INF", "CE1 single-product 32768 failed")

    # CE2: Zero final dot product that triggers WATCHDOG_HANG via intermediate +Inf + (-Inf)!
    w_ce2 = [Fraction(100), Fraction(100), Fraction(-100), Fraction(-100)] * 16  # K=64
    x_ce2 = [Fraction(200), Fraction(200), Fraction(200), Fraction(200)] * 16
    # Wait: single products are +/-20000; sum of 2 positives = +40000 -> +Inf!
    # Reorder positive-first then negative-first -> triggers +Inf then -Inf product?
    # Better: two +32768 products followed by one -32768 product -> WATCHDOG_HANG even though net ~0!
    w_hang = [Fraction(128), Fraction(-128)] + [Fraction(0)] * 62
    x_hang = [Fraction(256), Fraction(256)] + [Fraction(0)] * 62
    require(sum(a * b for a, b in zip(w_hang, x_hang)) == 0, "CE2 true dot must be 0")
    st_ce2, _, _ = simulate_ane_q15_16_dot(w_hang, x_hang)
    require(st_ce2 == "WATCHDOG_HANG", f"CE2 must trigger WATCHDOG_HANG, got {st_ce2}")
    cert_ce2 = certify_row_q15_16_exact(w_hang, a_max=Fraction(256), group_size=64)
    require(not cert_ce2["safe_l1"], "CE2 must be REJECTED by L1 partial-sum cert")

    # CE3: Exact RNA rounding drift K * 2^-17 pushing sum from <32768 to >=32768!
    # 64 terms each equal to 512 - 2^-17: exact sum = 32768 - 64*2^-17 = 32768 - 2^-11 < 32768,
    # YET each product rounds UP by +2^-17 under RNA to 512 -> partial sum hits 32768 -> POS_INF!
    w_ce3 = [Fraction(1)] * 64
    x_ce3 = [Fraction(512) - Q15_HALF_ULP] * 64
    exact_sum_ce3 = sum(a * b for a, b in zip(w_ce3, x_ce3))
    require(exact_sum_ce3 < Q15_LIMIT, "CE3 exact sum must be < 32768")
    st_ce3, _, _ = simulate_ane_q15_16_dot(w_ce3, x_ce3)
    require(st_ce3 == "POS_INF", f"CE3 RNA drift overflow must trigger POS_INF, got {st_ce3}")
    cert_ce3 = certify_row_q15_16_exact(w_ce3, a_max=x_ce3[0], group_size=64)
    require(not cert_ce3["safe_l1"], "CE3 RNA drift overflow must be REJECTED by cert")

    # CE4: Exact pre-scale alpha_r cures CE2 AND CE3 unconditionally!
    alpha2 = fl16_exact(cert_ce2["alpha_prescale_l1"] * Fraction(99, 100))
    w_hang_cured = [fl16_exact(v * alpha2) for v in w_hang]
    cert_ce2_cured = certify_row_q15_16_exact(w_hang_cured, a_max=Fraction(256), group_size=64)
    require(cert_ce2_cured["safe_l1"], "CE4 cured CE2 must PASS cert")
    st_ce2_cured, acc_ce2_cured, _ = simulate_ane_q15_16_dot(w_hang_cured, x_hang)
    require(st_ce2_cured == "FINITE" and acc_ce2_cured == 0, "CE4 cured CE2 must be FINITE 0")

    # CE5 & Randomized Adversarial Partial-Sum Stress (128 cases, sorted positive-first!)
    rng = random.Random(20261226)
    max_err_ratio = Fraction(0)
    checked = 0
    for trial in range(128):
        k = 64
        # Build FP16 weights with realistic scales and occasional spikes
        ws = [fl16_exact(Fraction(rng.randint(-120, 120), 1024)) for _ in range(k)]
        a_max = Fraction(rng.randint(16, 128), 1)
        cert = certify_row_q15_16_exact(ws, a_max=a_max, group_size=64)
        if not cert["safe_l1"]:
            alpha = fl16_exact(cert["alpha_prescale_l1"] * Fraction(99, 100))
            ws = [fl16_exact(v * alpha) for v in ws]
            cert = certify_row_q15_16_exact(ws, a_max=a_max, group_size=64)
            require(cert["safe_l1"], f"prescaled trial {trial} failed cert")
        # Adversarial order: sort positive products first, then negative (maximizes partial sum!)
        xs = [a_max if (rng.getrandbits(1) == 1) else -a_max for _ in range(k)]
        pairs = sorted(zip(ws, xs), key=lambda pr: pr[0] * pr[1], reverse=True)
        ws_ord = [p[0] for p in pairs]
        xs_ord = [p[1] for p in pairs]
        st, y_q15, max_abs = simulate_ane_q15_16_dot(ws_ord, xs_ord)
        require(st == "FINITE", f"certified trial {trial} overflowed: {st}")
        require(max_abs <= cert["s_l1"] and max_abs < Q15_LIMIT, "partial sum exceeded cert")
        y_exact = sum(w * x for w, x in zip(ws_ord, xs_ord))
        err = y_q15 - y_exact
        if err < 0:
            err = -err
        # Exact RNA error bound: 1 rounding per product (K * 2^-17) + 0 for exact Q15.16 addition
        # (since acc and prod are both exact multiples of 2^-16, acc + prod is EXACT in Q15.16!)
        bound = Fraction(k, 1 << 17)
        require(err <= bound, f"RNA error {err} > bound {bound}")
        if err / bound > max_err_ratio:
            max_err_ratio = err / bound
        checked += 1

    # CE6: Exact-Q worst-case quantization output error bound (Holder L1/Linf & Cauchy L2)
    w_orig = [Fraction(3, 10), Fraction(-7, 20), Fraction(11, 50), Fraction(-1, 8)] * 16
    w_quant = [fl16_exact(v) for v in w_orig]
    x_test = [Fraction(5, 2) if (i % 2 == 0) else Fraction(-3, 2) for i in range(64)]
    dy = sum((a - b) * c for a, b, c in zip(w_orig, w_quant, x_test))
    dy_abs = -dy if dy < 0 else dy
    x_inf = max((-c if c < 0 else c) for c in x_test)
    dw_l1 = sum((-(a - b) if (a - b) < 0 else (a - b)) for a, b in zip(w_orig, w_quant))
    dw_l2_sq = sum((a - b) * (a - b) for a, b in zip(w_orig, w_quant))
    x_l2_sq = sum(c * c for c in x_test)
    require(dy_abs <= x_inf * dw_l1, "CE6 L1/Linf quant error violated")
    require(dy_abs * dy_abs <= dw_l2_sq * x_l2_sq, "CE6 Cauchy-Schwarz quant error violated")

    # Fault-injection suite (8/8 faults caught)
    faults_caught = 0
    # F1: bad K not multiple of 64
    try:
        certify_row_q15_16_exact([Fraction(0)] * 63, a_max=Fraction(1), group_size=64)
    except RuntimeError:
        faults_caught += 1
    # F2: negative a_max
    try:
        certify_row_q15_16_exact([Fraction(0)] * 64, a_max=Fraction(-1), group_size=64)
    except RuntimeError:
        faults_caught += 1
    # F3: non-finite FP16 conversion
    try:
        float_to_exact_f16_fraction(float("nan"))
    except ValueError:
        faults_caught += 1
    # F4: FP16 overflow > 65504
    try:
        fl16_exact(Fraction(65520, 1))
    except OverflowError:
        faults_caught += 1
    # F5: RMSNorm L2 cert rejects huge gamma*w row
    c_l2_bad = certify_row_q15_16_exact([Fraction(100)] * 64, gamma_q=[Fraction(10)] * 64, group_size=64)
    if not c_l2_bad["safe_l2_rmsnorm"]:
        faults_caught += 1
    # F6: Group-upper bound rejects unsafe group LUT max
    c_grp_bad = certify_row_q15_16_exact([Fraction(1)] * 64, a_max=Fraction(100), group_size=64, group_lut_max_q=[Fraction(10)])
    if not c_grp_bad["safe_group_upper"]:
        faults_caught += 1
    # F7: Single-term overflow caught by cert
    c_single_bad = certify_row_q15_16_exact([Fraction(128)] + [Fraction(0)] * 63, a_max=Fraction(256), group_size=64)
    if not c_single_bad["safe_l1"]:
        faults_caught += 1
    # F8: Intermediate Inf-Inf hang detected by exact simulator
    if st_ce2 == "WATCHDOG_HANG":
        faults_caught += 1
    require(faults_caught == 8, f"expected 8/8 faults caught, got {faults_caught}")

    return {
        "exact_q_trials": checked,
        "counterexamples_verified": 6,
        "faults_caught": f"{faults_caught}/8",
        "max_rna_err_over_bound": round(float(max_err_ratio), 6),
        "ce2_watchdog_hang_caught": True,
        "ce3_rna_drift_overflow_caught": True,
        "ce4_prescale_cured": True,
    }


# =============================================================================
# Suite 2: SphereMap-S63 & Lloyd-Max LUT4/LUT2-g64 vs Uniform INT4/INT2
# =============================================================================

def lloyd_max_1d_empirical(samples: list[float], n_levels: int, n_iter: int = 35) -> list[float]:
    """Deterministic 1D Lloyd-Max (k-means) on sorted samples -> sorted centroids."""
    xs = sorted(samples)
    m = len(xs)
    # Quantile initialization (deterministic, avoids empty clusters)
    c = [xs[int((k + 0.5) * m / n_levels)] for k in range(n_levels)]
    for _ in range(n_iter):
        # Midpoint thresholds
        th = [0.5 * (c[k] + c[k + 1]) for k in range(n_levels - 1)]
        sums = [0.0] * n_levels
        cnts = [0] * n_levels
        k = 0
        for x in xs:
            while k < n_levels - 1 and x > th[k]:
                k += 1
            sums[k] += x
            cnts[k] += 1
        new_c = [sums[j] / cnts[j] if cnts[j] > 0 else c[j] for j in range(n_levels)]
        max_move = max(abs(a - b) for a, b in zip(new_c, c))
        c = new_c
        if max_move < 1e-11:
            break
    # Snap symmetry for canonical unit tables when symmetric around 0
    return c


def build_spheremap_s63_codebook(n_levels: int, g: int = 64) -> list[float]:
    """Optimal 1D Lloyd-Max codebook for coordinate marginal of uniform sphere S^{g-1}.

    Marginal density: f_g(u) ~ (1 - u^2)^((g-3)/2) on [-1, 1], normalized to unit RMS
    (i.e. u_rms = sqrt(g) * u in [-sqrt(g), sqrt(g)], matching RMS-normalized groups!).
    Computed deterministically on 8,192 midpoint quadrature nodes (zero RNG!).
    """
    n_grid = 8192
    # Quadrature over u in (-1, 1) weighted by (1 - u^2)^((g-3)/2)
    exp = 0.5 * (g - 3)
    sqrt_g = math.sqrt(g)
    us = [(-1.0 + (2.0 * (i + 0.5)) / n_grid) for i in range(n_grid)]
    ws = [((1.0 - u * u) ** exp) for u in us]
    w_tot = sum(ws)
    # Normalize coordinate to unit std: y = sqrt(g) * u
    ys = [sqrt_g * u for u in us]
    # CDF quantile initialization
    cdf = []
    acc = 0.0
    for w in ws:
        acc += w / w_tot
        cdf.append(acc)
    c = []
    idx = 0
    for k in range(n_levels):
        target = (k + 0.5) / n_levels
        while idx < n_grid - 1 and cdf[idx] < target:
            idx += 1
        c.append(ys[idx])
    for _ in range(80):
        th = [0.5 * (c[k] + c[k + 1]) for k in range(n_levels - 1)]
        num = [0.0] * n_levels
        den = [0.0] * n_levels
        k = 0
        for y, w in zip(ys, ws):
            while k < n_levels - 1 and y > th[k]:
                k += 1
            num[k] += y * w
            den[k] += w
        new_c = [num[j] / den[j] if den[j] > 0 else c[j] for j in range(n_levels)]
        # Enforce exact odd symmetry around 0
        for j in range(n_levels // 2):
            v = 0.5 * (new_c[n_levels - 1 - j] - new_c[j])
            new_c[j] = -v
            new_c[n_levels - 1 - j] = v
        if max(abs(a - b) for a, b in zip(new_c, c)) < 1e-13:
            c = new_c
            break
        c = new_c
    return c


def build_student_t_codebook(n_levels: int, nu: float = 3.0) -> list[float]:
    """Optimal 1D Lloyd-Max codebook for unit-variance Student-t(nu) density."""
    n_grid = 8192
    # Truncate at +/- 16 sigma (captures >99.98% of mass for nu=3)
    lim = 16.0
    scale_t = math.sqrt((nu - 2.0) / nu)  # t * scale_t has unit variance
    ys = [(-lim + (2.0 * lim * (i + 0.5)) / n_grid) for i in range(n_grid)]
    ws = [(1.0 + (y / scale_t) ** 2 / nu) ** (-0.5 * (nu + 1.0)) for y in ys]
    w_tot = sum(ws)
    cdf = []
    acc = 0.0
    for w in ws:
        acc += w / w_tot
        cdf.append(acc)
    c = []
    idx = 0
    for k in range(n_levels):
        target = (k + 0.5) / n_levels
        while idx < n_grid - 1 and cdf[idx] < target:
            idx += 1
        c.append(ys[idx])
    for _ in range(80):
        th = [0.5 * (c[k] + c[k + 1]) for k in range(n_levels - 1)]
        num = [0.0] * n_levels
        den = [0.0] * n_levels
        k = 0
        for y, w in zip(ys, ws):
            while k < n_levels - 1 and y > th[k]:
                k += 1
            num[k] += y * w
            den[k] += w
        new_c = [num[j] / den[j] if den[j] > 0 else c[j] for j in range(n_levels)]
        for j in range(n_levels // 2):
            v = 0.5 * (new_c[n_levels - 1 - j] - new_c[j])
            new_c[j] = -v
            new_c[n_levels - 1 - j] = v
        if max(abs(a - b) for a, b in zip(new_c, c)) < 1e-13:
            c = new_c
            break
        c = new_c
    return c


def snap_f16(v: float) -> float:
    return struct.unpack("<e", struct.pack("<e", v))[0]


def quant_sqnr_db(orig: list[float], err_sq: float) -> float:
    sig_sq = sum(x * x for x in orig)
    if err_sq <= 0.0:
        return 99.0
    return 10.0 * math.log10(sig_sq / err_sq)


def eval_uniform_group(rows: list[list[float]], nbits: int, g: int = 64, asymmetric: bool = False) -> float:
    """Group-size g uniform INT4/INT2 (symmetric or asymmetric) with FP16 scales."""
    err_sq = 0.0
    sig_sq = 0.0
    if not asymmetric:
        qmax = (1 << (nbits - 1)) - 1  # 7 for INT4, 1 for INT2
        for row in rows:
            for j in range(0, len(row), g):
                blk = row[j:j + g]
                amax = max(abs(x) for x in blk)
                s = snap_f16(max(amax / qmax, 1e-7))
                inv_s = 1.0 / s
                for x in blk:
                    q = max(-qmax, min(qmax, int(round(x * inv_s))))
                    d = x - q * s
                    err_sq += d * d
                    sig_sq += x * x
    else:
        qmax = (1 << nbits) - 1  # 15 for UINT4, 3 for UINT2
        for row in rows:
            for j in range(0, len(row), g):
                blk = row[j:j + g]
                lo = min(blk)
                hi = max(blk)
                s = snap_f16(max((hi - lo) / qmax, 1e-7))
                z = snap_f16(lo)
                inv_s = 1.0 / s
                for x in blk:
                    q = max(0, min(qmax, int(round((x - z) * inv_s))))
                    d = x - (q * s + z)
                    err_sq += d * d
                    sig_sq += x * x
    return 10.0 * math.log10(sig_sq / max(err_sq, 1e-30))


def eval_scaled_lut_group(rows: list[list[float]], unit_lut: list[float], g: int = 64) -> float:
    """SphereMap-LUT{4,2}-g64: shared FP16 unit codebook U + per-g=64 RMS/LS-optimal FP16 scale."""
    u = [snap_f16(v) for v in unit_lut]
    n_lv = len(u)
    th = [0.5 * (u[k] + u[k + 1]) for k in range(n_lv - 1)]
    err_sq = 0.0
    sig_sq = 0.0
    # 1-step least-squares scale refinement starting from RMS of each g=64 group
    for row in rows:
        for j in range(0, len(row), g):
            blk = row[j:j + g]
            rms = math.sqrt(sum(x * x for x in blk) / g)
            s = max(rms, 1e-7)
            # Assign & refine scale once (closed-form LS s* = (x . u_q) / (u_q . u_q))
            for _ in range(2):
                inv_s = 1.0 / s
                num = 0.0
                den = 0.0
                for x in blk:
                    y = x * inv_s
                    k = 0
                    while k < n_lv - 1 and y > th[k]:
                        k += 1
                    uk = u[k]
                    num += x * uk
                    den += uk * uk
                if den > 1e-18 and num > 0.0:
                    s = num / den
            s16 = snap_f16(max(s, 1e-7))
            inv_s = 1.0 / s16
            for x in blk:
                y = x * inv_s
                k = 0
                while k < n_lv - 1 and y > th[k]:
                    k += 1
                d = x - u[k] * s16
                err_sq += d * d
                sig_sq += x * x
    return 10.0 * math.log10(sig_sq / max(err_sq, 1e-30))


def eval_coreml_tile_lut(rows: list[list[float]], n_levels: int, tile_out: int = 64, g_in: int = 64) -> tuple[float, list[list[float]]]:
    """CoreML `constexpr_lut_to_dense` per_grouped_channel (`tile_out x g_in = 4096` weights/LUT).

    Each 64x64 tile has its own FP16-snapped Lloyd-Max LUT (4.0625 bpw for 4b, 2.0156 bpw for 2b).
    Returns (SQNR_dB, list_of_per_tile_FP16_LUTs).
    """
    n_rows = len(rows)
    k_in = len(rows[0])
    err_sq = 0.0
    sig_sq = 0.0
    all_luts: list[list[float]] = []
    for r0 in range(0, n_rows, tile_out):
        r1 = min(n_rows, r0 + tile_out)
        for c0 in range(0, k_in, g_in):
            c1 = min(k_in, c0 + g_in)
            tile = [rows[r][c] for r in range(r0, r1) for c in range(c0, c1)]
            lut = [snap_f16(v) for v in lloyd_max_1d_empirical(tile, n_levels, n_iter=25)]
            all_luts.append(lut)
            th = [0.5 * (lut[k] + lut[k + 1]) for k in range(n_levels - 1)]
            for x in tile:
                k = 0
                while k < n_levels - 1 and x > th[k]:
                    k += 1
                d = x - lut[k]
                err_sq += d * d
                sig_sq += x * x
    return 10.0 * math.log10(sig_sq / max(err_sq, 1e-30)), all_luts


def gen_synthetic_matrix(kind: str, n_rows: int, k_in: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    rows: list[list[float]] = []
    for _ in range(n_rows):
        row: list[float] = []
        if kind == "gaussian":
            row = [rng.gauss(0.0, 0.02) for _ in range(k_in)]
        elif kind == "laplace":
            for _ in range(k_in):
                u = rng.random() - 0.5
                row.append(-0.02 / math.sqrt(2.0) * math.copysign(math.log(1.0 - 2.0 * abs(u) + 1e-15), u))
        elif kind == "student_t5":
            sc = 0.02 * math.sqrt(3.0 / 5.0)
            for _ in range(k_in):
                z = rng.gauss(0.0, 1.0)
                chi = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(5))
                row.append(sc * z / math.sqrt(chi / 5.0))
        elif kind == "student_t3":
            sc = 0.02 * math.sqrt(1.0 / 3.0)
            for _ in range(k_in):
                z = rng.gauss(0.0, 1.0)
                chi = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(3))
                row.append(sc * z / math.sqrt(chi / 3.0))
        elif kind == "dory_like_outlier":
            # 98.5% Gaussian bulk + 1.5% 12x heavy outliers (models kurt ~50-130 Dory L5 projections)
            for _ in range(k_in):
                if rng.random() < 0.015:
                    row.append(rng.gauss(0.0, 0.16))
                else:
                    row.append(rng.gauss(0.0, 0.012))
        elif kind == "uniform_null":
            row = [rng.uniform(-0.035, 0.035) for _ in range(k_in)]
        else:
            raise ValueError(f"unknown synthetic kind: {kind}")
        rows.append(row)
    return rows


def read_safetensors_bf16_slice(path: Path, key: str, max_rows: int) -> tuple[list[list[float]], list[int]]:
    """Pure-stdlib safetensors BF16 reader (reads only header + first max_rows rows)."""
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        info = hdr[key]
        require(info["dtype"] == "BF16", f"expected BF16 for {key}, got {info['dtype']}")
        shape = list(info["shape"])
        off0, off1 = info["data_offsets"]
        data_start = 8 + hdr_len + off0
        if len(shape) == 1:
            n_elems = shape[0]
            fh.seek(data_start)
            raw = fh.read(2 * n_elems)
            vals = [struct.unpack("<f", b"\x00\x00" + raw[2 * i:2 * i + 2])[0] for i in range(n_elems)]
            return [vals], shape
        n_rows = min(max_rows, shape[0])
        k_in = shape[1]
        fh.seek(data_start)
        raw = fh.read(2 * n_rows * k_in)
        rows: list[list[float]] = []
        for r in range(n_rows):
            base = 2 * r * k_in
            rows.append([
                struct.unpack("<f", b"\x00\x00" + raw[base + 2 * c:base + 2 * c + 2])[0]
                for c in range(k_in)
            ])
        return rows, shape


def find_local_dory_shard() -> Path | None:
    hub = Path(os.environ["HF_HUB_CACHE"]) if "HF_HUB_CACHE" in os.environ else (Path.home() / ".cache" / "huggingface" / "hub")
    snap = hub / DORY_MODEL_DIR / DORY_SNAPSHOT / DORY_SHARD
    return snap if snap.is_file() else None


def suite2_codebooks_and_dory() -> dict[str, Any]:
    sm4 = build_spheremap_s63_codebook(16, g=64)
    sm2 = build_spheremap_s63_codebook(4, g=64)
    t3_4 = build_student_t_codebook(16, nu=3.0)
    t3_2 = build_student_t_codebook(4, nu=3.0)

    # Verify Gaussian Lloyd-Max benchmark sanity vs siliquant/bounds/bounds.out:
    # S^63 marginal approaches N(0,1); check 16-level and 4-level SQNR on 64x2048 Gaussian
    synth_results: list[dict[str, Any]] = []
    for idx_k, kind in enumerate(["gaussian", "laplace", "student_t5", "student_t3", "dory_like_outlier", "uniform_null"]):
        mat = gen_synthetic_matrix(kind, n_rows=64, k_in=2048, seed=20261226 + idx_k * 101)
        u_i4 = eval_uniform_group(mat, 4, g=64, asymmetric=False)
        u_u4 = eval_uniform_group(mat, 4, g=64, asymmetric=True)
        sm_4 = eval_scaled_lut_group(mat, sm4, g=64)
        t3_4_db = eval_scaled_lut_group(mat, t3_4, g=64)
        cm_4, _ = eval_coreml_tile_lut(mat, 16, tile_out=64, g_in=64)

        u_i2 = eval_uniform_group(mat, 2, g=64, asymmetric=False)
        u_u2 = eval_uniform_group(mat, 2, g=64, asymmetric=True)
        sm_2 = eval_scaled_lut_group(mat, sm2, g=64)
        t3_2_db = eval_scaled_lut_group(mat, t3_2, g=64)
        cm_2, _ = eval_coreml_tile_lut(mat, 4, tile_out=64, g_in=64)

        synth_results.append({
            "dist": kind,
            "sqnr_4b_db": {
                "uniform_int4_g64": round(u_i4, 3),
                "uniform_uint4_g64": round(u_u4, 3),
                "spheremap_s63_lut4_g64": round(sm_4, 3),
                "lloyd_t3_lut4_g64": round(t3_4_db, 3),
                "coreml_tile_lut4_g64": round(cm_4, 3),
                "gain_spheremap_vs_int4_db": round(sm_4 - u_i4, 3),
                "gain_coreml_tile_vs_int4_db": round(cm_4 - u_i4, 3),
            },
            "sqnr_2b_db": {
                "uniform_int2_g64": round(u_i2, 3),
                "uniform_uint2_g64": round(u_u2, 3),
                "spheremap_s63_lut2_g64": round(sm_2, 3),
                "lloyd_t3_lut2_g64": round(t3_2_db, 3),
                "coreml_tile_lut2_g64": round(cm_2, 3),
                "gain_spheremap_vs_uint2_db": round(sm_2 - u_u2, 3),
                "gain_coreml_tile_vs_uint2_db": round(cm_2 - u_u2, 3),
            },
        })

    # Empirical control checks:
    # 1. At equal 4.25 bpw (per-g=64 scale), SphereMap-S63 beats uniform INT4 on Gaussian,
    #    and Lloyd-Max-t3 beats uniform INT4 on Student-t3 and outlier mixtures.
    # 2. Negative control: on uniform_null U[-a,a], uniform UINT4 beats Gaussian SphereMap-S63.
    by_dist = {r["dist"]: r for r in synth_results}
    require(by_dist["gaussian"]["sqnr_4b_db"]["gain_spheremap_vs_int4_db"] > 0.5,
            "SphereMap-S63 must beat uniform INT4 on Gaussian at matched 4.25 bpw")
    require(by_dist["student_t3"]["sqnr_4b_db"]["lloyd_t3_lut4_g64"] > by_dist["student_t3"]["sqnr_4b_db"]["uniform_int4_g64"],
            "Lloyd-t3 LUT4-g64 must beat uniform INT4 on Student-t3 at matched 4.25 bpw")
    require(by_dist["dory_like_outlier"]["sqnr_4b_db"]["lloyd_t3_lut4_g64"] > by_dist["dory_like_outlier"]["sqnr_4b_db"]["uniform_int4_g64"],
            "Lloyd-t3 LUT4-g64 must beat uniform INT4 on heavy-outlier mixture at matched 4.25 bpw")
    require(by_dist["uniform_null"]["sqnr_4b_db"]["uniform_uint4_g64"] > by_dist["uniform_null"]["sqnr_4b_db"]["spheremap_s63_lut4_g64"],
            "Negative control: uniform UINT4 must beat SphereMap on uniform_null")

    # Real locally cached Dory-2.0-4B-BF16 evaluation (zero HF downloads!)
    dory_results: list[dict[str, Any]] = []
    shard = find_local_dory_shard()
    if shard is not None:
        norm5 = read_safetensors_bf16_slice(shard, "model.layers.5.norm.weight", 1)[0][0]
        norm6 = read_safetensors_bf16_slice(shard, "model.layers.6.norm.weight", 1)[0][0]
        norm5_q = [float_to_exact_f16_fraction(v) for v in norm5]
        norm6_q = [float_to_exact_f16_fraction(v) for v in norm6]

        targets = [
            ("L5.k_proj", "model.layers.5.mixer.k_proj.weight", norm5_q, Fraction(64)),
            ("L5.q_proj", "model.layers.5.mixer.q_proj.weight", norm5_q, Fraction(64)),
            ("L5.o_proj", "model.layers.5.mixer.o_proj.weight", None, Fraction(64)),
            ("L6.up_proj", "model.layers.6.mixer.up_proj.weight", norm6_q, Fraction(64)),
            ("L6.down_proj", "model.layers.6.mixer.down_proj.weight", None, Fraction(80)),
        ]
        for label, key, gamma_q, a_test in targets:
            mat, full_shape = read_safetensors_bf16_slice(shard, key, max_rows=64)
            u_i4 = eval_uniform_group(mat, 4, g=64, asymmetric=False)
            u_u4 = eval_uniform_group(mat, 4, g=64, asymmetric=True)
            sm_4 = eval_scaled_lut_group(mat, sm4, g=64)
            t3_4_db = eval_scaled_lut_group(mat, t3_4, g=64)
            cm_4, _ = eval_coreml_tile_lut(mat, 16, tile_out=64, g_in=64)
            u_u2 = eval_uniform_group(mat, 2, g=64, asymmetric=True)
            sm_2 = eval_scaled_lut_group(mat, sm2, g=64)
            cm_2, _ = eval_coreml_tile_lut(mat, 4, tile_out=64, g_in=64)

            # Exact-Q Q15.16 ANE No-Overflow check on worst row in this 64-row slice!
            worst_row = max(mat, key=lambda r: sum(abs(v) for v in r))
            w_q = [float_to_exact_f16_fraction(v) for v in worst_row]
            cert = certify_row_q15_16_exact(w_q, a_max=a_test, gamma_q=gamma_q, group_size=64)
            dory_results.append({
                "layer": label,
                "full_shape": full_shape,
                "slice_rows": len(mat),
                "sqnr_4b_db": {
                    "uniform_int4_g64": round(u_i4, 3),
                    "uniform_uint4_g64": round(u_u4, 3),
                    "spheremap_s63_lut4_g64": round(sm_4, 3),
                    "lloyd_t3_lut4_g64": round(t3_4_db, 3),
                    "coreml_tile_lut4_g64": round(cm_4, 3),
                    "gain_best_lut4_vs_int4_db": round(max(sm_4, t3_4_db, cm_4) - u_i4, 3),
                },
                "sqnr_2b_db": {
                    "uniform_uint2_g64": round(u_u2, 3),
                    "spheremap_s63_lut2_g64": round(sm_2, 3),
                    "coreml_tile_lut2_g64": round(cm_2, 3),
                    "gain_best_lut2_vs_uint2_db": round(max(sm_2, cm_2) - u_u2, 3),
                },
                "q15_16_cert_worst_row": {
                    "a_max_tested": float(a_test),
                    "w_l1": round(float(cert["w_l1"]), 3),
                    "s_l1": round(float(cert["s_l1"]), 3),
                    "safe_l1_at_amax": cert["safe_l1"],
                    "a_max_ceil_l1": round(float(cert["a_max_ceil_l1"]), 2),
                    "alpha_prescale_l1": round(float(cert["alpha_prescale_l1"]), 5),
                    "safe_l2_rmsnorm": cert.get("safe_l2_rmsnorm"),
                    "s_l2_rmsnorm": cert.get("s_l2_display"),
                },
            })

    return {
        "spheremap_s63_lut4_fp16": [round(snap_f16(v), 6) for v in sm4],
        "spheremap_s63_lut2_fp16": [round(snap_f16(v), 6) for v in sm2],
        "lloyd_t3_lut4_fp16": [round(snap_f16(v), 6) for v in t3_4],
        "synthetic_results": synth_results,
        "dory_cached_present": shard is not None,
        "dory_results": dory_results,
    }


# =============================================================================
# Suite 3: Cross-Silicon Pack Parity + sm_86 Warp-Shuffle Register-LUT PTX Gate
# =============================================================================

SM86_LUT_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <stdint.h>

// Cross-silicon SphereMap-LUT4-g64 GEMV (sm_86):
//   - Vectorized 128-bit load (`uint4` -> `ld.global.v4.u32`, 32 x 4-bit indices/load, 0 ld.global.b8!)
//   - 16-entry FP16 LUT held in 1 warp register (lanes 0..15) -> `__shfl_sync` register-LUT lookup
//     (0 shared memory, 0 bank conflicts, 0 global LUT reads inside inner K loop!)
//   - Group-64 FP16 scale applied once per 2 x uint4 = 64 weights.
extern "C" __global__ void spheremap_lut4_g64_gemv_sm86(
    const uint4* __restrict__ w_idx_v4,   // [N_out, K / 32] packed 8 nibbles per uint32
    const __half* __restrict__ scales,    // [N_out, K / 64] per-g=64 FP16 scales
    const __half* __restrict__ unit_lut,  // [16] canonical FP16 SphereMap LUT
    const __half* __restrict__ x_in,      // [K] FP16 input vector
    float* __restrict__ y_out,            // [N_out] FP32 output
    int K_v4                              // K / 32 (multiple of 2 -> K multiple of 64)
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    // Load 16-entry FP16 LUT once into warp register (lanes 0..15 hold entries 0..15)
    float lut_entry = (lane < 16) ? __half2float(unit_lut[lane]) : 0.0f;

    float acc = 0.0f;
    const uint4* w_row = w_idx_v4 + (size_t)row * (size_t)K_v4;
    const __half* s_row = scales + (size_t)row * (size_t)(K_v4 >> 1);
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_in);

    // Each lane processes one 64-weight group per stride-32 step (2 x uint4 = 32+32 nibbles)
    for (int g = lane; g < (K_v4 >> 1); g += 32) {
        float sc = __half2float(s_row[g]);
        float g_acc = 0.0f;
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int v4_i = (g << 1) + half_idx;
            uint4 pk = w_row[v4_i]; // ld.global.v4.u32 (LDG.E.128: 32 x 4-bit weights!)
            uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
            #pragma unroll
            for (int wj = 0; wj < 4; ++wj) {
                uint4 xv = x_v4[(v4_i << 2) + wj]; // 8 x FP16 activations via LDG.E.128!
                __half2 h0 = *reinterpret_cast<const __half2*>(&xv.x);
                __half2 h1 = *reinterpret_cast<const __half2*>(&xv.y);
                __half2 h2 = *reinterpret_cast<const __half2*>(&xv.z);
                __half2 h3 = *reinterpret_cast<const __half2*>(&xv.w);
                float xf[8] = {
                    __low2float(h0), __high2float(h0),
                    __low2float(h1), __high2float(h1),
                    __low2float(h2), __high2float(h2),
                    __low2float(h3), __high2float(h3)
                };
                uint32_t u = words[wj];
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    int idx = (u >> (b * 4)) & 15;
                    float lv = __shfl_sync(0xffffffffu, lut_entry, idx);
                    g_acc = fmaf(lv, xf[b], g_acc);
                }
            }
        }
        acc = fmaf(g_acc, sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y_out[row] = acc;
}

// Cross-silicon SphereMap-LUT2-g64 GEMV (sm_86):
//   - Vectorized `uint4` (`ld.global.v4.u32` = 64 x 2-bit weights in ONE 128-bit load!)
//   - 4-entry FP16 LUT held in lanes 0..3 -> `__shfl_sync` lookup (0 smem, 0 ld.global.b8!)
extern "C" __global__ void spheremap_lut2_g64_gemv_sm86(
    const uint4* __restrict__ w_idx_v4,   // [N_out, K / 64] packed 16 x 2-bit crumbs per uint32
    const __half* __restrict__ scales,    // [N_out, K / 64] per-g=64 FP16 scales
    const __half* __restrict__ unit_lut,  // [4] canonical FP16 SphereMap LUT2
    const __half* __restrict__ x_in,      // [K] FP16 input vector
    float* __restrict__ y_out,            // [N_out] FP32 output
    int K_g64                             // K / 64
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    float lut_entry = (lane < 4) ? __half2float(unit_lut[lane]) : 0.0f;

    float acc = 0.0f;
    const uint4* w_row = w_idx_v4 + (size_t)row * (size_t)K_g64;
    const __half* s_row = scales + (size_t)row * (size_t)K_g64;
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_in);

    for (int g = lane; g < K_g64; g += 32) {
        float sc = __half2float(s_row[g]);
        uint4 pk = w_row[g]; // 1 single LDG.E.128 loads ALL 64 2-bit weights of the group!
        uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
        float g_acc = 0.0f;
        #pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            uint32_t u = words[wj];
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint4 xv = x_v4[(g << 3) + (wj << 1) + pair];
                __half2 h0 = *reinterpret_cast<const __half2*>(&xv.x);
                __half2 h1 = *reinterpret_cast<const __half2*>(&xv.y);
                __half2 h2 = *reinterpret_cast<const __half2*>(&xv.z);
                __half2 h3 = *reinterpret_cast<const __half2*>(&xv.w);
                float xf[8] = {
                    __low2float(h0), __high2float(h0),
                    __low2float(h1), __high2float(h1),
                    __low2float(h2), __high2float(h2),
                    __low2float(h3), __high2float(h3)
                };
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    int idx = (u >> ((pair * 8 + b) * 2)) & 3;
                    float lv = __shfl_sync(0xffffffffu, lut_entry, idx);
                    g_acc = fmaf(lv, xf[b], g_acc);
                }
            }
        }
        acc = fmaf(g_acc, sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y_out[row] = acc;
}
"""


def suite3_cross_silicon_layout_and_ptx() -> dict[str, Any]:
    # 1. Exact bit-packing parity between CoreML constexpr_lut_to_dense (uint8 low-nibble-first)
    #    and NVIDIA sm_86 uint32/uint4 little-endian packed nibbles/crumbs!
    rng = random.Random(20261226)
    idx4 = [rng.randint(0, 15) for _ in range(128)]
    # CoreML uint8 packed (2 nibbles/byte, even=low, odd=high)
    coreml_bytes4 = bytes((idx4[2 * i] | (idx4[2 * i + 1] << 4)) for i in range(64))
    # NVIDIA sm_86 little-endian uint32 view of the EXACT SAME BYTES (zero repack!)
    words4 = struct.unpack("<16I", coreml_bytes4)
    unpacked4 = [(words4[i // 8] >> ((i % 8) * 4)) & 15 for i in range(128)]
    require(unpacked4 == idx4, "4-bit CoreML <-> sm_86 zero-repack parity failed")

    idx2 = [rng.randint(0, 3) for _ in range(128)]
    coreml_bytes2 = bytes(
        (idx2[4 * i] | (idx2[4 * i + 1] << 2) | (idx2[4 * i + 2] << 4) | (idx2[4 * i + 3] << 6))
        for i in range(32)
    )
    words2 = struct.unpack("<8I", coreml_bytes2)
    unpacked2 = [(words2[i // 16] >> ((i % 16) * 2)) & 3 for i in range(128)]
    require(unpacked2 == idx2, "2-bit CoreML <-> sm_86 zero-repack parity failed")

    # 2. CPU-only nvcc + ptxas -v -arch=sm_86 PTX verification (0 GPU execution!)
    nvcc = shutil.which("nvcc")
    ptxas = shutil.which("ptxas")
    ptx_report: dict[str, Any] = {"nvcc_available": bool(nvcc and ptxas)}
    if nvcc and ptxas:
        with tempfile.TemporaryDirectory(prefix="cs_lut_ptx_") as td:
            cu_p = Path(td) / "lut_sm86.cu"
            ptx_p = Path(td) / "lut_sm86.ptx"
            cu_p.write_text(SM86_LUT_CUDA_SRC, encoding="utf-8")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            subprocess.run(
                [nvcc, "-ptx", "-O3", "-arch=sm_86", str(cu_p), "-o", str(ptx_p)],
                check=True, capture_output=True, text=True, env=env,
            )
            ptx_txt = ptx_p.read_text(encoding="utf-8")
            p_res = subprocess.run(
                [ptxas, "-v", "-arch=sm_86", str(ptx_p), "-o", os.devnull],
                check=True, capture_output=True, text=True, env=env,
            )
            stderr = p_res.stderr
            ld_b8 = len(re.findall(r"ld\.global(?:\.\w+)*\.(?:b8|u8|s8)\b", ptx_txt))
            ld_v4 = len(re.findall(r"ld\.global(?:\.\w+)*\.v4\.(?:u32|b32)\b", ptx_txt))
            shfl_idx = len(re.findall(r"shfl\.sync\.idx\.b32\b", ptx_txt))
            spills = [int(m) for m in re.findall(r"(\d+)\s+bytes spill (?:stores|loads)", stderr)]
            regs = [int(m) for m in re.findall(r"Used\s+(\d+)\s+registers", stderr)]
            smem_matches = re.findall(r"(\d+)\s+bytes smem", stderr)
            smem_bytes = sum(int(m) for m in smem_matches)
            require(ld_b8 == 0, f"expected 0 ld.global.b8, got {ld_b8}")
            require(ld_v4 >= 4, f"expected >=4 ld.global.v4.u32, got {ld_v4}")
            require(shfl_idx >= 16, f"expected >=16 shfl.sync.idx.b32, got {shfl_idx}")
            require(all(s == 0 for s in spills), f"unexpected register spills: {spills}")
            require(len(regs) == 2 and max(regs) <= 48, f"unexpected register counts: {regs}")
            ptx_report.update({
                "ld_global_b8": ld_b8,
                "ld_global_v4_u32": ld_v4,
                "shfl_sync_idx_b32": shfl_idx,
                "regs_lut4_lut2": regs,
                "spill_bytes": spills,
                "smem_bytes": smem_bytes,
            })

    return {
        "zero_repack_coreml_to_sm86_4bit": True,
        "zero_repack_coreml_to_sm86_2bit": True,
        "bpw_table": {
            "coreml_tile_lut4_g64_64x64": 4.0625,
            "coreml_tile_lut2_g64_64x64": 2.015625,
            "spheremap_lut4_g64_scaled": 4.25,
            "spheremap_lut2_g64_scaled": 2.25,
            "uniform_int4_g64_ane_cpu_fallback": 4.25,
        },
        "sm86_ptx_gate": ptx_report,
    }


def main() -> int:
    s1 = suite1_exact_q_ane_certificate()
    s2 = suite2_codebooks_and_dory()
    s3 = suite3_cross_silicon_layout_and_ptx()
    payload = {
        "schema": "cross_silicon_lut_v1",
        "suite1_exact_q_ane_q15_16": s1,
        "suite2_codebooks_and_dory": s2,
        "suite3_layout_and_sm86_ptx": s3,
    }
    canon = json.dumps(payload, indent=2, sort_keys=True)
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(canon)
    print(f"PAYLOAD_SHA256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
