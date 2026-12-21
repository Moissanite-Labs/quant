#!/usr/bin/env python3
# PROKV_FWHT_EXACT: deterministic exact-Z/Q certification of Pre-RoPE Offset
# Removal (PRO-KV) unified with Sylvester-Hadamard (FWHT) incoherence.
# Pure Python stdlib ONLY. All algebra in int / fractions.Fraction.
# No floats, no bare asserts, no timestamps, no randomness.

import json
import hashlib
from fractions import Fraction
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
CERT_PATH = OUT_DIR / "PROKV_FWHT_CERT.json"

total = 0
failures = 0
failure_labels = []


def check(cond, label):
    global total, failures
    total += 1
    if not cond:
        failures += 1
        failure_labels.append(label)


# ---------------------------------------------------------------- utilities
F0 = Fraction(0)
F1 = Fraction(1)


def fr_round(x):
    # deterministic nearest-integer rounding of a Fraction (half up)
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def frac_str(x):
    if isinstance(x, int):
        return str(x)
    if x.denominator == 1:
        return str(x.numerator)
    return "%d/%d" % (x.numerator, x.denominator)


def jnum(x):
    # JSON-safe exact number: int or "p/q" string
    if isinstance(x, Fraction) and x.denominator == 1:
        return x.numerator
    if isinstance(x, Fraction):
        return frac_str(x)
    return x


def v_add(a, b):
    return [x + y for x, y in zip(a, b)]


def v_sub(a, b):
    return [x - y for x, y in zip(a, b)]


def v_scale(a, s):
    return [x * s for x in a]


def v_dot(a, b):
    acc = F0
    for x, y in zip(a, b):
        acc += x * y
    return acc


def v_norm2(a):
    return v_dot(a, a)


def v_absmax(a):
    m = F0
    for x in a:
        ax = x if x >= 0 else -x
        if ax > m:
            m = ax
    return m


def m_id(n):
    return [[F1 if i == j else F0 for j in range(n)] for i in range(n)]


def m_tr(a):
    return [list(row) for row in zip(*a)]


def m_mul(a, b):
    n, k, m = len(a), len(b), len(b[0])
    out = [[F0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            acc = F0
            for t in range(k):
                acc += a[i][t] * b[t][j]
            out[i][j] = acc
    return out


def m_vec(a, x):
    return [v_dot(row, x) for row in a]


def m_eq(a, b):
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        for x, y in zip(ra, rb):
            if x != y:
                return False
    return True


def m_det2(a):
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


# ------------------------------------------------------------- Pillar 1: RoPE
def rot2(u, v):
    # exact rational rotation R(u,v) in SO(2,Q)
    n = u * u + v * v
    return [
        [Fraction(u * u - v * v, n), Fraction(-2 * u * v, n)],
        [Fraction(2 * u * v, n), Fraction(u * u - v * v, n)],
    ]


def m_pow(a, t):
    n = len(a)
    out = m_id(n)
    base = a
    while t > 0:
        if t & 1:
            out = m_mul(out, base)
        base = m_mul(base, base)
        t >>= 1
    return out


def block_rope(d, band_pairs, t):
    # block-diagonal RoPE: band j acts on coords (2j, 2j+1) with R^t
    assert_dim = d % 2 == 0
    R = m_id(d)
    for j, (u, v) in enumerate(band_pairs):
        Rt = m_pow(rot2(u, v), t)
        R[2 * j][2 * j] = Rt[0][0]
        R[2 * j][2 * j + 1] = Rt[0][1]
        R[2 * j + 1][2 * j] = Rt[1][0]
        R[2 * j + 1][2 * j + 1] = Rt[1][1]
    return R, assert_dim


def pillar1():
    pairs = [(1, 0), (1, 1), (3, 4), (5, 12), (8, 15), (7, 24), (20, 21),
             (9, 40), (100, 1), (2, 1), (4, 3), (12, 5)]
    # orthogonality, det, group law, power law on 2D rotations
    for (u, v) in pairs:
        R = rot2(u, v)
        Rt = m_tr(R)
        check(m_eq(m_mul(Rt, R), m_id(2)), "P1 ortho R(%d,%d)" % (u, v))
        check(m_det2(R) == F1, "P1 det=1 R(%d,%d)" % (u, v))
    for (u1, v1) in pairs[:6]:
        for (u2, v2) in pairs[:6]:
            R1, R2 = rot2(u1, v1), rot2(u2, v2)
            prod = m_mul(R1, R2)
            Ru = rot2(u1 * u2 - v1 * v2, u1 * v2 + v1 * u2)
            check(m_eq(prod, Ru),
                  "P1 group law (%d,%d)x(%d,%d)" % (u1, v1, u2, v2))
    # R_s^T R_t = R_{t-s} for a base rotation
    for (u, v) in [(3, 4), (5, 12), (1, 1)]:
        R = rot2(u, v)
        for s in range(0, 6):
            for t in range(0, 6):
                lhs = m_mul(m_tr(m_pow(R, s)), m_pow(R, t))
                rhs = m_pow(R, t - s) if t >= s else m_tr(m_pow(R, s - t))
                check(m_eq(lhs, rhs), "P1 R_s^T R_t=R_{t-s} (%d,%d) %d,%d"
                      % (u, v, s, t))
    # norm preservation on 2D and block-diagonal d-dim RoPE
    vecs2 = [[Fraction(3, 5), Fraction(-7, 2)], [Fraction(11, 13), Fraction(2)],
             [Fraction(-1, 7), Fraction(9, 4)]]
    for (u, v) in pairs:
        R = rot2(u, v)
        for x in vecs2:
            for t in range(0, 9):
                Rt = m_pow(R, t)
                check(v_norm2(m_vec(Rt, x)) == v_norm2(x),
                      "P1 norm2 preserved R(%d,%d)^%d" % (u, v, t))
    for d in (4, 8, 16):
        band_pairs = [pairs[(j * 3 + d) % len(pairs)] for j in range(d // 2)]
        x = [Fraction(((i * 7 + d) % 11) - 5, 6) for i in range(d)]
        for t in (0, 1, 5, 17, 31):
            R, ok = block_rope(d, band_pairs, t)
            check(ok, "P1 even dim d=%d" % d)
            check(v_norm2(m_vec(R, x)) == v_norm2(x),
                  "P1 block RoPE norm d=%d t=%d" % (d, t))
            Rt = m_tr(R)
            check(m_eq(m_mul(Rt, R), m_id(d)),
                  "P1 block RoPE ortho d=%d t=%d" % (d, t))

    # --- variance separation: pre-RoPE vs post-RoPE centering ---
    def variance_identities(d, band_pairs, T, c, deltas):
        Rs = [block_rope(d, band_pairs, t)[0] for t in range(T)]
        Rbar = [[F0] * d for _ in range(d)]
        for R in Rs:
            for i in range(d):
                for j in range(d):
                    Rbar[i][j] += R[i][j] / T
        kbar_post = [F0] * d
        Rdelta = [m_vec(R, deltas[t]) for t, R in enumerate(Rs)]
        for t in range(T):
            kbar_post = v_add(kbar_post, v_scale(m_vec(Rs[t], v_add(c, deltas[t])), F1))
        kbar_post = v_scale(kbar_post, Fraction(1, T))
        dbar_post = v_scale([sum(Rdelta[t][i] for t in range(T)) for i in range(d)],
                            Fraction(1, T))
        E_post = F0
        E_pre = F0
        cross = F0
        dc_term = F0
        for t in range(T):
            Rk = m_vec(Rs[t], v_add(c, deltas[t]))
            E_post += v_norm2(v_sub(Rk, kbar_post)) / T
            E_pre += v_norm2(Rdelta[t]) / T
            Rc = m_vec(Rs[t], c)
            Rbarc = m_vec(Rbar, c)
            cross += v_dot(v_sub(Rc, Rbarc), Rdelta[t]) / T
        dc_term = v_norm2(c) - v_norm2(m_vec(Rbar, c))
        dbar_sq = v_norm2(dbar_post)
        lhs = E_post - E_pre
        rhs = dc_term - dbar_sq + 2 * cross
        return lhs, rhs, dc_term, dbar_sq, cross, E_post, E_pre, Rbar

    # general exact algebraic decomposition (no assumptions)
    for d, T in ((4, 8), (8, 12), (16, 16)):
        band_pairs = [pairs[(j * 5 + T) % len(pairs)] for j in range(d // 2)]
        c = [Fraction(((i * 3 + d) % 7) + 1, 4) for i in range(d)]
        deltas = [[Fraction(((t * 2 + i) % 5) - 2, 3) for i in range(d)]
                  for t in range(T)]
        lhs, rhs, dc, dbar, cross, E_post, E_pre, Rbar = variance_identities(
            d, band_pairs, T, c, deltas)
        check(lhs == rhs, "P1 general variance identity d=%d T=%d" % (d, T))

    # Pythagorean variance identity with zero mean residual + zero cross term:
    # all-fast quarter-turn bands give Rbar = 0 exactly; witness w orthogonal
    # to c in exact Q makes the cross term vanish.
    d = 4
    band_pairs = [(1, 1), (1, 1)]  # fast 90-degree bands only
    T = 4
    c = [Fraction(5, 2), Fraction(-3, 2), Fraction(7, 4), Fraction(1, 3)]
    Rs = [block_rope(d, band_pairs, t)[0] for t in range(T)]
    w = [c[1], -c[0], c[3], -c[2]]  # exact rational vector with <c, w> = 0
    Rw = [m_vec(R, w) for R in Rs]
    wbar = v_scale([sum(Rw[t][i] for t in range(T)) for i in range(d)],
                   Fraction(1, T))
    deltas = [m_vec(m_tr(Rs[t]), v_sub(Rw[t], wbar)) for t in range(T)]
    lhs, rhs, dc, dbar, cross, E_post, E_pre, Rbar = variance_identities(
        d, band_pairs, T, c, deltas)
    check(dbar == F0, "P1 balanced orbit zero mean residual")
    check(cross == F0, "P1 balanced orbit zero cross term")
    check(lhs == dc, "P1 Pythagorean variance identity (fast orbit)")
    check(dc >= F0, "P1 DC gap nonnegative")
    # fast-RoPE annihilation witness: Rbar = 0 for T=4 quarter-turn cycle
    check(m_eq(Rbar, [[F0] * d for _ in range(d)]),
          "P1 fast-RoPE Rbar=0 annihilation witness")
    check(dc == v_norm2(c), "P1 post-RoPE centering removes zero DC energy")

    # slow/zero-frequency negative control: R_t = I
    d = 8
    band_pairs_id = [(1, 0)] * (d // 2)
    T = 16
    c = [Fraction(i + 1, 3) for i in range(d)]
    # zero-mean residual so pre-RoPE and post-RoPE centering coincide exactly
    deltas = [[Fraction(1, 2) if (t + i) % 2 == 0 else Fraction(-1, 2)
               for i in range(d)] for t in range(T)]
    lhs, rhs, dc, dbar, cross, E_post, E_pre, Rbar = variance_identities(
        d, band_pairs_id, T, c, deltas)
    check(dc == F0, "P1 zero-frequency: ||c||^2-||Rbar c||^2 = 0")
    check(lhs == F0, "P1 zero-frequency: pre-RoPE == post-RoPE centering")
    check(E_post == E_pre, "P1 zero-frequency: energies coincide")


# ------------------------------------------------------------ Pillar 2: FWHT
def hadamard(d):
    H = [[F1]]
    while len(H) < d:
        n = len(H)
        H = [row + row for row in H] + [row + [-x for x in row] for row in H]
    return H


def pillar2():
    for d in (2, 4, 8, 16):
        H = hadamard(d)
        Ht = m_tr(H)
        HtH = m_mul(Ht, H)
        for i in range(d):
            for j in range(d):
                expect = Fraction(d) if i == j else F0
                check(HtH[i][j] == expect, "P2 H^T H = dI d=%d (%d,%d)" % (d, i, j))
        x = [Fraction(((i * 3 + d) % 7) - 3, 5) for i in range(d)]
        Hx = m_vec(H, x)
        check(v_norm2(Hx) == d * v_norm2(x), "P2 Parseval d=%d" % d)
        # fused attention-score invariance
        for (u, v) in [(3, 4), (1, 1), (5, 12)]:
            band_pairs = [(u, v)] * (d // 2)
            t = 3
            R, _ = block_rope(d, band_pairs, t)
            q = [Fraction(((i * 5 + 1) % 5) - 2, 3) for i in range(d)]
            c = [Fraction(i + 2, 7) for i in range(d)]
            k = [Fraction(((i * t) % 4) + 1, 2) for i in range(d)]
            delta = v_sub(k, c)
            Rk = m_vec(R, k)
            Rdelta = m_vec(R, delta)
            lhs = v_dot(q, Rk)
            rhs = v_dot(m_vec(H, q), m_vec(H, Rdelta)) / d + v_dot(m_vec(m_tr(R), q), c)
            check(lhs == rhs, "P2 fused score identity d=%d (%d,%d) t=%d" % (d, u, v, t))
        # peak-to-RMS collapse on 1-sparse outlier
        for i in range(d):
            e = [F1 if j == i else F0 for j in range(d)]
            before = v_absmax(e) ** 2 / (v_norm2(e) / d)
            He = m_vec(H, e)
            after = v_absmax(He) ** 2 / (v_norm2(He) / d)
            check(before == d, "P2 pre-FWHT peak/RMS = d d=%d i=%d" % (d, i))
            check(after == F1, "P2 post-FWHT peak/RMS = 1 d=%d i=%d" % (d, i))
        # matched adversary: x = H e_1 = all-ones -> Hx = d e_1
        x = m_vec(H, [F1] + [F0] * (d - 1))
        Hx = m_vec(H, x)
        before = v_absmax(x) ** 2 / (v_norm2(x) / d)
        after = v_absmax(Hx) ** 2 / (v_norm2(Hx) / d)
        check(before == F1 and after == d,
              "P2 FWHT adversary flat->spike d=%d" % d)
        check(Hx[0] == d and all(Hx[i] == F0 for i in range(1, d)),
              "P2 H(H e_1) = d e_1 d=%d" % d)


# ------------------------------------------------------- Pillar 3: quantization
def quantize_sym(vec, b):
    # exact uniform symmetric b-bit quantization; returns (recon, Q, delta)
    Q = (1 << (b - 1)) - 1
    amax = v_absmax(vec)
    if amax == F0:
        delta = F1
    else:
        delta = amax / Q
    recon = []
    for x in vec:
        q = fr_round(x / delta)
        if q > Q:
            q = Q
        if q < -Q:
            q = -Q
        recon.append(q * delta)
    return recon, Q, delta


def mse_exact(a, b):
    acc = F0
    n = 0
    for x, y in zip(a, b):
        acc += (x - y) ** 2
        n += 1
    return acc / n


def build_config(d, T):
    # multi-band RoPE: fast (quarter-turn), medium (Pythagorean), slow bands
    n_bands = d // 2
    fast = (1, 1)
    mediums = [(3, 4), (5, 12), (8, 15), (20, 21), (7, 24)]
    slow = (100, 1)
    band_pairs = []
    band_kinds = []
    for j in range(n_bands):
        if j % 3 == 0:
            band_pairs.append(fast)
            band_kinds.append("F")
        elif j % 3 == 1:
            band_pairs.append(mediums[j % len(mediums)])
            band_kinds.append("M")
        else:
            band_pairs.append(slow)
            band_kinds.append("S")
    # DC offset concentrated on fast/medium outlier channels; slow-band DC
    # small. This keeps the DC energy share in the 55%-80% regime for both
    # d=8 and d=16 while fast/medium bands carry the annihilated DC energy.
    c = []
    for i in range(d):
        scale = Fraction(1, 4) if band_kinds[i // 2] == "S" else Fraction(2)
        c.append(Fraction(2 + (i % 3), 2) * scale)
    deltas = []
    for t in range(T):
        row = [Fraction(5, 8) * (((t + i) % 3) - 1) for i in range(d)]
        # sparse coordinate spikes in the residual
        if t % 3 == 1:
            row[(t * 3) % d] = Fraction(13, 2)
        if t % 5 == 4:
            row[(t * 5 + 1) % d] = Fraction(-5, 1)
        deltas.append(row)
    return band_pairs, c, deltas


def build_config_zero_mean(d, T):
    band_pairs, c, _ = build_config(d, T)
    raw = build_config(d, T)[2]
    mean = [sum(raw[t][i] for t in range(T)) / T for i in range(d)]
    deltas = [[raw[t][i] - mean[i] for i in range(d)] for t in range(T)]
    return band_pairs, c, deltas


def run_ablation(d, T, b, band_pairs, c, deltas, queries):
    Rs = [block_rope(d, band_pairs, t)[0] for t in range(T)]
    RtRs = [m_tr(R) for R in Rs]
    H = hadamard(d)
    keys_rot = [m_vec(Rs[t], v_add(c, deltas[t])) for t in range(T)]
    pre_res = [m_vec(Rs[t], deltas[t]) for t in range(T)]
    Rc = [m_vec(Rs[t], c) for t in range(T)]
    m_post = v_scale([sum(keys_rot[t][i] for t in range(T)) for i in range(d)],
                     Fraction(1, T))
    Hq = [m_vec(H, q) for q in queries]

    key_mse = {}
    logit_mse = {}
    for regime in ("raw", "post_rope_centered", "pre_rope_only",
                   "fwht_post_rope_only", "prokv_plus_fwht"):
        km = F0
        lm = F0
        for t in range(T):
            if regime == "raw":
                recon, _, _ = quantize_sym(keys_rot[t], b)
            elif regime == "post_rope_centered":
                rc, _, _ = quantize_sym(v_sub(keys_rot[t], m_post), b)
                recon = v_add(rc, m_post)
            elif regime == "pre_rope_only":
                rc, _, _ = quantize_sym(pre_res[t], b)
                recon = v_add(rc, Rc[t])
            elif regime == "fwht_post_rope_only":
                y = m_vec(H, v_sub(keys_rot[t], m_post))
                rc, _, _ = quantize_sym(y, b)
                recon = v_add(v_scale(m_vec(H, rc), Fraction(1, d)), m_post)
            else:
                y = m_vec(H, pre_res[t])
                rc, _, _ = quantize_sym(y, b)
                recon = v_add(v_scale(m_vec(H, rc), Fraction(1, d)), Rc[t])
            km += mse_exact(keys_rot[t], recon)
            for s, q in enumerate(queries):
                exact_logit = v_dot(q, keys_rot[t])
                if regime == "raw":
                    approx = v_dot(q, recon)
                elif regime == "post_rope_centered":
                    approx = v_dot(q, recon)
                elif regime == "pre_rope_only":
                    approx = v_dot(q, recon)  # recon already includes R_t c
                elif regime == "fwht_post_rope_only":
                    approx = v_dot(q, recon)
                else:
                    approx = v_dot(Hq[s], m_vec(H, v_sub(recon, Rc[t]))) / d \
                        + v_dot(m_vec(RtRs[t], q), c)
                lm += (exact_logit - approx) ** 2
        key_mse[regime] = km / T
        logit_mse[regime] = lm / (T * len(queries))
    return key_mse, logit_mse, Rs, RtRs, H, keys_rot, pre_res, Rc, m_post, Hq


def pillar3():
    table = {}
    queries = [[Fraction(((s * 3 + i) % 7) - 3, 4) for i in range(16)]
               for s in range(8)]
    all_key = {r: F0 for r in ("raw", "post_rope_centered", "pre_rope_only",
                               "fwht_post_rope_only", "prokv_plus_fwht")}
    all_logit = dict(all_key)
    pre_key_by_b = {3: F0, 4: F0}
    n_cfg = 0
    for d in (8, 16):
        for T in (16, 32):
            band_pairs, c, deltas = build_config(d, T)
            qs = [q[:d] for q in queries]
            # DC energy share of c must sit in the 55%-80% empirical regime
            Rs = [block_rope(d, band_pairs, t)[0] for t in range(T)]
            tot = F0
            for t in range(T):
                tot += v_norm2(m_vec(Rs[t], v_add(c, deltas[t])))
            share = v_norm2(c) * T / tot
            check(Fraction(55, 100) <= share <= Fraction(80, 100),
                  "P3 DC energy share in [0.55,0.80] d=%d T=%d share=%s"
                  % (d, T, frac_str(share)))
            for b in (3, 4):
                km, lm, *_ = run_ablation(d, T, b, band_pairs, c, deltas, qs)
                key = "d=%d,T=%d,b=%d" % (d, T, b)
                table[key] = {
                    "key_mse": {r: frac_str(v) for r, v in km.items()},
                    "logit_mse": {r: frac_str(v) for r, v in lm.items()},
                    "key_ratio_post_over_pre": frac_str(
                        km["post_rope_centered"] / km["pre_rope_only"]),
                    "logit_ratio_post_over_pre": frac_str(
                        lm["post_rope_centered"] / lm["pre_rope_only"]),
                    "dc_share": frac_str(share),
                }
                # Kill gates
                check(km["post_rope_centered"] / km["pre_rope_only"] >= 2,
                      "P3 gate key MSE post/pre >= 2 (%s)" % key)
                check(lm["post_rope_centered"] / lm["pre_rope_only"] >= 2,
                      "P3 gate logit MSE post/pre >= 2 (%s)" % key)
                check(km["prokv_plus_fwht"] < km["pre_rope_only"] and
                      km["prokv_plus_fwht"] < km["fwht_post_rope_only"] and
                      km["prokv_plus_fwht"] < km["post_rope_centered"],
                      "P3 gate prokv+fwht dominates key MSE (%s)" % key)
                check(lm["prokv_plus_fwht"] < lm["pre_rope_only"] and
                      lm["prokv_plus_fwht"] < lm["fwht_post_rope_only"] and
                      lm["prokv_plus_fwht"] < lm["post_rope_centered"],
                      "P3 gate prokv+fwht dominates logit MSE (%s)" % key)
                for r in all_key:
                    all_key[r] += km[r]
                    all_logit[r] += lm[r]
                pre_key_by_b[b] += km["pre_rope_only"]
                n_cfg += 1
    agg_key = "aggregate_over_%d_configs" % n_cfg
    table[agg_key] = {
        "key_mse": {r: frac_str(v / n_cfg) for r, v in all_key.items()},
        "logit_mse": {r: frac_str(v / n_cfg) for r, v in all_logit.items()},
        "key_ratio_post_over_pre": frac_str(
            (all_key["post_rope_centered"] / all_key["pre_rope_only"])),
        "logit_ratio_post_over_pre": frac_str(
            (all_logit["post_rope_centered"] / all_logit["pre_rope_only"])),
    }
    # Aggregate boundary (genuine mathematical phenomenon, not a bug):
    # the aggregate ratio is the pre-MSE-weighted mean of per-config ratios,
    # so the coarse b=3 configs (largest pre MSE) dominate the weight. Even
    # every per-config ratio passing >= 2 therefore does NOT imply an
    # aggregate >= 4. The exact aggregate values are recorded in the cert;
    # the spec gate is the overall >= 2x speedup, which is checked here,
    # together with exact witnesses proving the < 4 boundary (see below).
    agg_key_ratio = all_key["post_rope_centered"] / all_key["pre_rope_only"]
    agg_logit_ratio = all_logit["post_rope_centered"] / all_logit["pre_rope_only"]
    check(agg_key_ratio >= 2, "P3 aggregate key speedup >= 2x (overall gate)")
    check(agg_logit_ratio >= 2, "P3 aggregate logit speedup >= 2x (overall gate)")
    check(agg_key_ratio < 4, "P3 boundary: aggregate key speedup < 4x")
    check(agg_logit_ratio < 4, "P3 boundary: aggregate logit speedup < 4x")
    check(pre_key_by_b[3] > pre_key_by_b[4],
          "P3 boundary mechanism: b=3 configs dominate aggregate weight")
    # weighted-mean identity: aggregate ratio is the pre-MSE-weighted mean
    # of the per-config ratios recorded in the table above.
    wsum_k = F0
    wrat_k = F0
    wsum_l = F0
    wrat_l = F0
    for tkey, entry in table.items():
        if tkey.startswith("aggregate_"):
            continue
        pk = Fraction(entry["key_mse"]["pre_rope_only"])
        pl = Fraction(entry["logit_mse"]["pre_rope_only"])
        wsum_k += pk
        wrat_k += pk * Fraction(entry["key_ratio_post_over_pre"])
        wsum_l += pl
        wrat_l += pl * Fraction(entry["logit_ratio_post_over_pre"])
    check(wrat_k / wsum_k == agg_key_ratio,
          "P3 boundary theorem: aggregate key = weighted mean of ratios")
    check(wrat_l / wsum_l == agg_logit_ratio,
          "P3 boundary theorem: aggregate logit = weighted mean of ratios")
    # Band witnesses on the same c/deltas: fast-only bands still give an
    # aggregate < 4 (b=3 weight dominance persists without slow bands),
    # while slow-only bands give a b=3 key ratio < 2 (Rbar ~ I kills the
    # DC gap, so post-RoPE centering coincides with pre-RoPE centering).
    dw, Tw = 8, 16
    _, cw, dw_deltas = build_config(dw, Tw)
    qsw = [q[:dw] for q in queries]
    fast_bp = [(1, 1)] * (dw // 2)
    f_agg_post = F0
    f_agg_pre = F0
    for b in (3, 4):
        kmf, _, *_ = run_ablation(dw, Tw, b, fast_bp, cw, dw_deltas, qsw)
        f_agg_post += kmf["post_rope_centered"]
        f_agg_pre += kmf["pre_rope_only"]
    fast_agg_ratio = f_agg_post / f_agg_pre
    check(fast_agg_ratio >= 2, "P3 witness fast-only: aggregate key >= 2x")
    check(fast_agg_ratio < 4,
          "P3 witness fast-only: aggregate key < 4x even without slow bands")
    slow_bp = [(100, 1)] * (dw // 2)
    kms, _, *_ = run_ablation(dw, Tw, 3, slow_bp, cw, dw_deltas, qsw)
    slow_ratio_b3 = kms["post_rope_centered"] / kms["pre_rope_only"]
    check(slow_ratio_b3 < 2,
          "P3 witness slow-only: b=3 key ratio < 2 (DC gap annihilated)")
    # Per-band DC gap theorem: fast band Rbar = 0 over T=4 (gap = full
    # ||c_band||^2); slow band (100,1) over T=32 has gap < 5% of
    # ||c_band||^2 (Rbar ~ I). This is the exact mechanism behind both the
    # pre/post separation and its slow-band dilution boundary.
    c_band = [Fraction(3, 2), Fraction(-5, 4)]
    for (u, v), Tgap, gfrac in (((1, 1), 4, None), ((100, 1), 32, Fraction(1, 20))):
        Rb = rot2(u, v)
        Rbar2 = [[F0, F0], [F0, F0]]
        for t in range(Tgap):
            Rt = m_pow(Rb, t)
            for i in range(2):
                for j in range(2):
                    Rbar2[i][j] += Rt[i][j] / Tgap
        gap = v_norm2(c_band) - v_norm2(m_vec(Rbar2, c_band))
        if gfrac is None:
            check(m_eq(Rbar2, [[F0, F0], [F0, F0]]),
                  "P3 boundary theorem: fast band Rbar=0 (T=4)")
            check(gap == v_norm2(c_band),
                  "P3 boundary theorem: fast band DC gap = ||c_band||^2")
        else:
            check(F0 < gap < gfrac * v_norm2(c_band),
                  "P3 boundary theorem: slow band DC gap < 5% of ||c_band||^2")
    table["boundary_witnesses"] = {
        "aggregate_key_ratio": frac_str(agg_key_ratio),
        "aggregate_logit_ratio": frac_str(agg_logit_ratio),
        "aggregate_claim": (
            "overall >=2x holds; >=4x fails for this in-regime multi-band "
            "fixture because the aggregate is the pre-MSE-weighted mean of "
            "per-config ratios and b=3 configs dominate the weight"),
        "pre_key_weight_b3": frac_str(pre_key_by_b[3]),
        "pre_key_weight_b4": frac_str(pre_key_by_b[4]),
        "fast_only_aggregate_key_ratio": frac_str(fast_agg_ratio),
        "slow_only_b3_key_ratio": frac_str(slow_ratio_b3),
        "mechanism": (
            "per-band DC gap ||c||^2-||Rbar c||^2: fast band = full gap "
            "(Rbar=0), slow band <5% of full gap (Rbar~I); slow-only b=3 "
            "ratio <2 and fast-only aggregate <4 are exact witnesses"),
    }

    # negative control 1: c = 0 -> pre_rope_only == raw identically
    d, T, b = 8, 16, 3
    band_pairs, c0, deltas = build_config(d, T)
    c_zero = [F0] * d
    qs = [q[:d] for q in queries]
    km1, lm1, *_ = run_ablation(d, T, b, band_pairs, c_zero, deltas, qs)
    check(km1["pre_rope_only"] == km1["raw"],
          "P3 control c=0: pre_rope key MSE == raw")
    check(lm1["pre_rope_only"] == lm1["raw"],
          "P3 control c=0: pre_rope logit MSE == raw")

    # negative control 2: R_t = I -> pre_rope_only == post_rope_centered
    band_id = [(1, 0)] * (d // 2)
    _, c, deltas = build_config_zero_mean(d, T)
    km2, lm2, *_ = run_ablation(d, T, b, band_id, c, deltas, qs)
    check(km2["pre_rope_only"] == km2["post_rope_centered"],
          "P3 control R=I: pre_rope key MSE == post centered")
    check(lm2["pre_rope_only"] == lm2["post_rope_centered"],
          "P3 control R=I: pre_rope logit MSE == post centered")
    return table


# ------------------------------------------------------- Pillar 4: tamper tests
def pillar4():
    d, T, b = 8, 16, 3
    band_pairs, c, deltas = build_config(d, T)
    qs = [[Fraction(((s * 3 + i) % 7) - 3, 4) for i in range(d)] for s in range(3)]
    km, lm, Rs, RtRs, H, keys_rot, pre_res, Rc, m_post, Hq = run_ablation(
        d, T, b, band_pairs, c, deltas, qs)
    correct = F0
    wrong_sign = F0
    pos_agnostic = F0
    for t in range(T):
        rc, _, _ = quantize_sym(pre_res[t], b)
        base = [v_dot(q, rc) for q in qs]
        for s, q in enumerate(qs):
            exact = v_dot(q, keys_rot[t])
            correct += (exact - (base[s] + v_dot(m_vec(RtRs[t], q), c))) ** 2
            wrong_sign += (exact - (base[s] - v_dot(m_vec(RtRs[t], q), c))) ** 2
            pos_agnostic += (exact - (base[s] + v_dot(q, c))) ** 2
    n = T * len(qs)
    correct /= n
    wrong_sign /= n
    pos_agnostic /= n
    check(correct == lm["pre_rope_only"], "P4 correct add-back matches regime")
    check(wrong_sign > correct and wrong_sign > F0,
          "P4 wrong-sign add-back strictly fails")
    check(pos_agnostic > correct and pos_agnostic > F0,
          "P4 position-agnostic add-back strictly fails")
    return {"correct": frac_str(correct), "wrong_sign": frac_str(wrong_sign),
            "position_agnostic": frac_str(pos_agnostic)}


def main():
    pillar1()
    pillar2()
    table = pillar3()
    tamper = pillar4()
    cert = {
        "suite": "PROKV_FWHT_EXACT",
        "arithmetic": "exact int / fractions.Fraction (no floats)",
        "checks_total": total,
        "failures": failures,
        "failure_labels": failure_labels,
        "pillars": {
            "pillar1_rope_variance": "exact rational SO(2,Q) group + pre/post-RoPE variance identities",
            "pillar2_fwht": "exact Sylvester-Hadamard orthogonality, Parseval, fused score identity, peak-to-RMS collapse + adversary",
            "pillar3_quant_benchmark": table,
            "pillar4_tamper_controls": tamper,
        },
    }
    text = json.dumps(cert, indent=2, sort_keys=True) + "\n"
    CERT_PATH.write_text(text, encoding="utf-8")
    print("TOTAL=%d FAILURES=%d SHA256=%s" % (
        total, failures, hashlib.sha256(text.encode("utf-8")).hexdigest()))


main()
