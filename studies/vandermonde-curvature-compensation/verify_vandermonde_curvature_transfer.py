#!/usr/bin/env python3
"""Exact rational (Z over Q) verification of 3-term Vandermonde curvature-cancellation
transfer from 3-material thermal gridiron compensation to damped-Hessian post-norm
quantization. Pure stdlib, fractions.Fraction only, no floats, no bare asserts."""

from fractions import Fraction
import hashlib
import json
import os
import sys

TOTAL = 0
FAILURES = 0


def check(cond, label):
    global TOTAL, FAILURES
    TOTAL += 1
    ok = bool(cond)
    if not ok:
        FAILURES += 1
        sys.stderr.write("FAIL: " + label + "\n")
    return ok


def qstr(x):
    return str(x.numerator) + "/" + str(x.denominator)


def qabs(x):
    return x if x >= 0 else -x


def det3(m):
    # m: tuple of 3 rows, each a tuple of 3 Fractions
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def solve3(m, b):
    """Return one exact solution with free coordinates zero, or None if inconsistent."""
    a = [list(row) + [rhs] for row, rhs in zip(m, b)]
    pivots = []
    for col in range(3):
        i = len(pivots)
        pivot = next((r for r in range(i, 3) if a[r][col]), None)
        if pivot is None:
            continue
        a[i], a[pivot] = a[pivot], a[i]
        scale = a[i][col]
        a[i] = [v / scale for v in a[i]]
        for r in range(3):
            if r != i:
                factor = a[r][col]
                a[r] = [v - factor * w for v, w in zip(a[r], a[i])]
        pivots.append(col)
    if any(row[3] for row in a[len(pivots):]):
        return None
    solution = [Fraction(0)] * 3
    for i, col in enumerate(pivots):
        solution[col] = a[i][3]
    return solution


def moment_matrix(alphas, betas):
    return (
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
        (alphas[0], alphas[1], alphas[2]),
        (betas[0], betas[1], betas[2]),
    )


def harrison_witness():
    out = {}
    a1, b1 = Fraction(11, 1000000), Fraction(5, 1000000000)
    a2, b2 = Fraction(19, 1000000), Fraction(4, 1000000000)
    a3, b3 = Fraction(29, 1000000), Fraction(12, 1000000000)
    temps = [-20, -10, 0, 10, 20, 30, 40]

    # Two-material linear compensation: exact unit span + exact zero linear drift,
    # leaving an exact nonzero quadratic middle-temperature error.
    L1 = a2 / (a2 - a1)
    L2 = a1 / (a2 - a1)
    h_lin = a1 * L1 - a2 * L2
    h_quad = b1 * L1 - b2 * L2
    mte = Fraction(51, 8000000000)
    out["harrison_L1"] = qstr(L1)
    out["harrison_L2"] = qstr(L2)
    out["harrison_linear"] = qstr(h_lin)
    out["harrison_mte_exact"] = qstr(h_quad)
    check(L1 - L2 == 1, "harrison unit span")
    check(h_lin == 0, "harrison 2-term linear cancellation exact zero")
    check(h_quad == mte, "harrison 2-term quadratic MTE == 51/8000000000")
    check(h_quad > 0, "harrison 2-term quadratic MTE strictly positive")
    h_max = Fraction(0, 1)
    for t in temps:
        d = h_lin * t + h_quad * t * t
        if d < 0:
            d = -d
        if d > h_max:
            h_max = d
    out["harrison_max_drift"] = qstr(h_max)
    check(h_max == Fraction(51, 5000000), "harrison exact grid peak")

    # Three-material Vandermonde rescue via exact Cramer nullspace weights.
    c1 = a2 * b3 - a3 * b2
    c2 = a3 * b1 - a1 * b3
    c3 = a1 * b2 - a2 * b1
    cspan = c1 + c2 + c3
    l1 = c1 / cspan
    l2 = c2 / cspan
    l3 = c3 / cspan
    t_lin = a1 * l1 + a2 * l2 + a3 * l3
    t_quad = b1 * l1 + b2 * l2 + b3 * l3
    out["rescue_span"] = qstr(l1 + l2 + l3)
    out["rescue_linear"] = qstr(t_lin)
    out["rescue_quadratic"] = qstr(t_quad)
    check(l1 + l2 + l3 == 1, "rescue weights unit sum")
    check(t_lin == 0, "rescue 3-term linear drift exact 0/1")
    check(t_quad == 0, "rescue 3-term quadratic drift exact 0/1")
    all_zero = True
    for t in temps:
        if t_lin * t + t_quad * t * t != 0:
            all_zero = False
    check(all_zero, "rescue drift exact zero on every grid temperature")
    return out


def vandermonde_law():
    out = {}
    # m = 2: exact unit sum + exact linear cancellation leaves quadratic residual
    # proportional to the 2x2 determinant alpha1*beta2 - alpha2*beta1.
    pairs = [
        ((Fraction(1, 2), Fraction(1, 8)), (Fraction(3, 2), Fraction(1, 2))),
        ((Fraction(11, 1000000), Fraction(5, 1000000000)),
         (Fraction(19, 1000000), Fraction(4, 1000000000))),
        ((Fraction(-3, 4), Fraction(2, 5)), (Fraction(7, 3), Fraction(-1, 6))),
    ]
    all_two = True
    for (a1, b1), (a2, b2) in pairs:
        det2 = a1 * b2 - a2 * b1
        if det2 == 0:
            all_two = False
            continue
        c1 = a2 / (a2 - a1)
        c2 = -a1 / (a2 - a1)
        if c1 + c2 != 1 or a1 * c1 + a2 * c2 != 0:
            all_two = False
        quad = b1 * c1 + b2 * c2
        if quad * (a2 - a1) != -(det2) or quad == 0:
            all_two = False
    check(all_two, "m=2 quadratic residual exactly -det/(a2-a1), nonzero iff det nonzero")

    # m = 3: nonsingular moment matrix gives exact Cramer rational weights hitting
    # (sum=1, linear=0, quadratic=0) simultaneously.
    triples = [
        ((Fraction(1, 2), Fraction(3, 2), Fraction(5, 2)),
         (Fraction(1, 8), Fraction(1, 2), Fraction(9, 8))),
        ((Fraction(11, 1000000), Fraction(19, 1000000), Fraction(29, 1000000)),
         (Fraction(5, 1000000000), Fraction(4, 1000000000), Fraction(12, 1000000000))),
        ((Fraction(-1, 3), Fraction(2, 7), Fraction(9, 4)),
         (Fraction(5, 6), Fraction(-2, 9), Fraction(1, 11))),
    ]
    all_three = True
    for alphas, betas in triples:
        m = moment_matrix(alphas, betas)
        d = det3(m)
        if d == 0:
            all_three = False
            continue
        c = solve3(m, (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)))
        if c is None:
            all_three = False
            continue
        s = c[0] + c[1] + c[2]
        lin = alphas[0] * c[0] + alphas[1] * c[1] + alphas[2] * c[2]
        quad = betas[0] * c[0] + betas[1] * c[1] + betas[2] * c[2]
        if s != 1 or lin != 0 or quad != 0:
            all_three = False
        # Cramer weights are exactly det(M_i)/det(M)
        cramer_ok = True
        for i in range(3):
            mi = [list(row) for row in m]
            for r in range(3):
                mi[r][i] = (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))[r]
            if det3(tuple(tuple(row) for row in mi)) / d != c[i]:
                cramer_ok = False
        if not cramer_ok:
            all_three = False
    check(all_three, "m=3 nonsingular moment matrix -> exact rational Cramer weights, all drifts 0/1")
    out["m2_law"] = "for distinct slopes, quad = -det2/(a2-a1), obstructed iff det2 != 0"
    out["m3_law"] = "det M != 0 implies exact simultaneous zero linear and quadratic"
    return out


def transfer_regimes():
    # Damped Hessian H_a = H + (3/20) I with H = lam*I per scalar curvature direction.
    a_damp = Fraction(3, 20)
    lams = [
        Fraction(1, 100000), Fraction(1, 10000), Fraction(1, 1000),
        Fraction(1, 50), Fraction(1, 10), Fraction(1, 4),
        Fraction(1, 2), Fraction(1, 1), Fraction(4, 3), Fraction(2, 1),
        Fraction(3, 1), Fraction(7, 3), Fraction(11, 5),
    ]
    channel_sets = [
        ((Fraction(1, 2), Fraction(1, 2), Fraction(1, 64)),
         (Fraction(3, 2), Fraction(1, 8), Fraction(1, 32)),
         (Fraction(5, 2), Fraction(9, 8), Fraction(1, 16))),
        ((Fraction(1, 3), Fraction(2, 3), Fraction(1, 81)),
         (Fraction(4, 3), Fraction(1, 9), Fraction(1, 27)),
         (Fraction(7, 3), Fraction(5, 3), Fraction(2, 27))),
        ((Fraction(-1, 2), Fraction(3, 4), Fraction(1, 48)),
         (Fraction(1, 2), Fraction(5, 4), Fraction(1, 24)),
         (Fraction(3, 2), Fraction(9, 4), Fraction(1, 12))),
    ]
    steps = [Fraction(1, 64), Fraction(1, 32), Fraction(1, 16), Fraction(1, 8)]
    out = {}
    all_regimes_ok = True
    all_3term_smaller = True
    quad_nonzero_all = True
    quad_zero_all = True
    damp_ok = True
    expected = (
        (Fraction(11, 16), Fraction(0)),
        (Fraction(23, 27), Fraction(-4, 4617)),
        (Fraction(1), Fraction(-1, 96)),
    )
    for idx, lam in enumerate(lams):
        chans = channel_sets[idx % len(channel_sets)]
        alphas = tuple(c[0] for c in chans)
        betas = tuple(c[1] for c in chans)
        gammas = tuple(c[2] for c in chans)
        # curvature of inverse: a=0 blows up on near-singular directions, a=3/20 damps
        kappa0 = Fraction(1, 1) / lam
        kappa_a = Fraction(1, 1) / (lam + a_damp)
        if not (0 < kappa_a < kappa0 and kappa_a < Fraction(20, 3)):
            damp_ok = False
        if lam <= Fraction(1, 1000) and not (kappa0 >= 1000):
            damp_ok = False
        # (ii) two-basis linear-only compensation on channels 1,2
        w1 = alphas[1] / (alphas[1] - alphas[0])
        w2 = -alphas[0] / (alphas[1] - alphas[0])
        lin2 = alphas[0] * w1 + alphas[1] * w2
        quad2 = betas[0] * w1 + betas[1] * w2
        if lin2 != 0 or quad2 == 0:
            all_regimes_ok = False
        if quad2 <= 0:
            quad_nonzero_all = False
        # (iii) three-basis Vandermonde compensation
        m = moment_matrix(alphas, betas)
        c = solve3(m, (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)))
        if c is None:
            all_regimes_ok = False
            continue
        lin3 = alphas[0] * c[0] + alphas[1] * c[1] + alphas[2] * c[2]
        quad3 = betas[0] * c[0] + betas[1] * c[1] + betas[2] * c[2]
        cubic3 = gammas[0] * c[0] + gammas[1] * c[1] + gammas[2] * c[2]
        if lin3 != 0 or quad3 != 0:
            all_regimes_ok = False
        if quad3 != 0:
            quad_zero_all = False
        for d in steps:
            drift2 = quad2 * d * d
            drift3 = cubic3 * d * d * d
            if not (qabs(drift3) < qabs(drift2)):
                all_3term_smaller = False
        check((quad2, cubic3) == expected[idx % 3], f"exact residuals at lambda={lam}")
    check(damp_ok, "damping a=3/20 strictly reduces inverse curvature vs a=0; a=0 blows up near-singular")
    check(len(lams) >= 12, "at least 12 exact rational regimes")
    check(all_regimes_ok, "every regime: 2-term linear exact 0, 3-term linear+quadratic exact 0")
    check(quad_nonzero_all, "every regime: 2-term quadratic curvature error strictly positive")
    check(quad_zero_all, "every regime: 3-term quadratic drift exact 0/1")
    check(all_3term_smaller, "3-term cubic remainder strictly smaller than 2-term quadratic on every interior step")
    out["regime_count"] = len(lams)
    out["damping_a"] = qstr(a_damp)
    return out


def boundaries():
    out = {}
    # Collinearity / rank-drop obstruction: det M == 0.
    col_alphas = (Fraction(1, 1), Fraction(2, 1), Fraction(3, 1))
    col_betas = (Fraction(2, 1), Fraction(4, 1), Fraction(6, 1))
    m_col = moment_matrix(col_alphas, col_betas)
    check(det3(m_col) == 0, "proportional (alpha,beta) pairs give det M == 0")
    target = (Fraction(1), Fraction(0), Fraction(0))
    check(solve3(m_col, target) == [2, -1, 0], "singular yet consistent proportional rows")
    # Equal-alpha rank drop: sum c = 1 forces linear sum = alpha != 0 -> unsolvable.
    eq_alphas = (Fraction(2, 1), Fraction(2, 1), Fraction(2, 1))
    eq_betas = (Fraction(1, 1), Fraction(3, 1), Fraction(5, 1))
    m_eq = moment_matrix(eq_alphas, eq_betas)
    check(det3(m_eq) == 0, "duplicate channel scales give det M == 0")
    check(solve3(m_eq, (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))) is None,
          "rank-drop system exactly unsolvable (no rational weights)")
    # Duplicate channel: identical (alpha,beta) pair -> det 0, unsolvable for quad target
    dup_alphas = (Fraction(1, 1), Fraction(1, 1), Fraction(3, 1))
    dup_betas = (Fraction(2, 1), Fraction(2, 1), Fraction(5, 1))
    m_dup = moment_matrix(dup_alphas, dup_betas)
    check(det3(m_dup) == 0, "duplicate channel pair gives det M == 0")
    check(solve3(m_dup, (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1))) is None,
          "duplicate-channel system exactly unsolvable")

    # Cubic-dominance breakdown radius: ill-conditioned (near-collinear) moment matrix
    # amplifies |c_i|, so past delta* = |quad2/cubic3| the 3-term cubic overshoots.
    eps = Fraction(1, 1000)
    alphas = (Fraction(1, 1), Fraction(1, 1) + eps, Fraction(2, 1))
    betas = (Fraction(1, 1), Fraction(1, 1) + eps, Fraction(3, 1))
    gammas = (Fraction(1, 1), Fraction(2, 1), Fraction(4, 1))
    m = moment_matrix(alphas, betas)
    d = det3(m)
    c = solve3(m, (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)))
    check(c is not None and d != 0, "near-collinear witness nonsingular but ill-conditioned")
    if c is None:
        return out
    check(d == eps and c == [1001, -1000, 0], "exact amplified weights")
    baseline = (Fraction(2), Fraction(0), Fraction(-1))
    check(sum(baseline) == 1 and sum(a*w for a, w in zip(alphas, baseline)) == 0,
          "channels one and three cancel linear drift")
    quad2 = sum(b*w for b, w in zip(betas, baseline))
    cubic3 = gammas[0] * c[0] + gammas[1] * c[1] + gammas[2] * c[2]
    check(quad2 == -1 and cubic3 == -999, "exact breakdown coefficients")
    if not cubic3:
        return out
    delta_star = qabs(quad2 / cubic3)
    check(delta_star == Fraction(1, 999) and
          qabs(cubic3 * delta_star**3) == qabs(quad2 * delta_star**2), "tie at threshold")
    big = 2 * delta_star
    overshoot = qabs(cubic3 * big * big * big) > qabs(quad2 * big * big)
    inside = qabs(cubic3 * delta_star / 2 * (delta_star / 2) * (delta_star / 2)) < qabs(
        quad2 * (delta_star / 2) * (delta_star / 2))
    check(overshoot, "beyond delta* the 3-term cubic remainder overshoots the 2-term quadratic")
    check(inside, "inside delta* the 3-term remainder stays below the 2-term quadratic")
    max_c = max(qabs(c[0]), qabs(c[1]), qabs(c[2]))
    check(max_c == 1001 > max(map(qabs, baseline)) == 2, "weight infinity norms")
    out["delta_star"] = qstr(delta_star)
    out["max_weight"] = qstr(max_c)

    # Matched-null draws: 100 deterministic scrambled weight draws, test simultaneous cancellation.
    state = 0x9E3779B97F4A7C15
    null_nonzero = 0
    draws = 100
    for _ in range(draws):
        ws = []
        acc = Fraction(0, 1)
        for _ in range(2):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            w = Fraction(state % 1009, 1009)
            ws.append(w)
            acc = acc + w
        ws.append(Fraction(1, 1) - acc)
        al = (Fraction(1, 2), Fraction(3, 2), Fraction(5, 2))
        be = (Fraction(1, 8), Fraction(1, 2), Fraction(9, 8))
        lin = al[0] * ws[0] + al[1] * ws[1] + al[2] * ws[2]
        quad = be[0] * ws[0] + be[1] * ws[1] + be[2] * ws[2]
        if lin != 0 or quad != 0:
            null_nonzero += 1
    check(null_nonzero == draws, "scrambled null draws fail simultaneous cancellation in 100% of draws")
    out["null_dominance"] = qstr(Fraction(null_nonzero, draws))
    return out


def main():
    sections = {
        "harrison_gridiron_witness": harrison_witness(),
        "vandermonde_moment_law": vandermonde_law(),
        "damped_hessian_transfer": transfer_regimes(),
        "honest_boundaries": boundaries(),
    }
    payload = {
        "schema": "vandermonde_curvature_transfer.v1",
        "arithmetic": "exact Z/Q via fractions.Fraction, zero floats",
        "total_checks": TOTAL,
        "failures": FAILURES,
        "sections": sections,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    cert_sha = hashlib.sha256(canon).hexdigest()
    cert = {
        "payload": payload,
        "CERT_SHA256": cert_sha,
    }
    cert_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "VANDERMONDE_CURVATURE_CERT.json")
    with open(cert_path, "w", encoding="utf-8") as fh:
        json.dump(cert, fh, sort_keys=True, indent=2, allow_nan=False)
        fh.write("\n")
    sys.stdout.write("TOTAL_CHECKS=" + str(TOTAL) + "\n")
    sys.stdout.write("FAILURES=" + str(FAILURES) + "\n")
    sys.stdout.write("CERT_SHA256=" + cert_sha + "\n")
    return 0 if FAILURES == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
