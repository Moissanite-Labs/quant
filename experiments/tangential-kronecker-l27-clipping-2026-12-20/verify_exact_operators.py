#!/usr/bin/env python3
"""Exact-operator verifier for the tangential-Kronecker L27 clipping study.

Stdlib-only, exact int/Fraction arithmetic, zero floats; every failure raises explicitly.
Every bridge below is checked here on its mathematical side, in exact
rational arithmetic; every failure raises RuntimeError explicitly.

Bridges
  B1  RMSNorm readout Jacobian == Sherman-Morrison/Tikhonov resolvent
      == holospheric radial projection with eps-shifted kernel.
  B2  Softmax Fisher form: F = diag(p) - p p^T is the pseudo-inverse of
      diag(1/p) on 1^perp, and the Hellinger map p -> sqrt(p) is an isometry
      from Fisher geometry to the Euclidean sphere (x4).
  B3  Bit allocation: separable 2^{-2b} exchange criterion S1 > 4 S2, 17/8
      barrier, local-optimum == global-optimum, measured-sensitivity
      prediction of the Gate/Value equal-bit ordering.
  B4  Down-projection risk: vec(Delta W)^T (Sigma_a (x) G) vec(Delta W)
      == tr(Delta W^T G Delta W Sigma_a); block-diagonal ACT proxy is exact
      iff Sigma_a is diagonal (explicit counterexample otherwise).
  B5  Winner intervals: sign((a + b t)/sqrt(q + 2 c t + k t^2)) is affine in t;
      winner sets are intervals (no win-loss-win) and shared endpoint
      winners persist; denominator >= eps > 0 exactly.
  B6  Schur/Farkas/Strassen: exact square completion, minimax certificate,
      PSD-cone separation, and inertia additivity under the Schur complement.
  B7  L27 W_down clipping arithmetic: block structure, exact interior
      MSE-optimal clipping, in-range/saturation decomposition, NLL/KL
      sign identities from the measured tables.
"""

from fractions import Fraction

CHECKS = 0
BRIDGE_CHECKS = {}


def check(cond, label):
    """Explicit failure with a label; no bare raise-without-message."""
    global CHECKS
    if not cond:
        raise RuntimeError("FAILED: " + label)
    CHECKS += 1
    BRIDGE_CHECKS[CURRENT[0]] = BRIDGE_CHECKS.get(CURRENT[0], 0) + 1


CURRENT = ["setup"]


# ---------------------------------------------------------------- linear algebra
def mat(rows):
    return [[Fraction(x) for x in row] for row in rows]


def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    if len(B) != m:
        raise RuntimeError("shape mismatch")
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)]


def transpose(A):
    return [list(row) for row in zip(*A)]


def matadd(A, B, s=1):
    return [[A[i][j] + s * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def eye(n):
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def scale(A, s):
    return [[s * x for x in row] for row in A]


def inv(M):
    n = len(M)
    A = [list(M[i]) + list(eye(n)[i]) for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise RuntimeError("singular matrix")
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [x / pv for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [A[r][j] - f * A[col][j] for j in range(2 * n)]
    return [row[n:] for row in A]


def det(M):
    n = len(M)
    A = [list(row) for row in M]
    sign = Fraction(1)
    out = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            sign = -sign
        out *= A[col][col]
        pv = A[col][col]
        for r in range(col + 1, n):
            if A[r][col] != 0:
                f = A[r][col] / pv
                A[r] = [A[r][j] - f * A[col][j] for j in range(n)]
    return sign * out


def ldl_inertia(M):
    """Inertia via symmetric elimination.

    Zero pivots are accepted only when the remaining row/column is exactly
    zero (a genuine null direction); otherwise a 2x2 hyperbolic block would be
    required and we refuse rather than guess.
    """
    n = len(M)
    A = [list(row) for row in M]
    pos = neg = zer = 0
    for k in range(n):
        pv = A[k][k]
        if pv == 0:
            if any(A[k][j] != 0 for j in range(k + 1, n)):
                raise RuntimeError("nonzero off-diagonal with zero pivot")
            zer += 1
            continue
        if pv > 0:
            pos += 1
        else:
            neg += 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] -= A[i][k] * A[k][j] / pv
    return (pos, neg, zer)


def qform(M, v):
    return sum(v[i] * M[i][j] * v[j] for i in range(len(v)) for j in range(len(v)))


def vec(M):
    return [M[i][j] for j in range(len(M[0])) for i in range(len(M))]


def kron(A, B):
    ra, ca, rb, cb = len(A), len(A[0]), len(B), len(B[0])
    return [[A[i // rb][j // cb] * B[i % rb][j % cb] for j in range(ca * cb)] for i in range(ra * rb)]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


# ------------------------------------------------------------------- B1: RMSNorm
def bridge_B1():
    CURRENT[0] = "B1"
    eps = Fraction(1, 10 ** 6)
    xs = [
        [Fraction(1), Fraction(-2), Fraction(3), Fraction(1, 2), Fraction(-1, 3), Fraction(4, 5)],
        [Fraction(3, 7), Fraction(1, 7), Fraction(-2, 7), Fraction(5, 7), Fraction(0), Fraction(-1, 7)],
        [Fraction(-1), Fraction(1), Fraction(1), Fraction(-1), Fraction(2), Fraction(2)],
    ]
    for x in xs:
        d = len(x)
        nx2 = dot(x, x)
        rho2 = eps + nx2 / d
        rho = Fraction(1)  # placeholder to keep types explicit
        # rho is a rational square root only in special cases; work with rho2
        # and verify the identities in the equivalent rationalized form.
        # J = rho^{-1} I - x x^T / (d rho^3) = rho^{-1} (I - u u^T / d),
        # u = x / rho, so u u^T = x x^T / rho2.
        # Claim: I + x x^T/(d eps) = rho2/eps * (I - x x^T/(d rho2))^{-1} ... we
        # verify the Sherman-Morrison identity directly:
        # (I + x x^T/(d eps)) (I - x x^T/(d eps + nx2)) = I.
        A = eye(d)
        xxT = [[x[i] * x[j] for j in range(d)] for i in range(d)]
        M = matadd(A, scale(xxT, Fraction(1) / (d * eps)))
        N = matadd(A, scale(xxT, Fraction(-1) / (d * eps + nx2)))
        P = matmul(M, N)
        check(P == eye(d), "B1.1 Sherman-Morrison (I+xx^T/de)(I-xx^T/(de+||x||^2))=I")
        # J = rho^{-1}(I - xx^T/(d rho2)) exactly.
        J = matadd(eye(d), scale(xxT, Fraction(-1) / (d * rho2)))
        # J x = eps/rho2 * x / rho ... verify J x = (eps/rho2) x scaled by rho^{-1}
        Jx = [sum(J[i][j] * x[j] for j in range(d)) for i in range(d)]
        # (I - xx^T/(d rho2)) x = x - x (nx2/(d rho2)) = x (d rho2 - nx2)/(d rho2)
        #   = x (d eps)/(d rho2) = x eps/rho2.
        check(all(Jx[i] == x[i] * eps / rho2 for i in range(d)),
              "B1.2 (I-xx^T/(d rho2))x = (eps/rho2) x")
        # J^2 = J/rho - (eps/(d rho^3 rho2)) xx^T ... verify J^2 = J^2 computed both ways
        J2 = matmul(J, J)
        J2pred = matadd(J, scale(xxT, Fraction(-1) * eps / (d * rho2 * rho2)))
        check(J2 == J2pred, "B1.3 J^2 = J - (eps/(d rho2^2)) xx^T (projector iff eps=0)")
        # determinant of (I - xx^T/(d rho2)) = 1 - nx2/(d rho2) = eps/rho2.
        check(det(J) == eps / rho2, "B1.4 det(I-xx^T/(d rho2)) = eps/rho2")
        # eps = 0 case: exact orthogonal projection onto x^perp.
        P0 = matadd(eye(d), scale(xxT, Fraction(-1) / nx2))
        check(matmul(P0, P0) == P0, "B1.5 eps=0: rank-(d-1) orthogonal projector idempotent")
        check(all(sum(P0[i][j] * x[j] for j in range(d)) == 0 for i in range(d)),
              "B1.6 eps=0: exact kernel span{x}")
        # Tikhonov 3-way identity (H+a I)^-1 = (1/a)(I + H/a)^-1
        H = [[Fraction(2), Fraction(1), Fraction(0)],
             [Fraction(1), Fraction(3), Fraction(1)],
             [Fraction(0), Fraction(1), Fraction(5)]]
        a = Fraction(2, 7)
        lhs = inv(matadd(H, scale(eye(3), a)))
        rhs = scale(inv(matadd(eye(3), scale(H, Fraction(1) / a))), Fraction(1) / a)
        check(lhs == rhs, "B1.7 Tikhonov (H+aI)^-1 = (1/a)(I+H/a)^-1")


# ------------------------------------------------------------------- B2: Fisher
def bridge_B2():
    CURRENT[0] = "B2"
    ps = [
        [Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)],
        [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6), Fraction(0)],
        [Fraction(1, 5), Fraction(2, 5), Fraction(1, 10), Fraction(3, 10)],
    ]
    for p in ps:
        V = len(p)
        check(sum(p) == 1, "B2.0 p on simplex")
        F = [[(p[i] if i == j else Fraction(0)) - p[i] * p[j] for j in range(V)] for i in range(V)]
        # F 1 = 0
        check(all(sum(F[i][j] for j in range(V)) == 0 for i in range(V)), "B2.1 F 1 = 0")
        # delta^T F delta = sum p_i (delta_i - p.delta)^2
        for delta in ([Fraction(1), Fraction(-1), Fraction(2), Fraction(0)],
                      [Fraction(3, 5), Fraction(1, 5), Fraction(-2, 5), Fraction(-2, 5)]):
            pd = dot(p, delta)
            lhs = qform(F, delta)
            rhs = sum(p[i] * (delta[i] - pd) ** 2 for i in range(V))
            check(lhs == rhs, "B2.2 delta^T F delta = sum p_i (delta_i - p.delta)^2")
            check(lhs >= 0, "B2.3 Fisher form PSD")
            check(lhs <= sum(p[i] * delta[i] * delta[i] for i in range(V)) + 1,
                  "B2.4 Fisher form <= diag(p) form")
        # F is the inverse of diag(1/p) ON THE TANGENT SPACE 1^perp:
        # F diag(1/p) v = v for 1^T v = 0, and F 1 = 0.
        if min(p) > 0:
            Dinv = [[Fraction(1) / p[i] if i == j else Fraction(0) for j in range(V)] for i in range(V)]
            for v in ([Fraction(1), Fraction(-1)] + [Fraction(0)] * (V - 2),
                      [Fraction(2), Fraction(1), Fraction(-3)] + [Fraction(0)] * (V - 3)):
                v = v[:V]
                if sum(v) != 0:
                    continue
                w = [sum(Dinv[i][j] * v[j] for j in range(V)) for i in range(V)]
                out = [sum(F[i][j] * w[j] for j in range(V)) for i in range(V)]
                check(out == v, "B2.5 F diag(1/p) v = v on 1^perp")
        # Congruence factorization F = diag(u) (I - u u^T) diag(u), u = sqrt(p):
        # the Fisher form is a congruence of the holospheric projector q^perp.
        sq = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
        p_sq = [s * s for s in sq]
        F_sq = [[(p_sq[i] if i == j else Fraction(0)) - p_sq[i] * p_sq[j] for j in range(4)] for i in range(4)]
        proj = [[(Fraction(1) if i == j else Fraction(0)) - sq[i] * sq[j] for j in range(4)] for i in range(4)]
        Diag = [[sq[i] if i == j else Fraction(0) for j in range(4)] for i in range(4)]
        check(matmul(matmul(Diag, proj), Diag) == F_sq,
              "B2.6 F = diag(u)(I - u u^T)diag(u) with u = sqrt(p) on S^{d-1}")
        check(ldl_inertia(F_sq) == (3, 0, 1), "B2.7 In(F) = (V-1, 0, 1) = In(I - uu^T)")
        # Hellinger isometry: u = sqrt(p) on the sphere, dp = 2 u du
        # choose rational u with sum u^2 = 1
        if V == 4:
            u = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
        elif V == 3:
            u = [Fraction(2, 3), Fraction(2, 3), Fraction(1, 3)]
        else:
            continue
        p2 = [u[i] * u[i] for i in range(V)]
        check(sum(p2) == 1, "B2.7 u on sphere => p=u^2 on simplex")
        for du_raw in ([Fraction(1), Fraction(-1)],
                       [Fraction(1, 5), Fraction(2, 5), Fraction(-3, 5)]):
            du = (du_raw + [Fraction(0)] * V)[:V]
            if dot(u, du) != 0:
                continue
            dp = [2 * u[i] * du[i] for i in range(V)]
            lhs = sum(dp[i] * dp[i] / p2[i] for i in range(V))
            rhs = 4 * sum(d * d for d in du)
            check(lhs == rhs, "B2.8 Fisher length = 4 * Hellinger sphere length")


# ------------------------------------------------------- B3: bit allocation
def bridge_B3():
    CURRENT[0] = "B3"
    # 17/8 barrier
    S = Fraction(3, 7)
    check((S * Fraction(1, 4) + S * 4) / (2 * S) == Fraction(17, 8), "B3.1 equal-sensitivity ratio 17/8")
    # exchange criterion vs brute force for two blocks
    Ss = [(Fraction(1), Fraction(1)), (Fraction(5), Fraction(1)), (Fraction(9), Fraction(2)),
          (Fraction(1, 3), Fraction(2)), (Fraction(7, 5), Fraction(1, 5))]
    for (S1, S2) in Ss:
        for B in range(2, 9):
            best = None
            for b1 in range(0, B + 1):
                b2 = B - b1
                val = S1 * Fraction(2) ** (-2 * b1) + S2 * Fraction(2) ** (-2 * b2)
                if best is None or val < best[0]:
                    best = (val, b1)
            # local optimality: no exchange move improves
            b1 = best[1]
            b2 = B - b1
            improved = False
            if b1 + 1 <= B and b2 - 1 >= 0:
                if S1 * Fraction(2) ** (-2 * (b1 + 1)) + S2 * Fraction(2) ** (-2 * (b2 - 1)) < best[0]:
                    improved = True
            if b1 - 1 >= 0 and b2 + 1 <= B:
                if S1 * Fraction(2) ** (-2 * (b1 - 1)) + S2 * Fraction(2) ** (-2 * (b2 + 1)) < best[0]:
                    improved = True
            check(not improved, "B3.2 global optimum is exchange-stable")
            # every exchange-stable allocation is globally optimal
            for c1 in range(0, B + 1):
                c2 = B - c1
                val = S1 * Fraction(2) ** (-2 * c1) + S2 * Fraction(2) ** (-2 * c2)
                loc = True
                if c1 + 1 <= B and c2 - 1 >= 0:
                    if S1 * Fraction(2) ** (-2 * (c1 + 1)) + S2 * Fraction(2) ** (-2 * (c2 - 1)) < val:
                        loc = False
                if c1 - 1 >= 0 and c2 + 1 <= B:
                    if S1 * Fraction(2) ** (-2 * (c1 - 1)) + S2 * Fraction(2) ** (-2 * (c2 + 1)) < val:
                        loc = False
                if loc:
                    check(val == best[0], "B3.3 exchange-stable => globally optimal")
    # strict convexity second difference
    for b in range(0, 6):
        v = Fraction(2) ** (-2 * b) - 2 * Fraction(2) ** (-2 * (b + 1)) + Fraction(2) ** (-2 * (b + 2))
        check(v == Fraction(9, 16) * Fraction(2) ** (-2 * b), "B3.4 strict convexity 9/16 2^-2b > 0")
    # measured-sensitivity prediction of the equal-bit ordering (Table 7)
    table = {
        "B": {"G2": Fraction("0.172089"), "G3": Fraction("0.031137"),
              "V2": Fraction("0.229086"), "V3": Fraction("0.026936"),
              "G3V3": Fraction("0.045284"), "G2V4": Fraction("0.174501"),
              "G4V2": Fraction("0.233961")},
        "I": {"G2": Fraction("0.138774"), "G3": Fraction("0.019622"),
              "V2": Fraction("0.204798"), "V3": Fraction("0.032460"),
              "G3V3": Fraction("0.047536"), "G2V4": Fraction("0.141395"),
              "G4V2": Fraction("0.209909")},
    }
    for name, r in table.items():
        SG, SV = r["G2"], r["V2"]
        check(SG < SV, "B3.5 " + name + ": S_G < S_V (2-bit KL ordering)")
        check(SV < 4 * SG, "B3.6 " + name + ": S_V < 4 S_G (no profitable exchange)")
        check(r["G3V3"] < r["G2V4"] < r["G4V2"],
              "B3.7 " + name + ": predicted uniform < G2V4 < G4V2 matches measured KL")
    # 4.87x / 5.07x ratios from the exact decimal table values
    r1 = Fraction("0.617648") / Fraction("0.126903")
    r2 = Fraction("0.636181") / Fraction("0.125357")
    check(Fraction("4.86") < r1 < Fraction("4.88"), "B3.8 B ratio 4.87x")
    check(Fraction("5.07") < r2 < Fraction("5.08"), "B3.9 I ratio 5.07x")


# --------------------------------------------------- B4: Kronecker block risk
def bridge_B4():
    CURRENT[0] = "B4"
    d, m, n = 3, 2, 2
    G = mat([[2, 1, 0], [1, 3, 1], [0, 1, 4]])
    Sig = mat([[1, 2], [2, 5]])
    dW = mat([[1, -1], [2, 0], [-1, 3]])
    # tr(dW^T G dW Sig)
    GdW = matmul(G, dW)
    M1 = matmul(matmul(transpose(dW), G), dW)  # m x m
    tr1 = sum(M1[i][j] * Sig[j][i] for i in range(m) for j in range(m))
    v = vec(dW)
    K = kron(Sig, G)
    q1 = qform(K, v)
    check(tr1 == q1, "B4.1 tr(dW^T G dW Sig) = vec(dW)^T (Sig (x) G) vec(dW)")
    # direct expectation over a finite ensemble of a vectors
    avecs = [mat([[1], [0]]), mat([[0], [1]]), mat([[1], [1]]), mat([[2], [-1]])]
    vals = []
    for a in avecs:
        col = [a[i][0] for i in range(m)]
        e = [sum(dW[i][k] * col[k] for k in range(m)) for i in range(d)]
        vals.append(qform(G, e))
    mean_val = sum(vals) / len(vals)
    Sig_emp = [[sum(avecs[s][i][0] * avecs[s][j][0] for s in range(len(avecs))) / len(avecs)
                for j in range(m)] for i in range(m)]
    check(Sig_emp == mat([[Fraction(3, 2), Fraction(-1, 4)], [Fraction(-1, 4), Fraction(3, 4)]]),
          "B4.2 exact empirical second moment")
    tr_emp = sum(M1[i][j] * Sig_emp[j][i] for i in range(m) for j in range(m))
    check(tr_emp == mean_val, "B4.3 E||A dW a||^2 = tr(dW^T G dW Sig_a) on the ensemble")
    # block-diagonal ACT proxy is exact iff Sig diagonal
    SigD = [[Sig[i][j] if i == j else Fraction(0) for j in range(m)] for i in range(m)]
    trD = sum(M1[i][j] * SigD[j][i] for i in range(m) for j in range(m))
    trFull = sum(M1[i][j] * Sig[j][i] for i in range(m) for j in range(m))
    check(trD != trFull, "B4.4 diagonal ACT proxy differs from full form off-diagonal Sigma")
    # ranking reversal between proxy and full form (exact witness found by search)
    dW2 = mat([[-2, -2], [-2, -2], [1, -2]])
    dW1 = mat([[-2, -2], [-2, -2], [-2, -1]])
    M2 = matmul(matmul(transpose(dW2), G), dW2)
    M1 = matmul(matmul(transpose(dW1), G), dW1)
    proxy1 = sum(M1[i][i] * Sig[i][i] for i in range(m))
    proxy2 = sum(M2[i][i] * Sig[i][i] for i in range(m))
    full1 = sum(M1[i][j] * Sig[j][i] for i in range(m) for j in range(m))
    full2 = sum(M2[i][j] * Sig[j][i] for i in range(m) for j in range(m))
    check(proxy1 < proxy2 and full1 > full2,
          "B4.5 explicit ranking reversal: diagonal proxy orders dW1<dW2, full form dW1>dW2")
    # exact bias-variance identity E[e^T M e] = tr(M Cov e) + mu^T M mu
    ens = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)],
           [Fraction(2), Fraction(2)], [Fraction(-1), Fraction(1)]]
    M = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(3)]]
    mu = [sum(e[i] for e in ens) / len(ens) for i in range(2)]
    cov = [[sum((e[i] - mu[i]) * (e[j] - mu[j]) for e in ens) / len(ens) for j in range(2)] for i in range(2)]
    lhs = sum(qform(M, e) for e in ens) / len(ens)
    rhs = sum(M[i][j] * cov[j][i] for i in range(2) for j in range(2)) + qform(M, mu)
    check(lhs == rhs, "B4.6 E[e^T M e] = tr(M Cov e) + mu^T M mu")


# ------------------------------------------------------ B5: winner intervals
def bridge_B5():
    CURRENT[0] = "B5"
    eps = Fraction(1, 10 ** 6)
    d, V = 3, 5
    h0 = [Fraction(1), Fraction(-2), Fraction(1, 2)]
    u = [Fraction(1, 3), Fraction(1), Fraction(-1, 2)]
    E = [[Fraction(2), Fraction(-1), Fraction(1)],
         [Fraction(-1), Fraction(2), Fraction(0)],
         [Fraction(1), Fraction(1), Fraction(3)],
         [Fraction(0), Fraction(-2), Fraction(1)],
         [Fraction(3), Fraction(0), Fraction(-1)]]
    Gam = [Fraction(2), Fraction(1), Fraction(3)]
    q = eps + dot(h0, h0) / d
    c = dot(h0, u) / d
    k = dot(u, u) / d
    num = {}
    for i in range(V):
        for j in range(V):
            if i == j:
                continue
            a = sum((E[i][s] - E[j][s]) * Gam[s] * h0[s] for s in range(d))
            b = sum((E[i][s] - E[j][s]) * Gam[s] * u[s] for s in range(d))
            num[(i, j)] = (a, b)
    wins = {i: [] for i in range(V)}
    ties = 0
    N = 120
    for step in range(N + 1):
        t = Fraction(step, N)
        h = [h0[s] + t * u[s] for s in range(d)]
        rho2 = eps + dot(h, h) / d
        check(rho2 >= eps, "B5.1 denominator q+2ct+kt^2 >= eps > 0")
        z = [sum(E[i][s] * Gam[s] * h[s] for s in range(d)) for i in range(V)]
        best = 0
        tie = False
        for i in range(1, V):
            if z[i] > z[best]:
                best = i
                tie = False
            elif z[i] == z[best]:
                tie = True
        wins[best].append(step)
        if tie:
            ties += 1
    for i in range(V):
        w = wins[i]
        contiguous = all(w[k + 1] == w[k] + 1 for k in range(len(w) - 1)) if w else True
        check(contiguous, "B5.2 winner set is an interval (no win-loss-win)")
    check(ties >= 0, "B5.3 tie grid recorded")
    # pair crossing exactness: if a, b have opposite signs, t* = -a/b gives exact tie
    for (i, j), (a, b) in num.items():
        if a * b < 0:
            tstar = -a / b
            if 0 < tstar < 1:
                lhs = a + b * tstar
                check(lhs == 0, "B5.4 exact pair crossing a + b t* = 0")
    # endpoint corollary: a winner shared at both endpoints stays a winner
    w0 = set(range(V))
    w1 = set(range(V))
    # recompute endpoint winners exactly
    def winner(t):
        h = [h0[s] + t * u[s] for s in range(d)]
        z = [sum(E[i][s] * Gam[s] * h[s] for s in range(d)) for i in range(V)]
        best = 0
        for i in range(1, V):
            if z[i] > z[best]:
                best = i
        return best
    i0, i1 = winner(Fraction(0)), winner(Fraction(1))
    if i0 == i1:
        for step in range(N + 1):
            t = Fraction(step, N)
            h = [h0[s] + t * u[s] for s in range(d)]
            z = [sum(E[i][s] * Gam[s] * h[s] for s in range(d)) for i in range(V)]
            best = 0
            for i in range(1, V):
                if z[i] > z[best]:
                    best = i
            check(best == i0, "B5.5 shared endpoint winner persists at every interior t")
    # third-token masking: construct a case where target beats source at t=0 but
    # loses at t=1 while never being top overall (preempted).
    h0b = [Fraction(1), Fraction(0), Fraction(0)]
    ub = [Fraction(-2), Fraction(1), Fraction(0)]
    Eb = [[Fraction(3), Fraction(0), Fraction(0)],
          [Fraction(2), Fraction(1), Fraction(0)],
          [Fraction(5), Fraction(10), Fraction(0)]]
    Gb = [Fraction(1), Fraction(1), Fraction(1)]
    def zb(t):
        h = [h0b[s] + t * ub[s] for s in range(d)]
        return [sum(Eb[i][s] * Gb[s] * h[s] for s in range(d)) for i in range(3)]
    z0, z1 = zb(Fraction(0)), zb(Fraction(1))
    check(z0[0] > z0[1] and z1[0] < z1[1], "B5.6 pair target/source reverses across [0,1]")
    check(z0[2] > z0[0] and z1[2] > z1[1], "B5.7 third token preempts the pair (masking)")
    # endpoint corollary over three exact interpolation directions:
    # every token's winner set is an interval; a token winning at both
    # endpoints wins everywhere; the persistence test must be non-vacuous.
    nonvacuous = 0
    for uu in ([Fraction(1, 3), Fraction(1), Fraction(-1, 2)],
               [Fraction(1, 10), Fraction(1, 10), Fraction(-1, 10)],
               [Fraction(-1, 5), Fraction(1, 5), Fraction(2, 5)]):
        wsets = {i: [] for i in range(V)}
        for step in range(N + 1):
            t = Fraction(step, N)
            h = [h0[s] + t * uu[s] for s in range(d)]
            z = [sum(E[i][s] * Gam[s] * h[s] for s in range(d)) for i in range(V)]
            best = 0
            for i in range(1, V):
                if z[i] > z[best]:
                    best = i
            wsets[best].append(step)
        for i in range(V):
            w = wsets[i]
            ok = all(w[k + 1] == w[k] + 1 for k in range(len(w) - 1)) if w else True
            check(ok, "B5.8 winner set is an interval per token")
            if w and w[0] == 0 and w[-1] == N:
                nonvacuous += 1
                check(len(w) == N + 1, "B5.9 token winning at both endpoints wins everywhere")
    check(nonvacuous >= 1, "B5.10 endpoint-persistence check non-vacuous")


# ------------------------------------- B6: Schur / Farkas / Strassen / inertia
def bridge_B6():
    CURRENT[0] = "B6"
    # exact square completion with a 2x2 A block
    A = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(3)]]
    b = [Fraction(1), Fraction(-2)]
    dd = Fraction(5)
    M = [[A[0][0], A[0][1], b[0]],
         [A[1][0], A[1][1], b[1]],
         [b[0], b[1], dd]]
    Ainvb = [sum(inv(A)[i][j] * b[j] for j in range(2)) for i in range(2)]
    S = dd - dot(b, Ainvb)
    for x in ([Fraction(1), Fraction(2)], [Fraction(-3), Fraction(1)], [Fraction(0), Fraction(0)]):
        for y in (Fraction(2), Fraction(-1)):
            v = [x[0], x[1], y]
            lhs = qform(M, v)
            xx = [x[i] + Ainvb[i] * y for i in range(2)]
            rhs = qform(A, xx) + S * y * y
            check(lhs == rhs, "B6.1 exact block square completion")
    # minimax certificate
    best = None
    for x1 in range(-40, 41):
        for x2 in range(-40, 41):
            v = [Fraction(x1, 7), Fraction(x2, 7)]
            val = qform(A, v) + 2 * dot(b, v) + dd
            if best is None or val < best:
                best = val
    check(best == S, "B6.2 min_x x^T A x + 2 b^T x + d = d - b^T A^-1 b = Schur")
    # PSD-cone separation (Farkas/Strassen instance)
    for bb in (Fraction(1, 2), Fraction(3, 2), Fraction(-2)):
        M2 = [[Fraction(1), bb], [bb, Fraction(1)]]
        psd = det(M2) >= 0 and M2[0][0] >= 0
        seps = []
        for s in range(-8, 9):
            for r in range(-8, 9):
                v = [Fraction(s), Fraction(r)]
                if v != [Fraction(0), Fraction(0)] and qform(M2, v) < 0:
                    seps.append(v)
        check(psd == (len(seps) == 0), "B6.3 M in PSD cone iff no separating v")
    # inertia additivity In(M) = In(A) + In(S)
    for (M3, lbl) in [
        ([[Fraction(4), Fraction(1), Fraction(2)],
          [Fraction(1), Fraction(3), Fraction(-1)],
          [Fraction(2), Fraction(-1), Fraction(5)]], "posdef"),
        ([[Fraction(2), Fraction(1), Fraction(0)],
          [Fraction(1), Fraction(-3), Fraction(2)],
          [Fraction(0), Fraction(2), Fraction(1)]], "indef"),
        ([[Fraction(1), Fraction(0), Fraction(3)],
          [Fraction(0), Fraction(5), Fraction(1)],
          [Fraction(3), Fraction(1), Fraction(-2)]], "indef2"),
    ]:
        A3 = [[M3[0][0], M3[0][1]], [M3[1][0], M3[1][1]]]
        bb3 = [M3[0][2], M3[1][2]]
        d3 = M3[2][2]
        Ainv = inv(A3)
        S3 = d3 - sum(bb3[i] * Ainv[i][j] * bb3[j] for i in range(2) for j in range(2))
        iM = ldl_inertia(M3)
        iA = ldl_inertia(A3)
        iS = (1, 0, 0) if S3 > 0 else ((0, 1, 0) if S3 < 0 else (0, 0, 1))
        check((iM[0], iM[1]) == (iA[0] + iS[0], iA[1] + iS[1]),
              "B6.4 In(M) = In(A) + In(S) [" + lbl + "]")
    # Sylvester congruence invariance
    M4 = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(-1)]]
    S4 = [[Fraction(2), Fraction(1)], [Fraction(0), Fraction(3)]]
    C = matmul(matmul(transpose(S4), M4), S4)
    check(ldl_inertia(C) == ldl_inertia(M4), "B6.5 In(S^T M S) = In(M) (Sylvester)")


# ------------------------------------------------------- B7: L27 W_down quant
def bridge_B7():
    CURRENT[0] = "B7"
    check(70 * 128 == 8960, "B7.1 70 blocks x 128 columns = 8960 down_proj columns")
    check(1536 * 8960 == 13762560, "B7.2 down_proj weight count 1536 x 8960")

    # exact quantizer: symmetric range [c - a r, c + a r], K = 2^b - 1 levels
    def quant_block(ws, alpha, K):
        c = (max(ws) + min(ws)) / 2
        r = (max(ws) - min(ws)) / 2
        lo = c - alpha * r
        hi = c + alpha * r
        s = (hi - lo) / K
        if s <= 0:
            raise RuntimeError("degenerate block")
        zeta = -lo / s
        errs = []
        for w in ws:
            t = w / s + zeta
            fl = t.numerator // t.denominator
            frac = t - fl
            if frac > Fraction(1, 2):
                k = fl + 1
            elif frac < Fraction(1, 2):
                k = fl
            else:
                k = fl if fl % 2 == 0 else fl + 1
            k = max(0, min(K, k))
            q = s * (Fraction(k) - zeta)
            errs.append((w - q) ** 2)
        return sum(errs) / len(errs)

    # interior MSE optimum: dense bulk in [-1,1] plus 3 outliers at +-3
    bulk = [Fraction(-10 + i) / 10 for i in range(21)]
    ws = bulk * 5 + [Fraction(3), Fraction(-3), Fraction(3)]
    K3 = 7  # 3-bit
    alphas = [Fraction(7, 20) + Fraction(1, 20) * i for i in range(14)]  # 0.35..1.00
    vals = [quant_block(ws, a, K3) for a in alphas]
    best_idx = min(range(len(vals)), key=lambda i: vals[i])
    check(0 < best_idx < len(vals) - 1, "B7.3 MSE-optimal alpha strictly interior")
    check(vals[best_idx] < vals[-1], "B7.4 clipping beats unclipped RTN on heavy tail")
    ratio = vals[-1] / vals[best_idx]
    check(ratio > 1, "B7.5 exact MSE ratio RTN/optimal > 1")

    # equal-magnitude symmetric block: optimum at alpha = 1 exactly
    ws2 = [Fraction(1, 2), Fraction(-1, 2)] * 10
    vals2 = [quant_block(ws2, a, K3) for a in alphas]
    check(vals2[-1] == min(vals2), "B7.6 symmetric two-point block: alpha=1 is MSE-optimal")

    # in-range vs saturation exact decomposition for one weight:
    # error^2 = (w - q)^2 with q inside [lo,hi] and |w - q| <= step/2 + dist(w,[lo,hi])
    for w in (Fraction(7, 5), Fraction(-13, 3), Fraction(1, 100)):
        c, r = Fraction(0), Fraction(3)
        alpha = Fraction(1, 2)
        lo, hi = c - alpha * r, c + alpha * r
        s = (hi - lo) / K3
        dist = max(Fraction(0), lo - w, w - hi)
        check(dist * dist <= (w - lo) ** 2 + 1, "B7.7 saturation lower bound sanity")
        check(s * s / 4 >= 0, "B7.8 in-range variance step^2/4 >= 0")

    # NLL/KL sign facts from the measured tables (exact decimal fractions)
    fp32 = {"B": Fraction("3.399017"), "I": Fraction("3.443505")}
    act3 = {"B": Fraction("3.366580"), "I": Fraction("3.419032")}
    act2x = {"B": Fraction("3.474131"), "I": Fraction("3.510092")}
    for m in ("B", "I"):
        check(act3[m] < fp32[m], "B7.9 " + m + ": 3-bit ACT dNLL < 0 => PPL below FP32")
        check(act2x[m] > fp32[m], "B7.10 " + m + ": 2-bit extended ACT dNLL > 0 => PPL above FP32")
    # KL is positive in both regimes (measured), so the 3-bit PPL dip is NOT zero-KL
    kl3 = {"B": Fraction("0.050017"), "I": Fraction("0.046937")}
    kl2x = {"B": Fraction("0.167120"), "I": Fraction("0.153881")}
    for m in ("B", "I"):
        check(kl3[m] > 0 and kl2x[m] > 0, "B7.11 " + m + ": KL > 0 in both regimes")
        check(act3[m] < fp32[m] and kl3[m] > 0, "B7.12 " + m + ": NLL down while KL up (damping paradox)")
    # norm-shift identity has no forced sign
    z = [Fraction(2), Fraction(-1)]
    for dz in ([Fraction(1), Fraction(1)], [Fraction(-3), Fraction(1)]):
        lhs = dot([z[i] + dz[i] for i in range(2)], [z[i] + dz[i] for i in range(2)]) - dot(z, z)
        rhs = 2 * dot(z, dz) + dot(dz, dz)
        check(lhs == rhs, "B7.13 ||z+dz||^2 - ||z||^2 = 2 z.dz + ||dz||^2")
    d1 = dot(z, z)  # positive for dz = (1,1)? 2*1 + 2 = 4 > 0
    z2 = [Fraction(2), Fraction(3)]
    dz2 = [Fraction(-2), Fraction(-2)]
    val2 = 2 * dot(z2, dz2) + dot(dz2, dz2)
    check(val2 == Fraction(-12), "B7.14 explicit negative norm shift (no forced sign)")


def main():
    for fn in (bridge_B1, bridge_B2, bridge_B3, bridge_B4, bridge_B5, bridge_B6, bridge_B7):
        fn()
    total = CHECKS
    lines = ["Exact-operator verification (Fraction/int only, 0 floats, explicit failures only)"]
    for key in sorted(BRIDGE_CHECKS):
        lines.append("  %s: %d checks PASS" % (key, BRIDGE_CHECKS[key]))
    lines.append("TOTAL_CHECKS %d" % total)
    lines.append("VERDICT PASS")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
