"""Rational checks of storage, winner changes and rounded tied residuals."""
import hashlib
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import isqrt
from pathlib import Path
from random import Random

checks = 0


class Failure(Exception):
    pass


def check(ok, why):
    global checks
    if not ok:
        raise Failure(why)
    checks += 1


@lru_cache(None)
def two(k):
    return Q(2) ** k


def exponent(x):
    k = x.numerator.bit_length() - x.denominator.bit_length()
    return k - (x < two(k))


def nearest(x, right=False):
    k, r = divmod(x.numerator, x.denominator)
    den = x.denominator
    return k + (2*r > den or (2*r == den and (right or k % 2 == 1)))


@dataclass(frozen=True)
class Grid:
    name: str
    p: int
    emin: int
    last: int  # rank of greatest finite nonnegative value, zero has rank 0

    @lru_cache(8192)
    def value(self, i):
        if not 0 <= i <= self.last:
            raise ValueError("code")
        if not self.p:
            return Q(i)
        m = 1 << (self.p - 1)
        block, tail = divmod(i, m)
        return (tail + m * bool(block)) * two(self.emin + max(0, block - 1) - self.p + 1)

    @lru_cache(32768)
    def quant(self, x, right=False):
        if isinstance(x, float):
            raise TypeError("inexact input")
        x = Q(x)
        if x < 0:
            if right:
                raise ValueError("right limits used only on nonnegative diagonals")
            return -self.quant(-x)
        step = Q(1)
        if self.p and x:
            step = two(max(self.emin, exponent(x)) - self.p + 1)
        return min(self.value(self.last), nearest(x / step, right) * step)

    def cliff(self, a):
        if not self.p:
            return Q(1, 2)
        e = exponent(a)
        if e <= self.emin:
            return two(self.emin - self.p)
        if a == two(e):
            return two(e-self.p-1)
        return two(e - self.p)


def binary(name, p, lo, hi, reserved=0):
    return Grid(name, p, lo, ((hi - lo + 2) << (p - 1)) - 1 - reserved)


def integer(b):
    return Grid("INT" + str(b), 0, 0, 2**(b-1) - 1)


FP4 = binary("FP4 E2M1", 2, 0, 2)
FP8 = binary("FP8 E4M3", 4, -6, 8, 1)
INT4 = integer(4)
GRIDS = (FP4, binary("FP8 E5M2", 3, -14, 15), FP8,
         binary("BF16", 8, -126, 127), binary("FP16", 11, -14, 15),
         binary("FP32", 24, -126, 127), binary("FP64", 53, -1022, 1023),
         INT4, integer(3), integer(2))


def positive(matrix):
    # Leading principal pivots via rational Schur complements.
    a = matrix
    while a:
        if a[0][0] <= 0:
            return False
        a = [[row[j] - row[0]*a[0][j]/Q(a[0][0]) for j in range(1, len(a))]
             for row in a[1:]]
    return True


def outside(g, h, eps, shift, right=False):
    return positive([[g.quant(v+shift, right) - eps if i == j else g.quant(v)
                      for j, v in enumerate(row)] for i, row in enumerate(h)])


def ejection(g, h, eps):
    """First passing event for symmetric H with nonnegative diagonal. Fixed scale."""
    if outside(g, h, eps, Q(0)):
        return Q(0), True
    candidates = []
    for j, row in enumerate(h):
        def event(i):
            return (g.value(i-1) + g.value(i))/2 - row[j]

        lo, hi = 0, g.last+1
        while hi-lo > 1:
            mid = (lo+hi)//2
            t = event(mid)
            if t >= 0 and outside(g, h, eps, t, True):
                hi = mid
            else:
                lo = mid
        if hi <= g.last:
            candidates.append(event(hi))
    if not candidates:
        return None
    t = min(candidates)
    return t, outside(g, h, eps, t)


def tick(pair, size):
    if pair is None:
        raise ValueError("saturated diagonal")
    t, closed = pair
    k, remainder = divmod(t, size)
    return (k + (bool(remainder) or not closed)) * size


def block(x, y, z):
    return [[x, y], [y, z]]


def det(a):
    return a[0][0]*a[1][1] - a[0][1]**2


def test_storage(g):
    start = checks
    # Decode all small grids, sample each larger grid including both exponent ends.
    codes = set(range(1, min(256, g.last)+1))
    if g.p:
        m = 2**(g.p-1)
        for b in (1, 2, 3, 1-g.emin, g.last//m-1, g.last//m):
            codes.update(i for i in (b*m-1, b*m, b*m+1, b*m+2, (b+1)*m-1)
                         if 0 < i <= g.last)
    codes.update((g.last, max(1, g.last-1)))
    for i in sorted(codes):
        a, prev = g.value(i), g.value(i-1)
        gap = a-prev
        star = g.cliff(a)
        check(g.quant(a) == a and 2*star == gap, "predecessor oracle")
        check(g.quant(-(a+prev)/2) == (-prev if i % 2 else -a), "signed tie")
        kappa = a/star
        if g.p and a > two(g.emin):
            check(two(g.p) < kappa <= two(g.p+1), "normal window")
        else:
            check(kappa == 2*i, "floor or integer")
        for f in (Q(1, 2), 1-two(-60), Q(1), 1+two(-60), Q(3, 2)):
            d = f*star
            u, v = g.quant(a+d), g.quant(a-d)
            lost = d < star or (d == star and i % 2 == 0)
            check(u >= v >= 0 and (u == v) == lost, "collapse")
            check((u*u-v*v == 0) == lost, "pivot")
            if lost:
                check(u == v == a and abs(u-a-d)+abs(v-a+d) == 2*d, "sharp distance")
        if i >= 2:
            x, y, z = a-3*gap/4, a-3*gap/8, a+gap/4
            check(x*z > y*y and g.quant(x)*g.quant(z)-g.quant(y)**2 == -a*gap,
                  "negative pivot")
    return {"centres": len(codes), "checks": checks-start}


def test_shift(g):
    a = g.value(min(g.last, 2**max(0, g.p-1)))
    eps = g.cliff(a)
    for n in (2, 4, 7):
        for m in (0, 1, 2, 3, 5):
            d = m*eps/4
            h = [[a+d if i == j else (a-d if i+j == 1 else Q(0))
                  for j in range(n)] for i in range(n)]
            cut = ejection(g, h, eps)
            if g.last < 256:
                # Independent enumeration of all diagonal codes for this direct sum.
                ok = [i for i in range(1, g.last+1)
                      if g.value(i) > g.quant(a-d)+eps]
                ref = None
                if ok:
                    k = ok[0]
                    t = (g.value(k)+g.value(k - 1))/2 - a-d
                    ref = (max(Q(0), t), t < 0 or k % 2 == 0)
                check(cut == ref, "first accepted code")
            if cut is None:
                check(g.value(g.last) <= g.quant(a-d)+eps, "no feasible shift")
                continue
            step = eps/32
            s = tick(cut, step)
            check(outside(g, h, eps, s), "shift feasibility")
            check(not s or not outside(g, h, eps, s-step), "shift minimality")
    # Two diagonal events coincide, with opposite parities. A 3D coupled test.
    if g.last >= 4:
        unit = g.value(1)
        h = [[unit, 3*unit/4, unit/4], [3*unit/4, 2*unit, 3*unit/4],
             [unit/4, 3*unit/4, 2*unit]]
        for eps in (unit, 2*unit, 3*unit):
            cut = ejection(g, h, eps)
            first = next((i*unit/32 for i in range(257)
                          if outside(g, h, eps, i*unit/32)), None)
            check(first == (None if cut is None else tick(cut, unit/32)), "event sweep")


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def walsh(x):
    y = list(x)
    n = len(y)
    s = isqrt(n)
    if not n or n & (n-1) or s*s != n:
        raise ValueError("rational orthonormal transform requires a power of four")
    half = 1
    while half < n:
        for start in range(0, n, 2*half):
            for i in range(start, start+half):
                a, b = y[i], y[i+half]
                y[i], y[i+half] = a+b, a-b
        half *= 2
    return [Q(v)/s for v in y]


def margin(x, a, b):
    return dot(a, x) - dot(b, x)


def box(x, e, f):
    return sum(abs(t)*(abs(u)+abs(v)) for t, u, v in zip(x, e, f, strict=True))


def sub(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def head_examples():
    cases = [
        ([3, -1, -1, -1], [-22, -16, -8, 14], [-20, 2, -6, 18]),
        ([1, 1, 1, -1], [22, -22, -12, -6], [14, -18, 6, 10]),
        ([1, 1, -1, -1], [2, -12, 6, -10], [-22, 8, -16, 10]),
    ]
    out = {}
    for g in (FP4, INT4):
        rows = []
        for i, (x, w, v) in enumerate(cases):
            w, v = ([Q(t, 8) for t in row] for row in (w, v))
            ref = margin(x, w, v)
            check(ref > 0 and walsh(walsh(x)) == x, "reference head")
            row = [ref]
            for transform in (list, walsh):
                h, a, b = map(transform, (x, w, v))
                c, d = ([g.quant(t) for t in z] for z in (a, b))
                e, f = sub(c, a), sub(d, b)
                stored, bound = margin(h, c, d), box(h, e, f)
                check(margin(h, a, b) == ref and abs(stored-ref) <= bound, "error")
                # Exhaust independent endpoint signs of the error box.
                ends = product(*[(-abs(t), abs(t)) for t in e+f])
                check(max(margin(h, z[:4], z[4:]) for z in ends) == bound, "support")
                row.extend((stored, bound))
            check(row[1] < 0, "raw flip")
            if i == 0:
                check(row == [Q(t, 8) for t in (18, -8, 26, 16, 14)], "rescue")
            else:
                check(row[3] < 0 if i == 1 else row[3] == 0, "flat null")
            rows.append(list(map(str, row)))
        out[g.name] = rows
        # Realise equality in the actual quantiser, at both signs of an even tie.
        x = [3, -1, -1, -1]
        r = g.value(1)/2
        w = [r if t > 0 else -r for t in x]
        v = [-t for t in w]
        check(all(g.quant(t) == 0 for t in w+v) and margin(x, w, v) == box(x, w, v),
              "quantised equality")
    for n in (4, 16, 64, 256):
        x = [n-1] + [-1]*(n-1)
        y = walsh(x)
        check(sum(x) == y[0] == 0 and all(t == isqrt(n) for t in y[1:]), "centred spike")
        check(dot(x, x) == dot(y, y), "energy")
        z = [(-1)**(j % 2) for j in range(n)]
        check(sum(z) == 0 and max(walsh(z))**2 == n, "centred Walsh row")
    return out


def gated(h, r, sign, radius):
    # h + (1/2)(2 sign r clip(h) - 2 h). The real Lipschitz constant is r.
    if not 0 <= r < 1:
        raise ValueError("contraction")
    v = max(-radius, min(h, radius))
    return h + (2*sign*r*v - 2*h)/Q(2)


def fold(h, mu, alpha):
    return h + alpha*(mu-h*h)


def test_loops():
    out = {}
    for g in GRIDS:
        delta = g.value(1)
        walls = 0
        for k in sorted({1, min(g.last, 2), min(g.last, 3), max(1, g.last//2), g.last}):
            a = g.value(k)
            gap = (a-g.value(k - 1))/(2*a)
            for scale in (Q(3, 4), 1, Q(5, 4)):
                r = 1-gap*scale
                predicted = scale < 1 or (scale == 1 and k % 2 == 0)
                for sign in (1, -1):
                    y = g.quant(gated(a, r, sign, a))
                    z = g.quant(gated(-a, r, sign, a))
                    check((y == sign*a and z == -sign*a) == predicted, "gap wall")
                    check(1-sign*r > 0 and y == -z, "no smooth singularity")
                    walls += 1
        # Rescale so the residual update at the origin is measured in local steps.
        alpha = 1/(4*delta)
        for k in range(-12, 13):
            mu = k*delta*delta/4
            check((g.quant(fold(0, mu, alpha)) == 0) == (abs(k) <= 8), "fold dead zone")
        for k in (1, 2, 3, 4, 5):
            v = k*delta/4
            mu = v*v
            check(fold(v, mu, alpha) == v and fold(-v, mu, alpha) == -v, "roots")
            check((g.quant(v) == g.quant(-v)) == (k <= 2), "root collision")
            check((2*alpha*v)**2 == 4*alpha*alpha*mu, "square law")
        # Same gap, different phase. At half a step, increasing and decreasing
        # contractions have respectively two fixed grid states and a two-cycle.
        for sign in (1, -1):
            for centre in (Q(0), delta/2):
                images = [g.quant(centre+sign*(x-centre)/4) for x in (0, delta)]
                expected = [0, 0] if centre == 0 else ([0, delta] if sign > 0 else [delta, 0])
                check(images == expected, "phase")
        out[g.name] = walls
    return out


def probes():
    check(INT4.quant(Q(5, 2)) == 2, "even tie")
    check(FP4.quant(Q(1, 2)) == Q(1, 2), "gradual underflow")
    check(FP8.quant(512) == 448, "finite cap")
    check(FP4.cliff(1) == Q(1, 4), "least normal")
    check(FP8.cliff(1) == Q(1, 32), "binade edge")
    check(FP8.cliff(Q(5, 4)) == Q(1, 16), "precision")
    check(not positive(block(1, 1, 1)), "zero pivot")
    check(not outside(INT4, block(2, 1, 2), 1, 0), "strict radius")
    check(tick((Q(1, 2), False), Q(1, 8)) == Q(5, 8), "open endpoint")
    check(walsh([1, 1, 1, 1]) == [2, 0, 0, 0], "normalisation")
    check(margin([1], [2], [3]) == -1, "margin sign")
    check(box([-2], [1], [-3]) == 8, "adverse signs")
    check(fold(2, 4, 1) == 2, "fold sign")
    check(gated(1, Q(3, 4), -1, 1) == Q(-3, 4), "negative multiplier")
    try:
        gated(1, 1, 1, 1)
    except ValueError:
        return
    raise Failure("noncontractive")


def mutations():
    # Run a changed copy of the actual definitions in a fresh, optimised process.
    src = Path(__file__).read_text(encoding="utf-8").split("def mutations():")[0]
    bad = [
        ("k % 2 == 1", "True", "even tie"),
        ("if self.p and x:", "if self.p and x and x >= two(self.emin):", "gradual underflow"),
        ("- 1 - reserved", "- 1", "finite cap"),
        ("if e <= self.emin:", "if e < self.emin:", "least normal"),
        ("two(e-self.p-1)", "two(e-self.p)", "binade edge"),
        ("two(e - self.p)", "two(e - (self.p-1))", "precision"),
        ("a[0][0] <= 0", "a[0][0] < 0", "zero pivot"),
        ("right) - eps", "right) + eps", "strict radius"),
        ("or not closed", "or closed", "open endpoint"),
        ("Q(v)/s for v", "Q(v) for v", "normalisation"),
        ("dot(a, x) - dot", "dot(a, x) + dot", "margin sign"),
        ("abs(u)+abs(v)", "abs(u)-abs(v)", "adverse signs"),
        ("mu-h*h", "mu+h*h", "fold sign"),
        ("2*sign*r*v", "2*r*v", "negative multiplier"),
        ("0 <= r < 1", "0 <= r <= 1", "noncontractive"),
    ]
    for old, new, label in bad:
        check(src.count(old) == 1, "mutation location " + label)
        result = subprocess.run([sys.executable, "-I", "-O", "-B", "-W", "error", "-"],
                                input=src.replace(old, new)+"\nprobes()\n", text=True,
                                capture_output=True, timeout=10)
        check(result.returncode == 1 and result.stderr.rstrip().endswith("Failure: " + label),
              "surviving or malformed mutant " + label + result.stderr[-160:])
    return [row[-1] for row in bad]


def exact():
    probes()
    storage = {}
    for g in GRIDS:
        storage[g.name] = test_storage(g)
        test_shift(g)
    heads = head_examples()
    loops = test_loops()
    pairs = common_cells()
    killed = mutations()
    check(checks >= 1000 and len(killed) >= 10, "suite coverage")
    return dict(storage=storage, heads=heads, loop_wall_tests=loops, killed=killed,
                int4_shared_cells=pairs, checks=checks)


def common_cells():
    """Enumerate every stored symmetric INT4 block above the unit tube."""
    matrices = cases = hits = 0
    for a, c, b in product(range(2, 8), range(2, 8), range(-7, 8)):
        if (a-1)*(c-1) <= b*b:
            continue
        matrices += 1
        for k, rotated_pair in product(range(3, 7), (False, True)):
            i, j = (2, 0) if rotated_pair else (1, 1)
            dx, dy = (0, 2*k) if rotated_pair else (k, -k)  # four times the offset
            exists = False
            for x, y in product(range(-7, 8), repeat=2):
                # Test both maps by direct quantisation at every possible common state.
                for sign in (-1, 1):
                    u, v = 4*(x-i)-sign*dx, 4*(y-j)-sign*dy
                    if (INT4.quant(Q(16*x-a*u-b*v, 16)) != x or
                            INT4.quant(Q(16*y-b*u-c*v, 16)) != y):
                        break
                else:
                    exists = True
            predicted = not rotated_pair and k == 3 and max(abs(a-b), abs(c-b)) == 2
            check(exists == predicted, "shared state classification")
            hits += exists
            cases += 1
    check(0 < hits < cases, "both cell outcomes")
    return dict(matrices=matrices, target_pairs=cases, joint_tests=225*cases, hits=hits)


def rotated(high, low, c, s, norm):
    check(c*c+s*s == norm*norm, "unit rotation")
    a = (high*c*c+low*s*s)/(norm*norm)
    b = (high-low)*c*s/(norm*norm)
    h = block(a, b, high+low-a)
    check(det(h) == high*low, "same spectrum")
    return h


def sample_rotation(rng):
    u = rng.randint(2, 12)
    v = rng.randint(1, u-1)
    return u*u-v*v, 2*u*v, u*u+v*v


def stored(g, h, shifts=(0, 0)):
    return [[g.quant(x+shifts[i] if i == j else x) for j, x in enumerate(row)]
            for i, row in enumerate(h)]


def score(data):
    # Larger inverse margin predicts nonpositive pivots. Half credit for ties.
    losses = sorted(v for v, k, loss in data if loss)
    safe = sorted(v for v, k, loss in data if not loss)
    check(losses and safe, "both outcomes")
    pairs = sum((a > b)*2+(a == b) for a in losses for b in safe)
    auc = Q(pairs, 2*len(losses)*len(safe))
    buckets = {}
    for k in sorted({k for _, k, _ in data}):
        outcomes = [loss for _, i, loss in data if i == k]
        buckets[k] = [sum(outcomes), len(outcomes)]
    cross = next((k for k, (a, n) in buckets.items() if 2*a >= n), None)
    return dict(auc=str(auc), non_pd=len(losses), half_crossing=cross, by_kappa=buckets)


def spectral_stress():
    result = {}
    for b in (2, 3, 4, 8):
        rng, g = Random(4200+b), integer(b)
        direct, control = [], []
        allowed = changed = 0
        for t in range(256):
            kappa = 2**(t % (b+3))
            top = Q(g.last*rng.randint(11, 16), 16)
            small = top/kappa
            h = block(top, Q(0), small)
            a = rotated(top, small, *sample_rotation(rng))
            check(all((x*two(14)).denominator == 1 for row in h for x in row),
                  "integer lift")
            for matrix, dst in ((h, direct), (a, control)):
                q = stored(g, matrix)
                loss = det(q) <= 0
                drift = max(sum(abs(z) for z in sub(row, orig))
                            for row, orig in zip(q, matrix))
                check(drift <= 1 and (not loss or small <= drift), "Weyl envelope")
                dst.append((1/small, kappa, loss))
            allowed += small <= 1
            changed += direct[-1][2] != control[-1][2]
        check(changed <= allowed, "alignment")
        left, right = score(direct), score(control)
        passed = all(Q(x["auc"]) >= Q(9, 10) and x["half_crossing"] is not None
                     and 2**(b-1) <= x["half_crossing"] <= 2**(b+1)
                     for x in (left, right))
        result[g.name] = dict(axis=left, conjugate=right, changed=changed,
                              tube_count=allowed, spectral_gate=passed)
    return result


def terminal(g, b, start, target):
    # A finite deterministic graph. Follow it until the first repeated state.
    seen = {}
    h = start
    while h not in seen:
        seen[h] = len(seen)
        residual = sub(h, target)
        h = tuple(g.quant(t-dot(row, residual)/4) for t, row in zip(h, b))
    return h, len(seen)-seen[h]


@lru_cache(4096)
def loop(g, a, b, c, start, offset):
    m = block(a, b, c)
    targets = [tuple(x+sign*y for x, y in zip(start, offset)) for sign in (-1, 1)]
    check([g.quant(v) for v in targets[0]] != [g.quant(v) for v in targets[1]],
          "targets are storage-separable")
    (x, p), (y, q) = [terminal(g, m, start, t) for t in targets]
    merger = x == y and p == q == 1
    kick = [abs(dot(row, offset))/4 for row in m]
    # Componentwise intersection of opposite kicks with the anchor cell.
    frozen = True
    for t, v in zip(start, kick):
        side = g.cliff(t) if t else g.value(1)/2
        frozen &= v < side or (v == side and g.quant(t-side) == t)
    check(frozen == all(g.quant(t+v) == g.quant(t-v) == t for t, v in zip(start, kick)),
          "paired kick")
    check(not frozen or (merger and x == start), "frozen anchor")
    if merger:
        for t, v in zip(x, kick):
            if abs(t) < g.value(g.last):
                i = next(i for i in range(g.last+1) if g.value(i) == abs(t))
                lower = g.value(i-1) if i else -g.value(1)
                check(4*v <= g.value(i+1)-lower, "shared cell diameter")
    return int(merger), int(max(p, q) > 1), int(frozen)


def trial(g, h, r, basis, shifted, split=None):
    # The input is two identical blocks. In the Walsh basis the second block
    # has zero state and target, and remains identically zero.
    x, y, z = h[0][0], h[0][1], h[1][1]
    if basis == "walsh":
        h = block((x+z+2*y)/2, (x-z)/2, (x+z-2*y)/2)
        start, offset = (2, 0), (0, 2*r)
        check(walsh([r, -r]*2) == [*offset, 0, 0], "target basis")
    elif basis == "swap":
        h = block(z, y, x)
        start, offset = (1, 1), (-r, r)
    else:
        start, offset = (1, 1), (r, -r)
    eps = Q(1, 4) if g == FP8 else Q(1)
    step = Q(1, 1024)
    s = tick(ejection(g, h, eps), step) if shifted else Q(0)
    if shifted:
        check(outside(g, h, eps, s) and (not s or not outside(g, h, eps, s-step)),
              "exact damped tick")
    shifts = (s, s) if split is None else (2*s*split, 2*s*(1-split))
    check(sum(shifts) == 2*s, "matched trace")
    u, v = h[0][0]+shifts[0], h[1][1]+shifts[1]
    check(positive(h) and positive(block(8-u, -h[0][1], 8-v)), "undisturbed contraction")
    b = stored(g, h, shifts)
    a, c = b[0][0], b[1][1]
    check(positive(b) == (det(b) > 0), "two pivot tests")
    outside_tube = a > eps and (a-eps)*(c-eps) > b[0][1]**2
    if shifted and split is None:
        check(outside_tube, "independent determinant at radius")
    merge, cycle, frozen = loop(g, a, b[0][1], c, start, offset)
    if g == INT4 and outside_tube:
        expected = (basis != "walsh" and r == Q(3, 4)
                    and max(abs(a-b[0][1]), abs(c-b[0][1])) == 2)
        check(merge == frozen == expected, "predicted terminal merger")
    return dict(non_pd=int(det(b) <= 0), indefinite=int(det(b) < 0),
                in_or_below_tube=int(not outside_tube), merger=merge,
                cycle=cycle, frozen=frozen, trace_ticks=int(2*s/step))


def draw(rng, n):
    return [rng.randint(-16, 16) + rng.randint(-16, 16) for _ in range(n)]


def activation(rng):
    x = draw(rng, 64)
    for j in rng.sample(range(64), rng.randint(1, 2)):
        x[j] += rng.choice((-1, 1))*rng.randint(96, 256)
    return [64*t-sum(x) for t in x]


def integers(v):
    v = list(v)
    if any(Q(t).denominator != 1 for t in v):
        raise Failure("common denominator")
    return list(map(int, v))


def view(basis, row):
    if basis == "walsh":
        return integers(8*t for t in walsh(row))
    return [8*t for t in (row[::-1] if basis == "swap" else row)]


def prepare(g, basis, weights):
    # Weights are drawn in units of 1/64 and then represented in units of 1/512.
    w = [view(basis, row) for row in weights]
    b = [integers(128*g.quant(Q(t, 128)) for t in row) for row in w]
    return w, b


def winner(logits):
    return logits.index(max(logits))


def head(x, logits, params, basis):
    w, b = params
    y = view(basis, x)
    ref = [dot(a, y) for a in w]
    check(ref == [64*t for t in logits], "paired basis")
    z = [dot(c, y) for c in b]
    i = winner(ref)
    safe = True
    for j in range(len(z)):
        if j == i:
            continue
        width = box(y, sub(b[i], w[i]), sub(b[j], w[j]))
        gap = ref[i]-ref[j]
        check(gap > 0 and abs(z[i]-z[j]-gap) <= width, "all challengers")
        safe &= gap > width
    flip = int(i != winner(z))
    check(not (safe and flip), "no false safe")
    return dict(flip=flip, top_tie=int(z.count(max(z)) > 1), certified=int(safe))


ARMS = {"raw": ("raw", False), "shift": ("raw", True),
        "random": ("raw", True), "permuted_shift": ("swap", True),
        "walsh": ("walsh", False), "walsh_shift": ("walsh", True)}


def benchmark(seeds):
    formats = (FP4, FP8, INT4)
    seed_rows = {}
    flatter = 0
    for seed in seeds:
        rng = Random(seed)
        weights = [draw(rng, 64) for _ in range(8)]
        params = {(g, k): prepare(g, k, weights) for g in formats for k in ("raw", "swap", "walsh")}
        totals = {g.name: {a: Counter() for a in ARMS} for g in formats}
        for _ in range(16):
            while True:
                x = activation(rng)
                logits = [dot(x, row) for row in weights]
                if logits.count(max(logits)) == 1:
                    break
            flatter += max(map(abs, view("walsh", x))) < 8*max(map(abs, x))
            h = rotated(Q(2), two(-rng.randrange(8)), *sample_rotation(rng))
            r = Q(rng.randint(3, 6), 4)
            split = Q(rng.randint(0, 1024), 1024)
            for g in formats:
                heads = {k: head(x, logits, params[g, k], k) for k in ("raw", "swap", "walsh")}
                outcomes = {}
                for arm, (basis, shifted) in ARMS.items():
                    row = trial(g, h, r, basis, shifted, split if arm == "random" else None)
                    row.update(heads[basis])
                    before, after = heads["raw"]["flip"], row["flip"]
                    row.update(rescue=before*(1-after), harm=after*(1-before), n=1)
                    totals[g.name][arm].update(row)
                    outcomes[arm] = row
                check(outcomes["permuted_shift"] == outcomes["shift"], "permutation null")
                check(outcomes["random"]["trace_ticks"] == outcomes["shift"]["trace_ticks"],
                      "trace null")
        seed_rows[seed] = totals
    sums = {g.name: {a: Counter() for a in ARMS} for g in formats}
    for totals in seed_rows.values():
        for fmt, rows in totals.items():
            for arm, values in rows.items():
                sums[fmt][arm].update(values)
    return dict(totals=sums, by_seed=seed_rows, lower_peak=flatter)


def main():
    suite = exact()
    stress = spectral_stress()
    paired = benchmark(range(12001, 12021))
    src = Path(__file__)
    check(any(row["changed"] for row in stress.values()), "spectrum alone fails")
    check(all(row["n"] == 320 for fmt in paired["totals"].values() for row in fmt.values()),
          "paired sample count")
    result = dict(schema=1, arithmetic="rational", exact=suite, spectral=stress,
                  benchmark=paired, checks=checks, verifier_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                  verification="PASS", universal_prediction="REJECT",
                  spectral_gate=all(row["spectral_gate"] for row in stress.values()))
    target = src.with_name(src.stem.removeprefix("verify_").upper()+"_CERT.json")
    data = (json.dumps(result, sort_keys=True, indent=2)+"\n").encode()
    target.write_bytes(data)
    print(json.dumps(dict(checks=checks, killed=len(suite["killed"]),
                          sha256=hashlib.sha256(data).hexdigest()), sort_keys=True))


if __name__ == "__main__":
    main()
