"""Rebuild the witnesses from matrices, quantizers and a finite load-state DP."""

import hashlib
import json
import sys
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil
from pathlib import Path


def rank(g):
    return sorted(range(len(g)), key=lambda i: (-g[i], i))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def logits(matrix, x):
    return [dot(row, x) for row in matrix]


def radius(g, s, k):
    order = rank(g)
    cuts = [(F(g[i]-g[j], s[i]+s[j]), i < j)
            for i in order[:k] for j in order[k:] if s[i]+s[j]]
    return min(cuts, default=("inf", True))


def box(w, x, c, k):
    return radius(logits(w, x), logits(c, list(map(abs, x))), k)


def corner_checks():
    cases = 0
    for values in product(range(3), repeat=6):
        g, s = values[:3], values[3:]
        for k in (1, 2):
            before = set(rank(g)[:k])
            r, keeps = radius(g, s, k)
            probes = [(F(100), True)] if r == "inf" else [
                (r/2, True), (r, keeps), (r+F(1, 120), False)]
            for scale, safe in probes:
                stable = True
                for signs in product((-1, 1), repeat=3):
                    scores = [a + scale*b*z for a, b, z in zip(g, s, signs, strict=True)]
                    if set(rank(scores)[:k]) != before:
                        stable = False
                if stable != safe:
                    raise RuntimeError("box corner")
            cases += 1
    return cases


def branch(g, support):
    experts = ((2, 1), (3, 4), (0, 0))
    z = sum(1+g[i] for i in support)
    return [sum(F(1+g[i], z)*experts[i][j] for i in support) for j in (0, 1)]


def distance(a, b):
    return sum((x-y)**2 for x, y in zip(a, b, strict=True))


def geometry():
    w = [(2, 0), (1, 0), (0, -1)]
    c = [(1, 0), (0, 1), (F(1, 2), F(1, 2))]
    x = (2, -1)
    r, safe = box(w, x, c, 2)
    perm = (0, 2, 1)
    r2, safe2 = box([w[i] for i in perm], x, [c[i] for i in perm], 2)
    if r != r2:
        raise RuntimeError("permuted radius")
    fixed, _ = box(w, (0, 0), c, 2)
    edge = [3, 1, 1]
    jump = distance(branch(edge, [0, 1]), branch(edge, [0, 2]))
    approaches = []
    for n in range(9):
        t = F(1, 2**n)
        a, b = [3+3*t, 1+t, 1], [3+3*t, 1, 1+t]
        approaches.append(distance(branch(a, rank(a)[:2]), branch(b, rank(b)[:2])))
    return dict(radius=r, tie_kept=[safe, safe2], fixed=fixed,
                jump_squared=jump, approaches=approaches)


def quant(value, bits, peak):
    m = (1 << (bits-1))-1
    candidates = (F(i*peak, m) for i in range(-m, m+1))
    return min(candidates, key=lambda q: (abs(q-value), abs(q)))


def trial(g, bank, bits, peak=1):
    winner = rank(g)[0]
    target = bank[winner]
    results = []
    for br, be in bits:
        stored = [quant(v, br, 1) for v in g]
        chosen = rank(stored)[0]
        pred = [quant(v, be, peak) for v in bank[chosen]]
        route = [a-b for a, b in zip(bank[chosen], target, strict=True)]
        error = [a-b for a, b in zip(pred, bank[chosen], strict=True)]
        sse = distance(pred, target)
        if sse != dot(route, route) + 2*dot(route, error) + dot(error, error):
            raise RuntimeError("cross term")
        results.append([chosen, sse])
    return results


def packed(bits, d, ff):
    costs = {2*d*(br+ff*be) for br, be in bits}
    if len(costs) != 1:
        raise RuntimeError("budget equality")
    return ceil(F(costs.pop(), 8))


def budgets():
    small = [(4, 2), (3, 3), (2, 4)]
    plans = [(8, 2), (4, 4), (2, 5)]
    minimal = trial([F(1, 4), F(2, 5)], [[-1], [1]], small)
    wider = [(8, 2), (3, 3)]
    wide = trial([F(1, 4), F(2, 5)], [[-1]*5, [1]*5], wider)
    stable = trial([1, -1], [[F(2, 7)], [1]], small)
    fixed, _ = radius([1, -1], [F(1, 2)]*2, 1)
    g = [F(1, 4), F(3, 10)]
    radii = [radius(g, [F(1, 2**br-2)]*2, 1)[0] for br, _ in plans]
    split = trial(g, [[-2100, -2100], [2100, 2100]], plans, 2100)
    aligned = trial(g, [[2100, 700], [2100, 701]], plans, 2100)
    penalty = aligned[0][1]-aligned[1][1]
    cut = penalty/(penalty + split[1][1]-split[0][1])
    for p in (cut/2, cut, (1+cut)/2):
        a, b = [p*s[1]+(1-p)*v[1] for s, v in zip(split[:2], aligned[:2], strict=True)]
        if (a < b) != (p > cut) or (a == b) != (p == cut):
            raise RuntimeError("mixture threshold")

    w = [(F(8, 100), F(7, 100)), (F(6, 100), 0)]
    x = (1, -1)
    strict = []
    for br, be in plans[:2]:
        scores = logits([[quant(v, br, 1) for v in row] for row in w], x)
        if scores[0] == scores[1] or rank(logits(w, x))[0] != 1:
            raise RuntimeError("strict ordering")
        j = rank(scores)[0]
        strict.append([j, 2*(quant(2*j-1, be, 1)-1)**2])
    return dict(minimal=minimal, wide=wide, stable=stable, stable_radius=fixed,
                strict_reversal=strict, split=split, aligned=aligned, crossover=cut,
                radii=radii, packed_bytes=[packed(small, 1, 1), packed(plans, 1, 2),
                                           packed(plans, 2, 2), packed(wider, 1, 5)])


def capacity(alpha, batch, k, e):
    return ceil(F(alpha*batch*k, e))


def greedy(scores, k, cap, retry):
    left = [cap]*len(scores[0])
    path = []
    for row in scores:
        order = rank(row)
        group = []
        for j in order if retry else order[:k]:
            if left[j] and len(group) < k:
                group.append(j)
                left[j] -= 1
        path.append(sorted(group))
    return path


def assess(scores, importance, k, cap, path):
    load = [0]*len(scores[0])
    gain = 0
    for row, weight, group in zip(scores, importance, path, strict=True):
        if len(group) > k or len(set(group)) != len(group):
            raise RuntimeError("duplicate or excess assignment")
        for j in group:
            load[j] += 1
            gain += weight*row[j]
    if max(load) > cap:
        raise RuntimeError("capacity violation")
    return gain, sum(load)


def optimum(scores, importance, k, cap):
    e = len(scores[0])
    subsets = [s for n in range(k+1) for s in combinations(range(e), n)]
    states = {(0,)*e: (0, ())}
    for row, weight in zip(scores, importance, strict=True):
        following = {}
        for group in subsets:
            delta = tuple(int(i in group) for i in range(e))
            gain = weight*sum(row[j] for j in group)
            for load, (total, path) in states.items():
                new = tuple(a+b for a, b in zip(load, delta, strict=True))
                if max(new) > cap:
                    continue
                if new not in following or total+gain > following[new][0]:
                    following[new] = total+gain, path+(group,)
        states = following
    value, used, best = max((v, sum(load), path) for load, (v, path) in states.items())
    if assess(scores, importance, k, cap, best) != (value, used):
        raise RuntimeError("assignment reconstruction")
    return value, used, best


def ideal(scores, importance, k):
    return sum(w*sum(sorted(row, reverse=True)[:k])
               for row, w in zip(scores, importance, strict=True))


def comparison(scores, weights, k):
    cap = capacity(1, len(scores), k, len(scores[0]))
    paths = [greedy(scores, k, cap, retry) for retry in (False, True)]
    paths.append(optimum(scores, weights, k, cap)[2])
    losses = [ideal(scores, weights, k)-assess(scores, weights, k, cap, a)[0] for a in paths]
    return [*paths, losses]


def cascades():
    for n in range(1, 21):
        eps = F(1, 2**n)
        before = [[1, 1+eps], [5, 1]]
        after = [[1, 1-eps], [5, 1]]
        if greedy(before, 1, 1, False) != [[1], [0]] or after[1] != before[1]:
            raise RuntimeError("initial service")
        row = comparison(after, [1, 9], 1)
        if row[0] != [[0], []] or row[-1] != [45, 36, eps]:
            raise RuntimeError("FIFO displacement")
        if n == 10:
            tiny = row
    rounded = [[quant(x, 5, 5) for x in row] for row in before]
    if rounded != [[1, 1], [5, 1]] or greedy(rounded, 1, 1, False) != [[0], []]:
        raise RuntimeError("rounded displacement")
    chain = comparison([[10, 9, 0], [10, 0, 9], [0, 0, 10]], [1, 3, 9], 1)
    pairs = comparison([[8, 9, 7], [8, 9, 0], [10, 1, 9]], [1, 3, 9], 2)
    return dict(tiny=tiny, chain=chain, pairs=pairs)


def grid():
    result = []
    weights = [1, 3, 9]
    for k, alpha in ((1, 1), (2, 1), (2, F(1, 2))):
        cap = capacity(alpha, 3, k, 3)
        loss = missing = 0
        digest = hashlib.sha256()
        for word in range(512):
            scores = [[(word >> (3*t+j)) & 1 for j in range(3)] for t in range(3)]
            gain, used, _ = optimum(scores, weights, k, cap)
            digest.update(bytes((gain, used)))
            loss += ideal(scores, weights, k)-gain
            missing += 3*k - used
        result.append([loss, missing, digest.hexdigest()])
    return result


if __name__ == "__main__":
    cases = corner_checks()
    observations = dict(geometry=geometry(), allocations=budgets(), cascades=cascades(), grid=grid())
    wire = json.dumps(observations, sort_keys=True, default=str, indent=2) + "\n"
    if sys.argv[1:] or Path(__file__).with_name("certificate.json").read_bytes() != wire.encode():
        raise RuntimeError("direct certificate mismatch")
    print(f"PASS {cases} boxes, jumps, allocations, 20 displacements, 1536 capacity optima")
