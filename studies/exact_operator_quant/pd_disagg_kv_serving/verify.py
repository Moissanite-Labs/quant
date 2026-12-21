"""CPU-only replay. Times on the worker grid are integers in units of 1/6720."""

import json
import runpy
import sys
from collections import Counter, deque
from fractions import Fraction as F
from itertools import permutations, product
from math import isqrt
from pathlib import Path
from random import Random
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
guard = runpy.run_path(str(HERE / "admission.py"))
opt = runpy.run_path(str(HERE / "continuous.py"))
pages, releases = guard["pages"], guard["releases"]
SCALE = 64*105
checks = Counter()


class Failure(ValueError):
    pass


def check(condition, label):
    if not condition:
        raise Failure(label)
    checks[label] += 1


class Job(NamedTuple):
    length: int
    tokens: int
    groups: int
    gap: int
    p: int
    q: int
    w: int


def batch(seed):
    j = seed-102401
    rng = Random(seed)
    size = (16, 64)[j % 2]
    B = F((16, 64, 256, 1024)[(j//2) % 4], size)
    gamma = F((2, 3, 4, 6)[(j+j//4) % 4], 2)
    lengths = [rng.randint(*bounds) for bounds in [(64, 512), (2048, 8192)] for _ in range(3)]
    tokens = [rng.randint(*bounds) for bounds in [(4, 12), (32, 96)] for _ in range(3)]
    rng.shuffle(lengths)
    rng.shuffle(tokens)
    jobs = []
    for length, d in zip(lengths, tokens):
        s, gap = rng.randint(1, 2), rng.randint(1, 3)
        jobs.append(Job(length, d, s, gap, (length+63)//64, d*gap, pages(length, 1, d, size, s)))
    peak = max(job.w for job in jobs)
    cap = peak + peak*(0, 1, 2, 4)[(j+j//8) % 4]//4
    return size, B, gamma, cap, jobs


def flow(stages, indices):
    """R is admission after prefill, X transfer finish and D decode finish."""
    r = x = 0
    ends = [0]
    trace = []
    for (a, b, c), h in zip(stages, indices, strict=True):
        ready = r + a
        r = max(ready, ends[h])
        x = max(r, x) + b
        end = max(x, ends[-1]) + c
        trace.append((ready, r, x, end))
        ends.append(end)
    return trace


def simulate(stages, sizes, capacity):
    """Independent oracle. Advance time and physically pop completed residents."""
    live = deque()
    clock = network = decoder = 0
    free = capacity
    trace = []
    for cost, (a, b, c) in zip(sizes, stages, strict=True):
        clock += a
        arrival = clock
        while live and (live[0][0] <= clock or free < cost):
            end, freed = live.popleft()
            free += freed
            if clock < end:
                clock = end
        if free < cost:
            return None
        free -= cost
        if network < clock:
            network = clock
        network += b
        if decoder < network:
            decoder = network
        decoder += c
        trace.append((arrival, clock, network, decoder))
        live.append((decoder, cost))
    return trace


def matrix_product(stages):
    """None denotes the tropical zero. Multiply all matrices, then apply to zero times."""
    m = [[0 if i == j else None for j in range(3)] for i in range(3)]
    for a, b, c in stages:
        step = ((a, None, None), (a+b, b, None), (a+b+c, b+c, c))
        m = [[max((u+v for u, v in zip(row, col) if u is not None and v is not None),
                  default=None) for col in zip(*m)] for row in step]
    return max(m[-1])


def cuts(stages):
    n = len(stages)
    return {(i, j): sum(x[0] for x in stages[:i+1]) + sum(x[1] for x in stages[i:j+1])
            + sum(x[2] for x in stages[j:]) for i in range(n) for j in range(i, n)}


def paths(work, indices):
    """All path coefficients (prefill, decode, pages), including blocked restarts."""
    r, x, d = {(0, 0, 0)}, set(), [set()]
    first = []
    for (p, q, w), h in zip(work, indices, strict=True):
        r = {(a+p, c, y) for a, c, y in r} | d[h]
        x = {(a, c, y+w) for a, c, y in r | x}
        first.append(x | d[-1])
        d.append({(a, c+q, y) for a, c, y in first[-1]})
    return sorted(d[-1]), first


def boundary(terms, theta, deadline):
    """Infimum B. None means infeasible. All input times are exact."""
    threshold = F(0)
    for p, q, w in terms:
        slack = deadline - F(p)/theta - F(q)/(1-theta)
        if slack <= 0:
            return None
        threshold = max(threshold, F(w)/slack)
    return threshold


def feasible(bound, bandwidth):
    return bound is not None and bandwidth > bound


def johnson(stages, augment):
    def key(i):
        a, b, c = stages[i]
        middle = b if augment else 0
        return (0, a+middle) if a <= c else (1, -c-middle)
    return tuple(sorted(range(len(stages)), key=key))


def p99(xs):
    return sorted(xs)[(99*len(xs)-1)//100]


def row(order, split, time, first, gaps, waits, excess, hol, peak):
    return dict(order=order, theta=split, makespan=time, first=first, gap=gaps,
                ttft99=p99(first), tbt99=p99(gaps), blocks=sum(t > 0 for t in waits),
                stalled=sum(waits), hol=hol, overflows=sum(e > 0 for e in excess),
                peak_pages=peak, starved=len(order)-len(first))


def serial(jobs, gamma):
    elapsed = 0
    first, gaps = [], []
    for job in jobs:
        gap = gamma*job.gap
        elapsed += gamma*job.p
        first.append(elapsed + gap)
        gaps.append(gap)
        elapsed += gamma*job.q
    return row(tuple(range(len(jobs))), None, elapsed, first, gaps, [], [], 0,
               max(job.w for job in jobs))


def residency(trace, weights, t):
    return sum(cost for cost, (_, start, _, end) in zip(weights, trace) if start <= t < end)


def evaluate(jobs, order, split, B, cap, indices, exact=True):
    seq = [jobs[i] for i in order]
    weights = [j.w for j in seq]
    stages = [(F(j.p)/split, F(j.w)/B, F(j.q)/(1-split)) for j in seq]
    trace = flow(stages, indices)
    if exact:
        check(trace == simulate(stages, weights, cap), "event replay")
    first, gaps, waits, used = [], [], [], []
    hol = 0
    for i, (ready, start, _, end) in enumerate(trace):
        gap = F(seq[i].gap)/(1-split)
        gaps.append(gap)
        first.append(end - (seq[i].tokens-1)*gap)
        waits.append(start-ready)
        used.append(residency(trace, weights, start))
        spare = cap - residency(trace, weights, ready)
        hol += int(start > ready and any(w <= spare for w in weights[i+1:]))
    if exact:
        check(max(used) <= cap, "physical cap")
    return row(order, split, trace[-1][-1], first, gaps, waits,
               [u-cap for u in used], hol, max(used))


def verify_support(terms, answer):
    """Check the optimum independently by reducing polynomials modulo theta's root."""
    level, theta, support = answer
    a, b, d, c = theta
    def sgn(u, v):
        if v < 0:
            return -sgn(-u, -v)
        if u >= 0:
            return int(u > 0 or (v > 0 and d > 0))
        return (v*v*d > u*u) - (v*v*d < u*u)
    check(sgn(a, b) > 0 and sgn(c-a, -b) > 0, "interior split")
    # Convert M*theta*(1-theta) and each path to this same basis.
    m, n, disc, den = level
    check(disc == d or n == 0, "quadratic field")
    u, v = a*(c-a)-b*b*d, b*(c-2*a)
    lhs, rad = m*u+n*v*d, m*v+n*u
    derivatives = []
    for path in terms:
        p, q, y = path
        delta = sgn(lhs-den*(c*(p*(c-a)+q*a)+y*u), rad-den*(c*b*(q-p)+y*v))
        if delta < 0:
            raise Failure("upper envelope")
        if path in support and delta == 0:
            derivatives.append(sgn(q*(a*a+b*b*d)-p*((c-a)**2+b*b*d),
                                   2*b*(q*a+p*(c-a))))
    check(len(derivatives) == len(support) and min(derivatives) <= 0 <= max(derivatives),
          "active slopes")


def compare_levels(x, y):
    """Independent interval order check on normalised irrational or rational levels."""
    a, b, d, c = x
    m, n, e, f = y
    if a*f == m*c and b*n >= 0 and b*b*d*f*f == n*n*e*c*c:
        return 0
    scale = 1
    while True:
        left = a*scale + b*isqrt(d*scale*scale)
        right = m*scale + n*isqrt(e*scale*scale)
        if (left+abs(b))*f < (right-abs(n))*c:
            return -1
        if (right+abs(n))*c < (left-abs(b))*f:
            return 1
        scale <<= 16


def measured_optima(jobs, B, cap):
    # All seven splits share the same release indices and symbolic paths.
    n = len(jobs)
    work = [(j.p, j.q, j.w) for j in jobs]
    base = tuple(range(n))
    shortest = tuple(sorted(base, key=lambda i: jobs[i].w))
    tables = {}
    fixed = {}
    for k in range(1, 8):
        table = [(SCALE*8*p//k, SCALE*w*B.denominator//B.numerator, SCALE*8*q//(8-k))
                 for p, q, w in work]
        tables[k] = table
        fixed[k] = dict(fifo=base, shortest=shortest, outer=johnson(table, False),
                        augmented=johnson(table, True))
    best, continuous = {}, None
    for order in permutations(base):
        costs = tuple(jobs[i].w for i in order)
        indices = releases(costs, cap)
        terms, _ = paths([work[i] for i in order], indices)
        scaled = [(p*B.numerator, q*B.numerator, w*B.denominator) for p, q, w in terms]
        answer = opt["minimum"](scaled)
        verify_support(scaled, answer)
        if continuous is not None:
            check(answer[0].compare(continuous[0]) == compare_levels(answer[0], continuous[0]),
                  "global level order")
        if continuous is None or answer[0].compare(continuous[0]) < 0:
            continuous = (*answer, order)
        for k, table in tables.items():
            stages = [table[i] for i in order]
            trace = flow(stages, indices)
            check(trace == simulate(stages, costs, cap), "grid oracle")
            time = trace[-1][-1]
            path_max = max(8*p*(8-k) + 8*q*k + y*k*(8-k) for p, q, y in scaled)
            check(time*k*(8-k)*B.numerator == SCALE*path_max, "symbolic paths")
            key = (time, k, order)
            for name, target in fixed[k].items():
                if order == target:
                    best[name] = min(key, best.get(name, key))
            best["optimal"] = min(key, best.get("optimal", key))
    rows = {}
    for name, (time, k, order) in best.items():
        indices = releases(tuple(jobs[i].w for i in order), cap)
        result = evaluate(jobs, order, F(k, 8), B, cap, indices)
        check(result["makespan"] == F(time, SCALE), "grid conversion")
        rows[name] = result
    value, split, support, order = continuous
    lower = value.over(B.numerator)
    t = rows["optimal"]["makespan"]
    check(lower.compare(opt["real"](t.numerator, 0, 0, t.denominator)) <= 0, "relaxation")
    return rows, dict(makespan=lower, theta=split, support=support,
                      scale=B.numerator, order=order)


def compare_region(jobs, B, cap, colocated, data):
    order, theta = data["order"], data["theta"]
    seq = [jobs[i] for i in order]
    indices = releases(tuple(j.w for j in seq), cap)
    terms, starts = paths([(j.p, j.q, j.w) for j in seq], indices)
    bounds = [boundary(terms, theta, colocated["makespan"])]
    for job, start in zip(seq, starts):
        bounds.append(boundary([(p, q+job.gap, w) for p, q, w in start],
                               theta, colocated["ttft99"]))
    # Six samples imply nearest-rank p99 is the maximum.
    bounds.append(boundary([(0, max(j.gap for j in jobs), 0)], theta, colocated["tbt99"]))
    observed = [data["makespan"] < colocated["makespan"]]
    observed.extend(t < colocated["ttft99"] for t in data["first"])
    observed.append(data["tbt99"] < colocated["tbt99"])
    check([feasible(x, B) for x in bounds] == observed, "region")
    return max(bounds) if None not in bounds else None


def experiment(seed):
    size, B, gamma, cap, jobs = batch(seed)
    base = tuple(range(len(jobs)))
    costs = tuple(j.w for j in jobs)
    half = F(1, 2)
    rows = dict(colocated=serial(jobs, gamma), clean=serial(jobs, F(1)),
                naive=evaluate(jobs, base, half, B, cap, (0,)*len(jobs), False),
                guarded_half=evaluate(jobs, base, half, B, cap, releases(costs, cap)))
    nearest = tuple(j.groups*max(1, (2*(j.length+j.tokens)+size)//(2*size)) for j in jobs)
    fluid = tuple(j.groups*(j.length+j.tokens) for j in jobs)
    for name, indices in (("nearest", releases(nearest, cap)), ("fluid", releases(fluid, cap*size))):
        rows[name] = evaluate(jobs, base, half, B, cap, indices, False)
    extra, continuous = measured_optima(jobs, B, cap)
    rows.update(extra)
    for name in ("guarded_half", *extra):
        rows[name]["joint_B_inf"] = compare_region(jobs, B, cap, rows["colocated"], rows[name])
    check(rows["clean"]["makespan"] < rows["optimal"]["makespan"], "work conservation")
    check(rows["optimal"]["makespan"] <= min(rows[name]["makespan"] for name in
          ("guarded_half", *extra)), "offline optimum")
    return dict(seed=seed, size=size, B=B, gamma=gamma, cap=cap,
                jobs=[j._asdict() for j in jobs], arms=rows, continuous=continuous)


def summary(records):
    result = {}
    for name in records[0]["arms"]:
        rs = [r["arms"][name] for r in records]
        sums = {key: sum(r[key] for r in rs) for key in
                ("makespan", "blocks", "stalled", "hol", "overflows", "starved")}
        sums.update(ttft99=p99([x for r in rs for x in r["first"]]),
                    tbt99=p99([x for r in rs for x in r["gap"]]))
        for ref in ("colocated", "optimal"):
            pairs = [(r, record["arms"][ref]) for r, record in zip(rs, records)]
            for key in ("makespan", "ttft99", "tbt99"):
                sums[key+"_vs_"+ref] = [sum((x[key] > y[key])-(x[key] < y[key]) == s
                                            for x, y in pairs) for s in (-1, 0, 1)]
            sums["joint_vs_"+ref] = sum(all(x[key] < y[key] for key in
                                          ("makespan", "ttft99", "tbt99")) for x, y in pairs)
        result[name] = sums
    return result


def deadline_cap(stages, weights, limit):
    """Label each path by length and the smallest interval cost on its blocking arcs."""
    r, x, d = {(0, None)}, set(), []
    def shift(paths_, delay):
        return {(length+delay, bound) for length, bound in paths_}
    for i, (a, b, c) in enumerate(stages):
        r = shift(r, a)
        for j in range(i):
            cost = sum(weights[j:i+1])
            r.update((t, cost if bound is None else min(bound, cost)) for t, bound in d[j])
        x = shift(x | r, b)
        d.append(shift(x | (d[-1] if d else set()), c))
    limits = [bound for length, bound in d[-1] if length > limit]
    return None if None in limits else max([*weights, *limits])


def stress(record):
    w = tuple(j["w"] for j in record["jobs"])
    size, B = record["size"], record["B"]
    stages = [(2*j["p"], j["w"]/B, 2*j["q"]) for j in record["jobs"]]
    seq = [Job(**j) for j in record["jobs"]]
    caps = {sum(w[i:k])-1 for i in range(len(w)) for k in range(i+2, len(w)+1)}
    caps = sorted(t for t in caps if t >= max(w))
    leaks = Counter()
    for t in caps:
        for name in ("nearest", "fluid", "exact"):
            costs = []
            for j in seq:
                raw = F(j.length+j.tokens, size)
                proxy = {"nearest": max(1, int(raw+F(1, 2))), "fluid": raw, "exact": -(-raw//1)}
                costs.append(proxy[name]*j.groups)
            trace = simulate(stages, costs, t)
            leaks[name] += sum(residency(trace, w, start) > t for _, start, _, _ in trace)
    check(leaks["exact"] == 0, "stress capacity")
    time = record["arms"]["naive"]["makespan"]
    safe = deadline_cap(stages, w, time)
    peak = record["arms"]["naive"]["peak_pages"]
    check(max(w) <= safe <= peak, "buffer hierarchy")
    check(simulate(stages, w, safe)[-1][-1] == time, "deadline sufficient")
    if safe > max(w):
        check(simulate(stages, w, safe-1)[-1][-1] > time, "deadline necessary")
    return dict(capacities=caps, overflows=dict(leaks), same_time=safe, no_wait=peak)


def small_cases():
    # Dominance on just one outer machine suffices.
    # Check both one-sided sufficient regimes, and the exact diagonal criterion.
    pool = ((1, 1, 2), (2, 2, 2), (1, 3, 4), (4, 2, 1), (3, 1, 2), (2, 1, 3))
    orders = list(permutations(range(3)))
    counts = Counter()
    for ts in product(pool, repeat=3):
        maximum = max(y for _, y, _ in ts)
        sufficient = maximum <= max(min(a for a, _, _ in ts), min(c for _, _, c in ts))
        costs = {}
        for order in orders:
            stages = tuple(ts[j] for j in order)
            terms = cuts(stages)
            diagonal = max(terms[i, i] for i in range(3))
            direct = flow(stages, (0,)*3)[-1][-1]
            check(matrix_product(stages) == direct == max(terms.values()), "matrix cuts")
            if sufficient:
                check(direct == diagonal, "diagonal reduction")
            elif direct == diagonal:
                counts["diagonal_without_bound"] += 1
            costs[order] = direct
        if sufficient:
            check(costs[johnson(ts, True)] == min(costs.values()), "augmented rule")
        for label, method in (("outer", False), ("augmented", True)):
            if costs[johnson(ts, method)] > min(costs.values()):
                counts[label+"_losses"] += 1
        weights = tuple(t[1] for t in ts)
        target = costs[(0, 1, 2)]
        peak = max(sum(w for w, row_ in zip(weights, flow(ts, (0,)*3))
                       if row_[1] <= t < row_[3]) for t in range(target))
        bound = deadline_cap(ts, weights, target)
        check(deadline_cap(ts, weights, target-1) is None, "deadline impossible")
        for cap in range(max(weights), sum(weights)+1):
            indices = releases(weights, cap)
            trace = flow(ts, indices)
            check(trace == simulate(ts, weights, cap), "release oracle")
            check((trace[-1][-1] <= target) == (cap >= bound), "deadline cut")
            check(all(t == r for t, r, _, _ in trace) == (cap >= peak), "no waiting cut")
            # Interpret a,c as twice the original works. B=1 and theta=1/2.
            work = [(F(a, 2), F(c, 2), b) for a, b, c in ts]
            full, starts = paths(work, indices)
            for t in (trace[-1][-1]-1, trace[-1][-1], trace[-1][-1]+1):
                check(feasible(boundary(full, F(1, 2), t), 1) == (trace[-1][-1] < t),
                      "strict boundary")
            for i, group in enumerate(starts):
                check(max(2*p + 2*q + w for p, q, w in group) == trace[i][3]-ts[i][2],
                      "decode start")
    return dict(counts)


def controls():
    invalid = [("zero length", pages, (0, 1, 1, 16, 1)),
               ("fractional size", pages, (2, 1, 1, F(1, 2), 1)),
               ("negative growth", pages, (1, 1, -1, 16, 1)),
               ("negative horizon", pages, (1, -1, 1, 16, 1)),
               ("zero page", pages, (1, 0, 1, 0, 1)),
               ("zero groups", pages, (1, 0, 1, 1, 0)),
               ("boolean count", releases, ((True,), 2)),
               ("empty", releases, ((), 2)),
               ("negative pinned", releases, ((1,), 2, -1)),
               ("fractional cap", releases, ((1,), F(3, 2))),
               ("zero cost", releases, ((0,), 1)),
               ("mutable input", releases, ([1], 2)),
               ("blocked tail", releases, ((4, 1), 3)),
               ("pinned head", releases, ((3, 1), 4, 2))]
    for name, fn, args in invalid:
        try:
            fn(*args)
        except guard["Invalid"]:
            continue
        raise Failure(name)
    check(pages(16, 0, 7, 16, 2) == 2 and pages(16, 1, 1, 16, 2) == 4, "ceiling")
    check(releases((1, 1, 2, 1, 1), 3, 1) == (0, 0, 2, 3, 3), "free equality")
    check(simulate([(1, 1, 1)]*2, (4, 1), 3) is None, "giant head")
    check(simulate([(1, 1, 1)]*2, (3, 1), 3)[1][1] == 3, "transient wait")
    sample = ((1, 1, 2), (1, 1, 1), (1, 1, 1))
    check(deadline_cap(sample, (1, 1, 1), 6) == 2, "slack absorbs wait")
    check(flow(sample, (0, 0, 1))[-1] == (3, 4, 5, 6), "blocking recurrence")
    check(matrix_product(sample) == 6, "matrix")
    check(residency([(1, 1, 2, 3), (3, 3, 4, 5)], (2, 3), 3) == 3, "half open")
    check(p99(range(1, 121)) == 119, "rank")
    check(not feasible(F(1, 2), F(1, 2)), "strict tie")
    check(boundary([(1, 1, 1)], F(1, 2), 6) == F(1, 2), "crossover")
    check(boundary([(1, 1, 1)], F(1, 8), 6) is None, "split obstruction")
    check(boundary([(1, F(1, 2), 1)], F(1, 2), F(9, 2)) == F(2, 3), "first token")
    check(not feasible(boundary([(0, 1, 0)], F(1, 2), 2), 10), "gap tie")
    check(flow([(2, 4, 2)], (0,))[-1][-1] == 8, "slow link")
    check(opt["real"](4, 2, 4, 2) == (4, 0, 0, 1), "rational root")
    check(opt["minimum"]([(1, 4, 1)])[1] == (1, 0, 0, 3), "square root split")
    pair_work = [(1, 4, 1)]*2
    pair_paths, _ = paths(pair_work, (0, 0))
    best, theta, _ = opt["minimum"](pair_paths)
    check(theta == (-1, 1, 8, 7) and best == (10, 2, 8, 1), "finite split")
    for k in range(1, 8):
        t = F(k, 8)
        for B in (F(1, 4), F(1, 2), F(2, 3), F(1), F(10)):
            stage = [(1/t, 1/B, 1/(1-t))]
            time = flow(stage, (0,))[-1][-1]
            got = time < 6 and time-F(1, 2)/(1-t) < F(9, 2) and F(1, 2)/(1-t) < F(3, 2)
            tests = [(1, 1, 1, 6), (1, F(1, 2), 1, F(9, 2)), (0, F(1, 2), 0, F(3, 2))]
            ok = True
            for a, c, y, m in tests:
                v = m-y/B
                ok = ok and v > 0 and v*t*t - (v+a-c)*t+a < 0
            check(got == ok, "split polynomial")
    check(opt["minimum"]([(1, 2, 1), (2, 1, 1)])[1] == (1, 0, 0, 2), "kink")
    check(opt["radical_sign"](3, -2, 2) == 1, "radical sign")
    for a in range(1, 6):
        for c in range(1, 6):
            for b in range(1, 6):
                for d in range(1, 6):
                    # Compare exact algebraic roots to a second test via squared integers.
                    left = opt["stationary"]((a, c, 0))
                    right = opt["stationary"]((b, d, 0))
                    check(left.compare(right) == (a*d > b*c)-(a*d < b*c), "root order")
    for ts, good, bad in [(((3, 3, 4), (4, 1, 5)), 14, 15),
                          (((2, 6, 3), (3, 6, 5)), 18, 19)]:
        check(johnson(ts, False) == (0, 1), "outer order")
        check(max(cuts(ts).values()) == bad and max(cuts(ts[::-1]).values()) == good,
              "outer loses")
    check(johnson(((3, 3, 4), (4, 1, 5)), True) == (1, 0), "repair")
    blocked = ((3, 2, 2), (4, 1, 4))
    check(johnson(blocked, True) == (1, 0) and
          flow(blocked[::-1], (0, 1))[-1][-1] == 13 and
          flow(blocked, (0, 1))[-1][-1] == 12, "finite failure")
    check(sum(pages(16, 1, 1, 16, 1) for _ in range(2)) == 4 > 3 >= F(34, 16),
          "fluid leak")
    return [name for name, _, _ in invalid]


def generate():
    rejected = controls()
    losses = small_cases()
    records = [experiment(seed) for seed in range(102401, 102421)]
    for record in records:
        record["stress"] = stress(record)
    return dict(rejected=rejected, small=losses, checks=dict(checks),
                summary=summary(records), batches=records)


def main():
    if sys.argv[1:] == ["--controls"]:
        controls()
        small_cases()
        print("controls passed")
        return
    data = generate()
    content = (json.dumps(data, default=str, indent=2, sort_keys=True)+"\n").encode()
    if sys.argv[1:] == ["--emit"]:
        sys.stdout.buffer.write(content)
        return
    check(sys.argv[1:] == [], "arguments")
    check(content == (HERE/"certificate.json").read_bytes(), "certificate")
    print(json.dumps({k: v for k, v in data.items() if k != "batches"}, default=str, sort_keys=True))


if __name__ == "__main__":
    main()
