#!/usr/bin/env python3
"""Emit a reproducible budget certificate on stdout. Standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, product
import json
from math import ceil, factorial, floor, gcd, prod
from pathlib import Path
from random import Random


class Rejected(ValueError):
    """A false mathematical claim or an invalid instance."""


def check(ok, context):
    if not ok:
        raise Rejected(context)


def natural(x):
    return type(x) is int and x >= 0


def shape(w, caps=None):
    check(len(w) > 0 and all(natural(k) and k > 0 for k in w), "weight")
    if caps is not None:
        check(len(w) == len(caps) and all(map(natural, caps)), "box")


def dot(w, x):
    return sum(a * b for a, b in zip(w, x, strict=True))


def feasible(w, x, budget, menu=None):
    shape(w)
    check(natural(budget) and len(x) == len(w) and all(map(natural, x)), "domain")
    check(menu is None or all(a in menu for a in x), "menu")
    check(dot(w, x) <= budget, "over capacity")


def cells(w, caps=None):
    """Signed translations for the box [0, U+1)."""
    if caps is None:
        yield 1, 0
        return
    for mask in product((0, 1), repeat=len(w)):
        yield (-1) ** sum(mask), sum(k * (u + 1) * m
                                     for k, u, m in zip(w, caps, mask, strict=True))


def sandwich(w, t, caps=None):
    shape(w, caps)
    check(type(t) is int, "threshold")
    n = len(w)
    translations = list(cells(w, caps))

    def volume(x):
        return Q(sum(sign * max(x - shift, 0) ** n for sign, shift in translations),
                 factorial(n) * prod(w))

    return volume(t + 1), volume(t + sum(w))


def counts(w, limit):
    # The slack variable has weight one. Each update appends one free coordinate.
    row = [1] * (limit + 1)
    for k in w:
        for i in range(k, limit + 1):
            row[i] += row[i - k]
    return row


def boxed_count(w, t, caps, row):
    return sum(sign * row[t - shift] for sign, shift in cells(w, caps) if shift <= t)


def menu_count(w, t):
    # Slice by exactly which layers take the isolated 8-bit level.
    total = low = high = 0
    for mask in product((0, 1), repeat=len(w)):
        active = tuple(k for k, fixed in zip(w, mask) if not fixed)
        residual = t - 8 * dot(w, mask) - 2 * sum(active)
        if residual < 0:
            continue
        if not active:
            total, low, high = total + 1, low + 1, high + 1
            continue
        caps = (2,) * len(active)
        total += boxed_count(active, residual, caps, counts(active, residual))
        lo, hi = sandwich(active, residual, caps)
        low, high = low + lo, high + hi
    return low, total, high


def enumerate_costs(w, caps, limit):
    # Independent depth-first walk, without generating functions or signed shifts.
    bins = [0] * (limit + 1)

    def visit(i, cost):
        if i == len(w):
            bins[cost] += 1
            return
        stop = (limit - cost) // w[i]
        if caps is not None:
            stop = min(stop, caps[i])
        for a in range(stop + 1):
            visit(i + 1, cost + a * w[i])

    visit(0, 0)
    return bins


MENU = (2, 3, 4, 8)
SEEDS = range(81001, 81021)


def lattice_suite():
    instances = menus = 0
    for n in range(1, 6):
        for j in range(6):
            w = tuple(1 + (j + 3 * i + i * j) % 6 for i in range(n))
            caps = tuple((i + j) % 4 for i in range(n))
            row = counts(w, 20)
            for box in (None, caps):
                total = 0
                for t, mass in enumerate(enumerate_costs(w, box, 20)):
                    total += mass
                    lo, hi = sandwich(w, t, box)
                    check(lo <= total <= hi, "clipped volume")
                    check(boxed_count(w, t, box, row) == total, "signed count")
                    if box is None:
                        # Recheck the original open cut at t+1, with the looser shift.
                        d = factorial(n) * prod(w)
                        check((t + 1) ** n <= d * total <= (t + 1 + sum(w)) ** n,
                              "open cut")
                        instances += 1
            for b in MENU:
                t = b * sum(w)
                lo, count, hi = menu_count(w, t)
                actual = sum(dot(w, a) <= t for a in product(MENU, repeat=n))
                check(lo <= actual == count <= hi, "sparse alphabet")
                menus += 1
            s = sum(w)
            if s > 1:
                for t in (1, s - 1):
                    b = Q(t, s)
                    down, up = floor(b), ceil(b)
                    check(dot(w, [b] * n) == t and
                          max(dot(w, [up] * n) - t, t - dot(w, [down] * n)) == s - 1,
                          "attained rounding guard")
    for k in range(2, 35):
        # One binary layer at x = (k - 1) / k loses exactly k - 1 units.
        check(counts((k,), k - 1)[-1] == 1, "sharp residual")
        plan = kv_pack([k, k], 2 * k - 1)
        check(len(plan) == 1 and (2 * k - 1) - k * len(plan) == k - 1, "sharp KV")
        check(prefix([k, k], 2 * k - 1)[1] == [0, 1], "nearest overflow")
    check(instances >= 400, "lattice coverage")
    return dict(closed_and_open=instances, capped=instances, sparse=menus)


def valuation(x):
    check(type(x) is int and x != 0, "valuation domain")
    return (x & -x).bit_length() - 1


def invariants(rows):
    """Two columns. The determinantal divisors are independent of construction."""
    check(len(rows) >= 2 and all(len(r) == 2 and all(type(v) is int for v in r)
                                for r in rows), "integer map")
    d = gcd(*(v for r in rows for v in r))
    minors = gcd(*(a * d1 - b * c for (a, b), (c, d1) in combinations(rows, 2)))
    check(minors > 0 and minors % (d * d) == 0, "full column rank")
    return d, minors // d


def observed_kernel(rows, width):
    modulus = 1 << width
    common, size = modulus, 0
    for x in range(modulus):
        for y in range(modulus):
            if all((a * x + b * y) % modulus == 0 for a, b in rows):
                common = gcd(common, x, y)
                size += 1
    return valuation(common), size


def matrix_suite():
    rng = Random(701)
    covered = {}
    for family in ("scales", "butterfly", "tall"):
        seen = set()
        while len(seen) < 1000:
            a = rng.choice((1, 3, 5)) << rng.randrange(3)
            b = a * (rng.choice((1, 3)) << rng.randrange(4))
            h, k, t = (rng.randint(-20, 20) for _ in range(3))
            # R = [[1,h],[k,1+hk]]. The final column of its inverse is (-h,1).
            r = (a, a * h)
            s = (b * k, b * (1 + h * k))
            if family == "butterfly":
                r, s = tuple(map(sum, zip(r, s))), tuple(x - y for x, y in zip(r, s))
            rows = (r, tuple(y + t * x for x, y in zip(r, s)))
            if family == "tall":
                rows += (tuple(3 * x - 2 * y for x, y in zip(*rows)),)
            if rows in seen:
                continue
            seen.add(rows)
            factors = invariants(rows)
            check(factors == (a, b * (2 if family == "butterfly" else 1)), "Smith factors")
            f, g = map(valuation, factors)
            width = 2 + len(seen) % 4
            bits = max(0, width - g)
            check(observed_kernel(rows, width) ==
                  (bits, 1 << (min(f, width) + min(g, width))), "kernel enumeration")
            # In butterfly coordinates the first row must vanish as well.
            u = -b // a if family == "butterfly" else 0
            direction = ((1 + h * k) * u - h, 1 - k * u)
            delta = tuple(z << bits for z in direction)
            check(valuation(gcd(*delta)) == bits and
                  all(dot(row, delta) % (1 << width) == 0 for row in rows), "right witness")
        covered[family] = len(seen)
    return covered


def output_suite():
    # M = D V, V = [[1,k],[0,1]]. Exhaust the kernel again for each output row.
    cases = 0
    for k, f, g in product((-2, 1, 3), (0, 1), (1, 2, 4)):
        rows = ((1 << f, k << f), (0, 1 << g))
        sols = solve_fibre(rows, (0, 0), 4)
        for a, b in product(range(-2, 3), repeat=2):
            actual = gcd(16, *(a * x + b * y for x, y in sols))
            predicted = gcd(16, a << (4 - f), (b - a * k) << (4 - g))
            check(actual == predicted, "linear readout precision")
            cases += 1
    return cases


def range_bits(exponents, bits):
    check(exponents and all(type(i) is int for i in exponents)
          and natural(bits) and bits > 0, "scale domain")
    aligned = [1 << (e - min(exponents)) for e in exponents]
    return ((2 ** bits - 1) * sum(aligned)).bit_length()


def carry_suite():
    cases = 0
    for exps in product(range(-2, 3), repeat=3):
        for b in (1, 2, 3):
            width = range_bits(exps, b)
            spread = max(exps) - min(exps)
            check(b + spread <= width <= b + spread + 2, "carry guards")
            maximum = max(sum(v << (e - min(exps)) for v, e in zip(q, exps))
                          for q in product(range(1 << b), repeat=3))
            check(1 << (width - 1) <= maximum < 1 << width, "width minimality")
            cases += 1
    return cases


def water(w, log_h, budget):
    """Solve b_i = clip(log_h_i/2 + offset, 2, 8) by linear interpolation."""
    knots = sorted({Q(2 * b - h, 2) for h in log_h for b in (2, 8)})

    def allocation(z):
        return [min(Q(8), max(Q(2), Q(h, 2) + z)) for h in log_h]

    for left, right in zip(knots, knots[1:]):
        low, high = dot(w, allocation(left)), dot(w, allocation(right))
        if low <= budget < high:
            z = left + (right - left) * (budget - low) / (high - low)
            x = allocation(z)
            check(dot(w, x) == budget, "water constraint")
            for b, h in zip(x, log_h):
                level = h - 2 * b + 2 * z
                check(level == 0 or b == 2 and level <= 0 or b == 8 and level >= 0,
                      "water multiplier")
            return x
    raise Rejected("budget outside water test")


def distortion(w, log_h, x):
    return sum(k << (h + 16 - 2 * b) for k, h, b in zip(w, log_h, x, strict=True))


def continuous_interval(w, log_h, x):
    """Outward integer enclosure for the scaled water loss. No logarithm calls."""
    lower = upper = 0
    for k, h, b in zip(w, log_h, x, strict=True):
        exponent = 16 + h - 2 * b
        # Find floor(k * 2^exponent) by comparing positive integer powers.
        d = exponent.denominator
        rhs = k ** d << exponent.numerator
        left, right = 0, (k << (16 + h)) + 1
        while left + 1 < right:
            mid = (left + right) // 2
            if mid ** d <= rhs:
                left = mid
            else:
                right = mid
        check(left ** d <= rhs < right ** d, "outward enclosure")
        lower += left
        upper += left if left ** d == rhs else right
    return lower, upper


def discrete(w, log_h, budget):
    # Each reachable spend retains the cheapest prefix and its base-four encoding.
    states = {0: (0, 0)}
    for k, h in zip(w, log_h, strict=True):
        new = {}
        for i, b in enumerate(MENU):
            price, loss = k * b, k * 2 ** h * 4 ** (8 - b)
            for cost, (prev, code) in states.items():
                used = cost + price
                if used <= budget:
                    candidate = (prev + loss, code * 4 + i)
                    if used not in new or candidate < new[used]:
                        new[used] = candidate
        states = new
    best, negative_cost, code = min((v, -k, c) for k, (v, c) in states.items())
    x = [MENU[(code >> (2 * j)) % 4] for j in reversed(range(len(w)))]
    check(dot(w, x) == -negative_cost and distortion(w, log_h, x) == best, "DP trace")
    return x


def random_upgrades(w, budget, rng):
    levels = [0] * len(w)
    left = budget - 2 * sum(w)

    def price(i):
        return w[i] * (MENU[levels[i] + 1] - MENU[levels[i]])

    while True:
        choices = [i for i in range(len(w)) if levels[i] < 3 and price(i) <= left]
        if not choices:
            return [MENU[i] for i in levels]
        i = rng.choice(choices)
        left -= price(i)
        levels[i] += 1


def layer_trials(seed):
    rng = Random(seed)
    w = [4 * rng.randint(12, 20) for _ in range(32)]
    log_h = [rng.randrange(5) + max(0, 4 - min(i, 31 - i)) +
             (5 if rng.randrange(16) == 0 else 0) for i in range(32)]
    trials = {}
    for p in (9, 10, 12, 16):
        t = p * sum(w) // 4
        x = water(w, log_h, t)
        plans = {
            "nearest": [min(MENU, key=lambda b: (abs(b - a), -b)) for a in x],
            "lower": [max(b for b in MENU if b <= a) for a in x],
            "dp": discrete(w, log_h, t),
            "uniform": [p // 4] * len(w),
            "random": random_upgrades(w, t, Random(seed * 100 + p)),
        }
        records = {}
        optimum = distortion(w, log_h, plans["dp"])
        lo, hi = continuous_interval(w, log_h, x)
        # These strict outer comparisons are checked on this data, not assumed
        # of every outward-rounded interval (which may straddle equality).
        check(0 < lo <= hi <= optimum and optimum < 256 * lo, "loss interval")
        for method, plan in plans.items():
            used = dot(w, plan)
            loss = distortion(w, log_h, plan)
            if method != "nearest" or used <= t:
                feasible(w, plan, t, MENU)
                check(optimum <= loss, "discrete dominance")
            if method == "nearest":
                check(abs(t - used) <= 2 * sum(w), "nearest menu guard")
            if method == "lower":
                check(0 <= t - used < 4 * sum(w), "lower menu guard")
            records[method] = dict(limit=t, loss=loss, waste=max(t - used, 0),
                                   excess=max(used - t, 0), violations=int(used > t))
        records["dp"].update(continuous_lo=lo, continuous_hi=hi)
        trials[str(Q(p, 4))] = records
    return trials


def kv_pack(costs, capacity):
    # Among all maximum-size sets, maximise bytes reserved. Bit j means spend j.
    mask = (1 << (capacity + 1)) - 1
    history = [[1] + [0] * len(costs)]
    for k in costs:
        prev = history[-1]
        history.append([1] + [a | ((b << k) & mask) for a, b in zip(prev[1:], prev)])
    count = max(i for i, row in enumerate(history[-1]) if row)
    used = history[-1][count].bit_length() - 1
    selected = []
    for i in reversed(range(len(costs))):
        if (history[i][count] >> used) & 1:
            continue
        selected.append(i)
        count -= 1
        used -= costs[i]
    check(used == count == 0, "packing trace")
    return selected


def prefix(costs, capacity):
    order = sorted(range(len(costs)), key=costs.__getitem__)
    left = capacity
    for j, i in enumerate(order):
        if costs[i] > left:
            return order[:j], order[:j + int(2 * left >= costs[i])], j + Q(left, costs[i])
        left -= costs[i]
    return order, order, Q(len(order))


def dp_suite():
    rng = Random(172)
    for _ in range(64):
        w = [rng.randint(1, 9) for _ in range(5)]
        h = [rng.randrange(9) for _ in w]
        budget = rng.randint(2 * sum(w), 8 * sum(w))
        best = min(distortion(w, h, x) for x in product(MENU, repeat=5)
                   if dot(w, x) <= budget)
        check(distortion(w, h, discrete(w, h, budget)) == best, "small bit oracle")
        capacity = rng.randint(0, sum(w))
        pack = kv_pack(w, capacity)
        all_plans = [(sum(x), dot(w, x)) for x in product((0, 1), repeat=5)]
        check((len(pack), sum(w[i] for i in pack)) ==
              max((j, c) for j, c in all_plans if c <= capacity), "small KV oracle")
    return 64


def kv_trials(seed):
    rng = Random(seed + 100000)
    null = Random(seed + 200000)
    metrics = defaultdict(Counter)
    limit = 1600
    for _ in range(64):
        horizon = rng.randint(8, 256)
        page_costs, raw, sizes = [], [], []
        for _ in range(24):
            prompt = rng.randint(32, rng.choice((512, 2048, 4096)))
            growth = rng.randint(1, 4)
            size = rng.choice((1, 2, 4))
            tokens = prompt + horizon * growth
            sizes.append(size)
            raw.append(size * tokens)
            page_costs.append(size * ((tokens + 15) // 16))
        floor, rounded, fluid = prefix(page_costs, limit)
        raw_plan, _, _ = prefix(raw, 16 * limit)
        order = list(range(24))
        null.shuffle(order)
        first, remaining = [], limit
        for i in order:
            if page_costs[i] <= remaining:
                first.append(i)
                remaining -= page_costs[i]
        guarded = kv_pack(page_costs, limit)
        check(len(guarded) == len(floor) <= fluid < len(guarded) + 1, "fluid gap")
        check(sum(page_costs[i] for i in guarded) >= sum(page_costs[i] for i in floor),
              "packing dominance")
        for name, ids in (("guarded", guarded), ("floor", floor), ("nearest", rounded),
                          ("unpaged_floor", raw_plan), ("random", first)):
            selection = [int(i in ids) for i in range(24)]
            used, useful = dot(page_costs, selection), dot(raw, selection)
            check(sum(selection) == len(ids) and 0 <= 16 * used - useful <=
                  15 * dot(sizes, selection), "padding")
            stats = metrics[name]
            stats.update(windows=1, admitted=len(ids), violations=int(used > limit),
                         excess=max(used - limit, 0), reserved=used, capacity=limit,
                         token_units=useful, padding=16 * used - useful)
            if used <= limit:
                stats.update(safe_windows=1, safe_reserved=used, safe_useful=useful)
            if name in ("guarded", "floor", "random"):
                feasible(page_costs, selection, limit)
                if len(ids) < 24:
                    gap = min(k for i, k in enumerate(page_costs) if not selection[i]) - 1
                    slack = limit - used
                    check(0 <= slack <= gap, "maximal admission")
                    stats.update(constrained=1, slack=slack, slack_bound=gap,
                                 equality=int(slack == gap))
    return dict(metrics)


def solve_fibre(matrix, rhs, width):
    # Lift ALL preimages one bit at a time, without a Smith basis or a division.
    sols = [(0, 0)]
    for j in range(width):
        step = 1 << j
        mask = 2 * step - 1
        sols = [(x, y) for a, b in sols for x in (a, a + step) for y in (b, b + step)
                if all((u * x + v * y - r) & mask == 0
                       for (u, v), r in zip(matrix, rhs, strict=True))]
    check(bool(sols), "consistent observation")
    return sols


def common_bits(sols, width):
    x, y = sols[0]
    return valuation(gcd(1 << width, *(a - x for a, _ in sols), *(b - y for _, b in sols)))


def line(points):
    n = len(points)
    sx, sy = map(sum, zip(*points))
    xx = n * sum(x * x for x, _ in points) - sx * sx
    yy = n * sum(y * y for _, y in points) - sy * sy
    xy = n * sum(x * y for x, y in points) - sx * sy
    return Q(xy, xx), Q(xy * xy, xx * yy)


def solve_trials(seed):
    rng = Random(seed + 300000)
    losses = list(range(7))
    permuted = losses.copy()
    rng.shuffle(permuted)
    metrics = defaultdict(Counter)
    for f in losses:
        # U diag(1, 2^f) V, two integer shears. A fixed dyadic attention row
        # (q,16-q)/16 mixes two signed value vectors in units of 1/16.
        u, v = rng.randint(1, 9), rng.randint(1, 9)
        rows = ((1, v), (u, u * v + (1 << f)))
        q = rng.randint(1, 15)
        x = [q * rng.randint(-127, 127) + (16 - q) * rng.randint(-127, 127)
             for _ in range(2)]
        detected = valuation(invariants(rows)[-1])
        check(detected == f, "scale detection")
        for name, extra in (("matched", detected), ("permuted", permuted[f]), ("uniform", 3)):
            stats = metrics[name]
            points = []
            for target in range(3, 9):
                width = target + extra
                modulus = 1 << width
                rhs = [dot(r, x) % modulus for r in rows]
                sols = solve_fibre(rows, rhs, width)
                bits = common_bits(sols, width)
                check(bits == max(0, width - detected) and
                      tuple(a % modulus for a in x) in sols, "reconstruction")
                check(len(sols) == 1 << min(width, f), "preimage count")
                check(all((a + v * b) % modulus == rhs[0] for a, b in sols),
                      "recoverable linear output")
                if detected:
                    a, b = sols[0]
                    other = ((a - (v << bits)) % modulus, (b + (1 << bits)) % modulus)
                    check(other != (a, b) and other in sols, "explicit alias")
                stats.update(trials=1, width=width, shortfall=max(0, target - bits),
                             hits=int(bits >= target), exact_target=int(bits == target),
                             correct_predictions=int(bits == max(0, width - detected)),
                             lost=width - bits)
                points.append((width, bits))
            if name == "matched":
                slope, r2 = line(points)
                check(Q(9, 10) <= slope <= Q(11, 10) and r2 >= Q(19, 20), "diameter slope")
                check(slope == r2 == 1, "unit slope")
                stats.update(unit_slope_perfect_fit=1)
    check(len({s["width"] for s in metrics.values()}) == 1, "equal width")
    return dict(metrics)


def mutations():
    def check_volume(w, t, lo, hi):
        exact = sum(enumerate_costs(w, None, t))
        check(lo <= exact <= hi, "false volume")

    def kernel_claim(rows, width, bits):
        check(observed_kernel(rows, width)[0] == bits, "false precision")

    def wrong_box():
        # Using U instead of U+1 subtracts the admissible endpoint.
        row = counts((2,), 4)
        check(row[4] - row[4 - 2 * 2] == sum(enumerate_costs((2,), (2,), 4)), "box endpoint")

    def wrong_guard():
        # Single 4-to-8 jump at x=6. Tie upwards costs two extra bits.
        rounded = min(MENU, key=lambda b: (abs(b - 6), -b))
        check(rounded - 6 <= 1, "menu gap")

    def wrong_carry():
        check(3 + 2 >= range_bits((0, 2, 2), 3), "omitted carry")

    probes = [
        ("missing weight shift", "false volume", lambda: check_volume((2, 3), 1, 0, Q(1, 12))),
        ("missing factorial", "false volume", lambda: check_volume((1, 1), 5, 25, 49)),
        ("open treated as closed", "false volume", lambda: check_volume((1,), 0, 0, 0)),
        ("wrong cap translation", "box endpoint", wrong_box),
        ("missing menu holes", "menu", lambda: feasible((1,), (5,), 8, MENU)),
        ("accepted overflow", "over capacity", lambda: feasible((2, 3), (1, 1), 4)),
        ("fractional weight", "weight", lambda: sandwich((Q(3, 2),), 4)),
        ("boolean weight", "weight", lambda: sandwich((True,), 4)),
        ("zero weight", "weight", lambda: sandwich((0,), 4)),
        ("fractional level", "domain", lambda: feasible((2,), (Q(1, 2),), 1)),
        ("precision plus one", "false precision",
         lambda: kernel_claim(((1, 1), (1, -1)), 4, 4)),
        ("determinant loss", "false precision", lambda: kernel_claim(((2, 0), (0, 2)), 4, 2)),
        ("odd part costs bits", "false precision", lambda: kernel_claim(((1, 0), (0, 3)), 4, 3)),
        ("negative digits", "false precision", lambda: kernel_claim(((1, 0), (0, 8)), 2, -1)),
        ("rank defect", "full column rank", lambda: invariants(((1, 2), (2, 4)))),
        ("inconsistent solve", "consistent observation",
         lambda: solve_fibre(((1, 0), (0, 2)), (0, 1), 3)),
        ("no carry bit", "omitted carry", wrong_carry),
        ("unit guard on sparse menu", "menu gap", wrong_guard),
        ("missing final page", "over capacity", lambda: feasible(((17 + 15) // 16,), (1,), 1)),
    ]
    killed = []
    for name, reason, probe in probes:
        try:
            probe()
        except Rejected as exc:
            check(str(exc) == reason, "unrelated rejection")
            killed.append(name)
        else:
            raise Rejected("surviving mutation " + name)
    check(len(set(killed)) >= 10, "mutation coverage")
    return killed


def pool(batches):
    totals = defaultdict(Counter)
    for batch in batches:
        for method, record in batch.items():
            totals[method].update(record)
    return dict(totals)


def layers_summary(batches):
    totals = pool(batches)
    for stats in totals.values():
        stats["loss_over_uniform"] = str(Q(stats["loss"], totals["uniform"]["loss"]))
    dp = totals["dp"]
    dp["ratio_to_water_lower"] = str(Q(dp["loss"], dp["continuous_hi"]))
    dp["ratio_to_water_upper"] = str(Q(dp["loss"], dp["continuous_lo"]))
    return totals


def joint_suite():
    # Translate a target on each modular solve into a lower width before counting.
    rng = Random(112)
    tests = 0
    for _ in range(100):
        w = tuple(rng.randint(1, 4) for _ in range(3))
        targets = tuple(rng.randint(1, 3) for _ in w)
        maps = [((1, i), (0, 1 << rng.randrange(4))) for i in range(3)]
        offsets = tuple(t + valuation(invariants(m)[1]) for t, m in zip(targets, maps))
        caps = tuple(rng.randint(0, 3) for _ in w)
        upper = tuple(l + c for l, c in zip(offsets, caps))
        t = dot(w, offsets) + rng.randint(-1, dot(w, caps))
        allowed = []
        for m, target, bound in zip(maps, targets, upper):
            allowed.append([l for l in range(1, bound + 1)
                            if common_bits(solve_fibre(m, (0, 0), l), l) >= target])
        measured = sum(dot(w, widths) <= t for widths in product(*allowed))
        residual = t - dot(w, offsets)
        lo, hi = sandwich(w, residual, caps)
        exact = boxed_count(w, residual, caps, counts(w, max(0, residual)))
        check(lo <= measured == exact <= hi, "width floor translation")
        tests += 1
    return tests


def main():
    exact = dict(lattice=lattice_suite(), matrices=matrix_suite(), carry=carry_suite(),
                 joint=joint_suite(), outputs=output_suite(),
                 tiny_pairs=dp_suite(), rejected=mutations())
    records = {str(seed): dict(layers=layer_trials(seed), kv=kv_trials(seed),
                               solves=solve_trials(seed)) for seed in SEEDS}
    by_budget = {p: layers_summary([r["layers"][p] for r in records.values()])
                 for p in ("9/4", "5/2", "3", "4")}
    merged = layers_summary([a for r in records.values() for a in r["layers"].values()])
    kv = pool(r["kv"] for r in records.values())
    for s in kv.values():
        if s["safe_windows"]:
            s["safe_utilisation"] = str(Q(s["safe_reserved"], s["safe_windows"] * 1600))
        if s["slack_bound"]:
            s["slack_fraction"] = str(Q(s["slack"], s["slack_bound"]))
    result = dict(schema="simplex_smith.v1", verdict="PASS", exact=exact,
                  layers=by_budget, pooled_layers=merged, kv=kv,
                  solves=pool(r["solves"] for r in records.values()), seeds=records,
                  verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
