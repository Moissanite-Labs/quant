"""Finite certificates over integers and rationals. No floating-point softmax."""
from fractions import Fraction as Q
from itertools import product
import json

PAIRS = ((2, 4), (3, 3), (4, 2))


def check(condition, name):
    if not condition:
        raise RuntimeError(name)


def average(p, v):
    return sum(a*b for a, b in zip(p, v, strict=True))


def normalise(weights):
    check(min(weights) > 0, "positive masses")
    total = sum(weights)
    return [Q(w, total) for w in weights]


def response(p, v, factors, noise):
    # The finite key, value and interaction terms use the clean probabilities.
    o = average(p, v)
    mean = average(p, factors)
    dp = [w*(r-mean)/mean for w, r in zip(p, factors)]
    key = average(dp, v)
    value = average(p, noise)
    cross = average(dp, noise)
    new = normalise([x*y for x, y in zip(p, factors)])
    truth = average(new, [x+y for x, y in zip(v, noise)]) - o
    check(key + value + cross == truth, "finite decomposition")
    return truth**2


def grid(x, b):
    check(-1 <= x < 1, "grid range")
    return Q(2*((x+1)*2**(b-1) // 1)+1, 2**b)-1


def deterministic(second):
    v = (Q(31, 32), Q(second, 32))
    flat = [response(normalise([1, 1]), v, [1, 1],
                     [grid(x, u)-x for x in v]) for b, u in PAIRS]
    check(flat == [Q(i, 1024) for i in (1, 9, 49)], "flat reversal")
    # q = 16 log(2), so a grid point j/16 has mass 2**j.
    counts = [0, 0, 0, 0]
    witness = None
    for i, j in product(range(-8, 9), repeat=2):
        keys = (Q(i, 16), Q(j, 16))
        p = normalise([Q(2)**i, Q(2)**j])
        losses = []
        for b, u in PAIRS:
            r = [Q(2)**int(16*(grid(x, b)-x)) for x in keys]
            losses.append(response(p, v, r, [grid(x, u)-x for x in v]))
        best = min(losses)
        win = losses.index(best) if losses.count(best) == 1 else 3
        counts[win] += 1
        if win == 2 and witness is None:
            witness = [keys, losses]
    check(sum(counts) == 289, "grid coverage")
    return dict(flat=flat, winners_then_ties=counts, key_win=witness)


def risk(a2, b, v):
    t2, u2 = Q(1, 4**b), Q(1, 4**v)
    return a2*t2 + (1+t2)*u2/2


def crossover():
    data = {}
    for a in ((0, 0), (1, 0), (1, 1), (2, 0), (4, 2)):
        a2 = sum(x*x for x in a)
        row = {}
        for b, v in product(range(2, 5), repeat=2):
            t, u = Q(1, 2**b), Q(1, 2**v)
            values = []
            for s, i, j in product((-1, 1), repeat=3):
                factors = [1+s*t, 1-s*t]
                values.append(sum(response([Q(1, 2)]*2, [x, -x], factors, e)
                                  for x, e in zip(a, ([i*u, j*u], [0, 0]))))
            check(sum(values)/8 == risk(a2, b, v), "eight corners")
            row[f"{b}{v}"] = sum(values)/8
        data[a2] = [row[f"{b}{v}"] for b, v in PAIRS]
        for base in range(2, 9):
            for shift in range(1, base):
                delta = risk(a2, base+shift, base-shift)-risk(a2, base, base)
                ratio = 4**shift
                check(delta == Q(ratio-1, 4**base) * (Q(1, 2)-Q(a2, ratio)),
                      "sharp threshold")
    return data


def finite_exchange():
    # In the logarithmic witness, all three widths merge the keys.
    p, values = normalise([1, 2]), [Q(31, 32), Q(-1, 32)]
    factors = [Q(2), Q(1)]
    rows = {}
    for b, v in PAIRS:
        errors = [grid(x, v)-x for x in values]
        isolated_k = response(p, values, factors, [0, 0])
        isolated_v = response(p, values, [1, 1], errors)
        joint = response(p, values, factors, errors)
        check(isolated_k == Q(1, 36) and isolated_v > 0, "isolated errors")
        check(joint == (Q(1, 6)+errors[0])**2, "cancellation")
        rows[f"{b}{v}"] = dict(isolated_ratio=isolated_k/isolated_v, joint=joint)
    for f in (Q(0), Q(1, 16), Q(1, 8), Q(5, 32), Q(1, 6)):
        masses = [Q(1, 2)-f, Q(1, 2)+f]
        losses = [response(masses, values, [1/x for x in masses],
                           [grid(x, v)-x for x in values]) for _, v in PAIRS]
        check((losses[2] < losses[1]) == (f > Q(5, 32)), "key cut")
        check((losses[0] < losses[1]) == (f < Q(1, 16)), "value cut")
        check((losses[2] == losses[0]) == (f == Q(1, 8)), "swap tie")
    return rows


def jacobian():
    # Compare matrix multiplication to the centred influence and its variance.
    p, v = normalise([2, 3, 5]), (1, -2, 4)
    o = average(p, v)
    jac = [[x*((i == j)-y) for j, y in enumerate(p)] for i, x in enumerate(p)]
    check(all(sum(r) == 0 for r in jac), "common shift")
    key = value = 0
    for h in product((-1, 1), repeat=3):
        d = average(v, [average(r, h) for r in jac])
        check(d == average(p, [(x-o)*z for x, z in zip(v, h)]), "Jacobian")
        key += d*d
        value += average(p, h)**2
    check(key/8 == sum((w*(x-o))**2 for w, x in zip(p, v)), "key variance")
    check(value/8 == sum(w*w for w in p), "value variance")
    return dict(key=key/8, value=value/8, ratio=key/value)


def margins():
    # q/sqrt(d) and per-token box half widths at unit radius.
    q = [Q(1), Q(-1, 2), Q(1, 2), Q(0)]
    scores, widths = (5, 4, 2, 0), (1, 1, 6, 12)
    bounds = []
    for i in range(4):
        for j in range(i+1, 4):
            support = (widths[i]+widths[j])*sum(map(abs, q))
            corners = [average(q, [y*widths[j]-x*widths[i]
                                    for x, y in zip(z[:4], z[4:])])
                       for z in product((-1, 1), repeat=8)]
            check(max(corners) == support, "box support")
            radius = (scores[i]-scores[j])/support
            check(min(scores[i]-scores[j]-radius*c for c in corners) == 0, "tie")
            bounds.append((i, j, radius))
    cut = [min(r for i, j, r in bounds if i < k <= j) for k in (1, 2, 3)]
    check(cut[0] == Q(5, 26) and cut[0] < Q(1, 4), "distant rival")
    return cut


def rotation_jump():
    # Omit the positive 1/sqrt(2) in the score. Token two is the zero vector.
    scores = {}
    for t in (Q(49, 100), Q(1, 2), Q(51, 100), Q(3, 5), Q(7, 10)):
        rotated_q = (-1-4*t, 4-t)
        clean = average(rotated_q, (1, t))/(1+t*t)
        check(clean == -1, "rotation invariance")
        scores[str(t)] = average(rotated_q, (1, round(t)))/(1+t*t)
        check((scores[str(t)] > 0) == (Q(1, 2) < t < Q(3, 5)), "basis cliff")
    return scores


def page(b, v):
    return 64 + 32*(b+v)


def paths(weights, cap, x, z):
    """Enumerate path labels (compute cycles, bytes) without bandwidth."""
    reserve = wire = {(0, 0)}
    decode = [{(0, 0)}]
    prefix = [0]
    for w in weights:
        check(0 < w <= cap, "oversized reservation")
        prefix.append(prefix[-1] + w)
        h = next(j for j, prior in enumerate(prefix) if prefix[-1]-prior <= cap)
        reserve = {(a+x, y) for a, y in reserve} | decode[h]
        wire = {(a, y+w) for a, y in reserve | wire}
        decode.append({(a+z, y) for a, y in wire | decode[-1]})
    return decode[-1]


def event_trace(weights, cap, bandwidth, x, z):
    """Independent FIFO simulator with half-open live reservations."""
    active = []
    trace = []
    released = wire = end = 0
    for w in weights:
        ready = released + x
        while active and active[0][0] <= ready:
            active.pop(0)
        while sum(size for _, size in active) + w > cap:
            check(bool(active), "deadlock")
            ready = active.pop(0)[0]
        released = ready
        wire = max(wire, released) + Q(w, bandwidth)
        end = max(end, wire) + z
        trace.append(end)
        active.append((end, w))
    return trace


def bandwidth_cut(labels, deadline):
    if any(a >= deadline for a, _ in labels):
        return None
    return max(Q(y, deadline-a) for a, y in labels)


def token_gap(w):
    # Four tokens per request. The comparator takes one cycle per token.
    work = 1 + Q(w, 256)
    cut = 1 - work/4
    fixed = Q(1, 2)
    for epsilon in (Q(-1, 128), 0, Q(1, 128)):
        for boundary, decode in ((fixed, Q(2)), (cut, work)):
            gap = decode/(4*(1-boundary-epsilon))
            check((gap < 1) == (epsilon < 0) and (gap == 1) == (epsilon == 0),
                  "token gap boundary")
    return dict(fixed=fixed, with_reads=cut)


def flow():
    cap, x, z, deadline = 448, 2, 2, 14
    examples = {}
    for b, v in (*PAIRS, (3, 2), (2, 2)):
        w = page(b, v)
        slots = cap // w
        jobs = [w]*4
        cut = bandwidth_cut(paths(jobs, cap, x, z), deadline)
        cadence = max(Q(w, 3), Q(w, 3*slots-z))
        for step in (Q(-1, 8), 0, Q(1, 8)):
            end = event_trace(jobs, cap, cut+step, x, z)[-1]
            check((end < deadline) == (step > 0) and (end == deadline) == (step == 0),
                  "strict deadline")
            rate = cadence+step
            long = event_trace([w]*80, cap, rate, x, z)
            period = max(x, z, Q(w, rate), (Q(w, rate)+z)/slots)
            check((period < 3) == (step > 0), "steady boundary")
            check(long[-1]-long[-1-slots] == slots*period, "steady trace")
        examples[f"{b}{v}"] = dict(bytes=w, slots=slots, transfer=Q(w, 128),
                                  completion=event_trace(jobs, cap, 128, x, z)[-1],
                                  deadline_cut=cut, period_cut=cadence,
                                  within_request_split=token_gap(w))
    checks = 0
    for jobs in product((192, 224, 256), repeat=4):
        for capacity in (256, 416, 448, 512, 768):
            labels = paths(jobs, capacity, x, z)
            check(bandwidth_cut(labels, 2) is None, "impossible deadline")
            for rate in (64, 128, 256):
                end = max(a+Q(y, rate) for a, y in labels)
                check(end == event_trace(jobs, capacity, rate, x, z)[-1], "event trace")
                checks += 1
    return dict(examples=examples, trace_checks=checks)


LENGTHS = (9, 21, 39, 57)
FIRST = ((2, 2), (3, 2), (4, 2), (3, 3), (4, 3))
SECOND = ((2, 2), (2, 3), (2, 4), (3, 3), (3, 4))


def menu():
    # Each row holds size in 32-byte units per page bundle and scaled loss.
    options = [(0, 0)]
    for a, b in product(FIRST, SECOND):
        units = (page(*a) + 2*page(*b)) // 32
        loss = 32768*(risk(4, *a) + 2*risk(Q(1, 4), *b))
        check(loss.denominator == 1, "integer scaling")
        options.append((units, int(loss)))
    return options


def programme(options, charged):
    # Keep the least (loss, plan) at each exact charge and admitted count.
    table = {(0, 0): (0, ())}
    for weight in charged:
        new = {}
        for (cost, n), (loss, plan) in table.items():
            for j, (size, error) in enumerate(options):
                state = cost+weight*size, n+(j != 0)
                candidate = loss+error, plan+(j,)
                if state not in new or candidate < new[state]:
                    new[state] = candidate
        table = new
    return table


def exhaustive(options):
    best = {}
    for plan in product(range(len(options)), repeat=4):
        a, b, c, d = (options[i] for i in plan)
        cost = 16*(a[0] + 2*b[0] + 3*c[0] + 4*d[0])
        state = cost, 4-plan.count(0)
        value = a[1]+b[1]+c[1]+d[1], plan
        if state not in best or value < best[state]:
            best[state] = value
    return best


def frontier(table):
    points = sorted((c//16, -n, e) for (c, n), (e, _) in table.items())
    keep = []
    for u, neg, loss in points:
        if not any(n >= -neg and e <= loss for _, n, e in keep):
            keep.append((u, -neg, loss))
    return keep


def prefix_baselines(costs, counts, limit):
    # Count-only LP on the cheapest whole-page options.
    result = {}
    for rounding in ("down", "nearest", "up"):
        used = available = overflow = 0
        for cap in range(1, limit+1):
            remaining = cap
            fractions = []
            for c in sorted(costs):
                take = min(Q(remaining, c), 1)
                fractions.append(take)
                remaining -= take*c
            check(int(sum(fractions)) == counts[cap], "prefix count")
            threshold = dict(down=1, nearest=Q(1, 2), up=0)[rounding]
            total = sum(c for c, f in zip(sorted(costs), fractions)
                        if f and f >= threshold)
            if total > cap:
                overflow += 1
            else:
                used += total
                available += cap
        result[rounding] = dict(overflows=overflow, used=used, available=available)
    return result


def admission():
    options = menu()
    weights = dict(whole=[16*((t+15)//16) for t in LENGTHS],
                   nearest=[16*((t+8)//16) for t in LENGTHS],
                   floor=[16*(t//16) for t in LENGTHS], fluid=LENGTHS)
    limit = max(s for s, _ in options) * sum(weights["whole"]) // 16
    result = {}
    counts = {}
    for name, charge in weights.items():
        table = programme(options, charge)
        if name == "whole":
            check(table == exhaustive(options), "exhaustive states")
            result["frontier"] = frontier(table)
        overflow = used = available = admitted = excess = 0
        for cap in range(1, limit+1):
            neg, loss, cost, plan = min((-n, e, c, p) for (c, n), (e, p) in table.items()
                                       if c <= 16*cap)
            actual = [options[i][0]*((t+15)//16) for i, t in zip(plan, LENGTHS)]
            total = sum(actual)
            if total > cap:
                overflow += 1
                excess += total-cap
                continue
            used += total
            available += cap
            admitted -= neg
            if name == "whole":
                counts[cap] = -neg
            if name == "whole" and cap == 225:
                jobs = [32*s for s in actual if s]
                makespan = max(a+Q(y, 128) for a, y in paths(jobs, cap*32, 2, 2))
                check(makespan == event_trace(jobs, cap*32, 128, 2, 2)[-1], "mixed jobs")
                result["example"] = dict(cap=cap, plan=plan, jobs=jobs, loss=loss,
                                         completion=makespan)
        result[name] = dict(overflows=overflow, excess=excess, admitted=admitted,
                            used=used, available=available, utilisation=Q(used, available))
    check(result["whole"]["overflows"] == 0, "unsafe DP")
    cheapest = min(s for s, _ in options if s)
    costs = [cheapest*w//16 for w in weights["whole"]]
    result["prefix"] = prefix_baselines(costs, counts, limit)
    result["capacities"] = limit
    result["plans"] = len(options)**len(LENGTHS)
    return result


def main():
    cert = dict(jacobian=jacobian(), cut_radii=margins(), crossover=crossover(),
                grid15=deterministic(15), grid_negative=deterministic(-1),
                finite=finite_exchange(), flow=flow(), rotation=rotation_jump(),
                admission=admission())
    print(json.dumps(cert, default=str, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
