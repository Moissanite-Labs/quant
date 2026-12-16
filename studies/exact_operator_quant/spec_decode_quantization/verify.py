"""Reconstruct rational witnesses and capacity sweeps with exact arithmetic."""
import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def overlap(p, q):
    return sum(map(min, p, q))


def tilt(p, r):
    weights = [a*b for a, b in zip(p, r, strict=True)]
    total = sum(weights)
    return [w/total for w in weights]


def coupling():
    laws = [(Q(i, 8), Q(j, 8), Q(8-i-j, 8))
            for i in range(9) for j in range(9-i)]
    for p, q in product(laws, repeat=2):
        joint = [b*min(1, a/b) if b else 0 for a, b in zip(p, q)]
        residual = [max(a-b, 0) for a, b in zip(p, q)]
        alpha = overlap(p, q)
        check(sum(joint) == alpha == 1-sum(abs(a-b) for a, b in zip(p, q))/2,
              "coupling mass")
        check(sum(residual) == 1-alpha and
              all(m+d == a for m, d, a in zip(joint, residual, p)), "residual")
    trials = 0
    for t in (Q(3, 2), Q(2), Q(3), Q(7)):
        ceiling = (t-1)/(t+1)
        for p in laws:
            for r in product([1/t, Q(1), t], repeat=3):
                tv = 1-overlap(p, tilt(p, r))
                mean = sum(a*b for a, b in zip(p, r))
                chord = (t-mean)*(mean-1/t)/(mean*(t-1/t))
                check(tv <= chord and ceiling-chord == (mean-1)**2/(mean*(t-1/t)),
                      "chord gap")
                ends = all(not a or b != 1 for a, b in zip(p, r))
                high = sum(a for a, b in zip(p, r) if b == t)
                check(tv <= ceiling and (tv == ceiling) == (ends and high == 1/(1+t)),
                      "sharp tilt")
                trials += 1
        p = (1/(1+t), t/(1+t))
        check(tilt(p, [t, 1/t]) == list(reversed(p)), "swap")
        half = [Q(1, 2)]*2
        check(1-overlap(half, tilt(half, [t, 1/t])) < ceiling, "balanced")
    r = [Q(3), Q(1, 3)]
    p = [Q(1, 4), Q(3, 4)]
    return dict(pairs=len(laws)**2, tilts=trials,
                t3=dict(p=p, r=r, tv=1-overlap(p, tilt(p, r)),
                        balanced=1-overlap(half, tilt(half, r))))


def limit(z):
    return [Q(int(x == max(z)), z.count(max(z))) for x in z]


def greedy():
    logits = list(product(range(3), repeat=3))
    for x, y in product(logits, repeat=2):
        a = {i for i, v in enumerate(x) if v == max(x)}
        b = {i for i, v in enumerate(y) if v == max(y)}
        check(overlap(limit(x), limit(y)) == Q(len(a & b), max(len(a), len(b))),
              "tie limit")
    boxes = 0
    for x in logits:
        if x.count(max(x)) != 1:
            continue
        gap = max(x)-sorted(x)[-2]
        for e in [Q(0), Q(1, 2), Q(1), Q(3, 2)]:
            worst = min(overlap(limit(x), limit([a+b for a, b in zip(x, d)]))
                        for d in product((-e, e), repeat=3))
            check((worst == 1) == (gap > 2*e) and (worst == 0) == (gap < 2*e),
                  "box boundary")
            boxes += 1
    return dict(tie_pairs=len(logits)**2, boxes=boxes)


def tokens(a, g):
    return sum(a**j for j in range(g+1))


def speed(a, c, g):
    return tokens(a, g)/(1+g*c)


def best(a, c, cap, start=0):
    g = start
    while g < cap and a**(g+1)*(1+g*c) > c*tokens(a, g):
        g += 1
    return g, str(speed(a, c, g))


def lookahead():
    grid = 0
    for i, j in product(range(9), range(11)):
        a, c = Q(i, 8), Q(j, 8)
        for g in range(1, 13):
            check((speed(a, c, g) > 1) == (tokens(a, g)-1 > g*c), "crossover")
        for start in (0, 1):
            g = max(range(start, 13), key=lambda k: speed(a, c, k))
            check(best(a, c, 12, start) == (g, str(speed(a, c, g))), "marginal")
            grid += 1
    low = best(Q(3, 4), Q(1, 8), 12)
    high = best(Q(7, 8), Q(3, 8), 12)
    check(low == (4, "781/384") and high == (4, "15961/10240"), "lower bit")

    head = [[Q(3, 7), Q(3, 7), Q(0)], [Q(4, 7), Q(0), Q(1)]]
    target = [sum(row[:2]) for row in head]
    drafts = []
    for bits in (4, 2):
        peak = max(abs(x) for row in head for x in row)
        step = peak/(2**(bits-1)-1)
        z = [sum(round(x/step)*step for x in row[:2]) for row in head]
        drafts.append(z)
    check(drafts == [target, [0, 1]] and
          [overlap(limit(target), limit(z)) for z in drafts] == [1, 0], "head flip")
    # exp(1/tau) = 2^14. All exponents below are integers.
    def law(z):
        return tilt([Q(1)]*2, [Q(2)**int(14*x) for x in z])

    check(all((14*x).denominator == 1 for z in (target, *drafts) for x in z), "lattice")
    warm = overlap(law(target), law(drafts[1]))
    check(warm == Q(16402, 278545) < Q(1, 10), "finite collapse")
    return dict(grid=grid, int3=low, int8=high,
                int4_capped=best(Q(1), Q(1, 5), 4),
                int2_forced=best(Q(0), Q(1, 10), 4, 1),
                int2_warm_alpha=str(warm), int2_warm_forced=best(warm, Q(1, 10), 4, 1))


def charge(unfilled, policy):
    if policy == "fluid":
        return unfilled
    if policy == "nearest":
        return (unfilled+1)//3
    return (unfilled+2)//3


def schedule(values, slack, cap, policy):
    # With fluid charges the budget is in slots. Other budgets count pages.
    budget = cap*3 if policy == "fluid" else cap
    state = [(Q(0), ())]*(budget+1)
    for gains, free in zip(values, slack, strict=True):
        nxt = []
        for k in range(budget+1):
            choices = []
            for g, gain in enumerate(gains):
                w = charge(max(0, g-free), policy)
                if w <= k:
                    total, plan = state[k-w]
                    choices.append((total+gain, plan+(g,)))
            nxt.append(min(choices, key=lambda x: (-x[0], x[1])))
        state = nxt
    return state[budget]


def guaranteed():
    floors = [Q(2, 3), Q(1, 2)]
    curves = [[tokens(a, g) for g in range(4)] for a in floors]
    score, lengths = schedule(curves, [2, 0], 1, "pages")
    check(score == Q(287, 72) and lengths == (2, 3), "robust allocation")
    return dict(work=score, plan=lengths)


def sweep():
    methods = ["pages", "uniform", "fixed", "fluid", "nearest"]
    stats = {m: dict(over=0, excess=0, feasible=0, wins=0, gain=Q(0), work=Q(0))
             for m in methods}
    batches = []
    cases = 0
    for seed in range(24):
        rng = Random(51000+seed)
        nums = [rng.randrange(9) for _ in range(5)]
        slack = [rng.randrange(3) for _ in nums]
        values = [[tokens(Q(n, 8), g) for g in range(5)] for n in nums]

        def pages(plan):
            return sum((max(0, g-s)+2)//3 for g, s in zip(plan, slack, strict=True))

        def work(plan):
            return sum(row[g] for row, g in zip(values, plan, strict=True))

        rows = []
        for k in range(pages((4,)*5)+1):
            optimal, plan = schedule(values, slack, k, "pages")
            check(pages(plan) <= k and optimal == work(plan), "page budget")
            uniform = max(((g,)*5 for g in range(5) if pages((g,)*5) <= k), key=work)
            picks = [plan, uniform, (3,)*5] + [
                schedule(values, slack, k, m)[1] for m in ("fluid", "nearest")]
            for name, pick in zip(methods, picks, strict=True):
                count = stats[name]
                excess = pages(pick)-k
                if excess > 0:
                    count["over"] += 1
                    count["excess"] += excess
                    continue
                delta = optimal-work(pick)
                check(delta >= 0, "optimality")
                count["feasible"] += 1
                count["wins"] += int(delta > 0)
                count["gain"] += delta
                count["work"] += work(pick)
            rows.append(["".join(map(str, pick)) for pick in picks])
            cases += 1
        batches.append(dict(eighths=nums, slack=slack, plans=rows))
    return dict(methods=methods, cases=cases, totals=stats, batches=batches)


def main():
    data = dict(coupling=coupling(), greedy=greedy(), speed=lookahead(),
                guaranteed=guaranteed(), admission=sweep())
    out = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)+"\n"
    out = out.replace('{"eighths":', '\n    {"eighths":')
    out = out.replace('],"cases":', '\n  ],"cases":').replace('},"', '},\n  "')
    if sys.argv[1:] == ["--emit"]:
        print(out, end="")
        return
    check(not sys.argv[1:], "arguments")
    check((HERE/"certificate.json").read_bytes() == out.encode(), "certificate mismatch")
    print("PASS rational verification and", data["admission"]["cases"], "budgets")


if __name__ == "__main__":
    main()
