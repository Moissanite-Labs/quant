"""Read-only checks by exhaustive search, integer accounting and direct summation."""
import csv
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def witnesses(cert):
    tilted = cert["coupling"]["t3"]
    p, r = (list(map(Q, tilted[k])) for k in ("p", "r"))
    for mass, name, truth in [(p, "tv", Q(1, 2)), ([Q(1, 2)]*2, "balanced", Q(2, 5))]:
        odds = mass[0]*r[0]/(mass[1]*r[1])
        check(odds/(1+odds)-mass[0] == Q(tilted[name]) == truth, "two-point odds")
    for key, a, c, end in [
        ("int3", Q(3, 4), Q(1, 8), 32), ("int8", Q(7, 8), Q(3, 8), 32),
        ("int4_capped", Q(1), Q(1, 5), 4), ("int2_forced", Q(0), Q(1, 10), 4),
        ("int2_warm_forced", 1-abs(Q(16, 17)-Q(1, 16385)), Q(1, 10), 4),
    ]:
        peak, k = scan(a, c, end)
        g, speed = cert["speed"][key]
        check((peak, k) == (Q(speed), g), "speed witness")
    # Vary the two-point law at each depth of the accepted prefix.
    curves = []
    for t in (2, 3, 4):
        floor = Q(2, 1+t)
        masses = [Q(i, t+1) for i in range(t+2)]
        rates = [1-abs(x*t*t/(1-x+x*t*t)-x) for x in masses]
        curve = [Q(1)]
        for depth in (1, 2, 3, 4):
            worst = min(prefix_work(seq) for seq in product(rates, repeat=depth))
            curve.append(worst)
            check(worst == (1-floor**(depth+1))/(1-floor), "prefix guarantee")

        curves.append(curve)
    feasible = {(i, j): curves[0][i]+curves[1][j]
                for i, j in product(range(4), repeat=2) if i < 3 or j == 0}
    winner = max(feasible, key=feasible.get)
    result = cert["guaranteed"]
    check(winner == tuple(result["plan"]) and feasible[winner] == Q(result["work"]),
          "minimax witness")


def prefix_work(seq):
    expected = Q(1)
    for a in reversed(seq):
        expected = 1+a*expected
    return expected


def scan(a, cost, cap):
    # Direct geometric formula, with negative index to break ties early.
    def score(k):
        count = k+1 if a == 1 else (1-a**(k+1))/(1-a)
        return count/(1+k*cost)

    peak, neg = max((score(g), -g) for g in range(1, cap+1))
    return peak, -neg


def allocations(report):
    names = ["pages", "uniform", "fixed", "fluid", "nearest"]
    check(report["methods"] == names and len(report["batches"]) == 24, "batch inputs")
    totals = [[0]*6 for _ in names]
    cases = 0
    for batch in report["batches"]:
        nums, slack = batch["eighths"], batch["slack"]
        check(len(nums) == len(slack) == 5, "request count")
        # Work in units of 1/4096. Table entries count the pages actually
        # touched by g new tokens with s free slots in the last page.
        page_table = ((0, 1, 1, 1, 2), (0, 0, 1, 1, 1), (0, 0, 0, 1, 1))
        values = [[sum(8**(4-j)*n**j for j in range(g+1)) for g in range(5)]
                  for n in nums]
        plans = {}
        for gs in product(range(5), repeat=5):
            used = sum(page_table[s][g] for s, g in zip(slack, gs))
            fluid = sum(max(g-s, 0) for s, g in zip(slack, gs))
            nearest = sum(round(max(g-s, 0)/3) for s, g in zip(slack, gs))
            work = sum(v[g] for v, g in zip(values, gs))
            plans["".join(map(str, gs))] = (used, fluid, nearest, work)
        check(len(batch["plans"]) == 1+plans["44444"][0], "capacity range")
        for k, row in enumerate(batch["plans"]):
            def winner(col, budget, uniform=False):
                feasible = [x for x, v in plans.items() if v[col] <= budget
                            and (not uniform or len(set(x)) == 1)]
                return max(feasible, key=lambda x: plans[x][3])

            truth = [winner(0, k), winner(0, k, True), "33333", winner(1, 3*k), winner(2, k)]
            check(truth == row, "enumerated plans")
            cases += 1
            for counts, x in zip(totals, row, strict=True):
                used, _, _, work = plans[x]
                if used > k:
                    counts[0] += 1
                    counts[1] += used-k
                else:
                    gain = plans[row[0]][3]-work
                    counts[2] += 1
                    counts[3] += int(gain > 0)
                    counts[4] += gain
                    counts[5] += work
    check(cases == report["cases"], "budget count")
    for name, counts in zip(names, totals):
        actual = report["totals"][name]
        check(counts[:4] == [actual[k] for k in ("over", "excess", "feasible", "wins")]
              and counts[4:] == [4096*Q(actual[k]) for k in ("gain", "work")],
              "overflow and gains")


def empirical(summary):
    with (ROOT/"ablation.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))[1:]
    index = {tuple(r[:4]): r[4:] for r in rows}
    check(len(index) == len(rows) == 1152 and len(summary["cases"]) == 48, "row coverage")
    costs = {"INT2": Q(1, 6), "INT3": Q(1, 4), "INT4": Q(1, 3), "FP4": Q(1, 3)}
    check(summary["ticks"] == 10**10 and summary["observations"] == 768
          and summary["temperatures"] == ["0+", 0.25, 0.7, 1.0]
          and summary["cost"] == {k: str(v) for k, v in costs.items()}, "design")
    for case, fmt in product(("axis", "shuffled", "isotropic"), costs):
        rates = {}
        for arm in ("raw", "row", "PCA", "FWHT"):
            data = [index[str(seed), case, fmt, arm] for seed in range(160001, 160025)]
            cell = summary["cases"]["/".join((case, fmt, arm))]
            check(cell[:2] == [sum(map(int, col)) for col in list(zip(*data))[:2]],
                  "flip totals")
            for flips, ties, mass, *_ in data:
                check(abs(32-int(flips)-Q(mass)) <= int(ties) <= 32, "tie accounting")
            rates[arm] = []
            for j, column in enumerate(list(zip(*data))[2:]):
                values = [Q(v)/(32 if j == 0 else 32*10**10) for v in column]
                check(all(0 <= v <= 1 for v in values), "rate range")
                rates[arm].append(values)
                a = sum(values)/24
                result = [round(float(a), 9)]
                for cost, cap in ((costs[fmt], 8), (costs[fmt], 96), (Q(1, 2), 8)):
                    peak, best = scan(a, cost, cap)
                    if cap == 96:
                        # Even the infinite numerator cannot win beyond this grid.
                        check(1 < peak*(1-a)*(1+97*cost), "tail bound")
                    result.extend([best, round(float(peak), 9)])
                    if cap == 8:
                        result.append(sum(1+v < 1+cost for v in values))
                result.append(str(a))
                check(result == cell[2+j], "pooled scores")
        for j, (u, v) in enumerate(zip(rates["row"], rates["FWHT"])):
            signs = [(x > y)-(x < y) for x, y in zip(u, v)]
            check([signs.count(i) for i in (1, 0, -1)] == summary["row_vs_FWHT"][case+"/"+fmt][j],
                  "paired counts")


def main():
    cert = json.loads((ROOT/"certificate.json").read_bytes())
    witnesses(cert)
    allocations(cert["admission"])
    empirical(json.loads((ROOT/"summary.json").read_bytes()))
    print("PASS witnesses, 75000 allocations and 192 pooled comparisons")


if __name__ == "__main__":
    main()
