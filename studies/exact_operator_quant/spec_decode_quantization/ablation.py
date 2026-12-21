"""Paired synthetic output heads. Everything except the head stays unquantised."""
import csv
import io
import json
import math
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
D, VOCAB, N = 8, 24, 32
TICKS = 10**10
CASES = ("axis", "shuffled", "isotropic")
ARMS = ("raw", "row", "FWHT", "PCA")
COST = {"INT2": Q(1, 6), "INT3": Q(1, 4), "INT4": Q(1, 3), "FP4": Q(1, 3)}
TEMPS = (0.25, 0.7, 1.0)
LEVELS = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
SEEDS = range(160001, 160025)


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def dot(x, y):
    return math.fsum(a*b for a, b in zip(x, y, strict=True))


def inputs(seed):
    rng = Random(seed)
    null = Random(seed+200000)
    axis, shuffled, isotropic = [], [], []
    for i in range(VOCAB):
        direction = [rng.gauss(0, 1) for _ in range(D)]
        row = [x*s*2**(i % 3)/24 for x, s in zip(direction, (8, 4, 2, 2, 1, 1, 1, 1))]
        sphere = [null.gauss(0, 1) for _ in range(D)]
        scale = math.sqrt(dot(row, row)/dot(sphere, sphere))
        axis.append(row)
        shuffled.append(rng.sample(row, D))
        isotropic.append([x*scale for x in sphere])
    for a, b, c in zip(axis, shuffled, isotropic):
        check(sorted(a) == sorted(b) and math.isclose(dot(a, a), dot(c, c), rel_tol=1e-13),
              "matched rows")
    test = Random(seed+100000)
    queries = [[test.gauss(0, 1) for _ in range(D)] for _ in range(N)]
    return (axis, shuffled, isotropic), queries


def walsh(row):
    result = row.copy()
    half = 1
    while half < D:
        for start in range(0, D, half*2):
            for i in range(start, start+half):
                j = i+half
                x, y = result[i], result[j]
                result[i], result[j] = x+y, x-y
        half *= 2
    return [v/math.sqrt(D) for v in result]


def principal_axes(head):
    # Jacobi diagonalisation of the centred row scatter. Keep every axis.
    cols = []
    for col in zip(*head):
        mean = math.fsum(col)/VOCAB
        cols.append([x-mean for x in col])
    scatter = [[dot(x, y) for y in cols] for x in cols]
    a = [row.copy() for row in scatter]
    vectors = [[float(i == j) for j in range(D)] for i in range(D)]
    pairs = [(i, j) for i in range(D) for j in range(i)]
    for _ in range(1000):
        i, j = max(pairs, key=lambda ij: abs(a[ij[0]][ij[1]]))
        if abs(a[i][j]) < 1e-13:
            break
        angle = math.atan2(2*a[i][j], a[i][i]-a[j][j])/2
        c, s = math.cos(angle), math.sin(angle)
        for matrix in (vectors, a):
            for k in range(D):
                x, y = matrix[i][k], matrix[j][k]
                matrix[i][k], matrix[j][k] = c*x+s*y, c*y-s*x
        for row in a:
            x, y = row[i], row[j]
            row[i], row[j] = c*x+s*y, c*y-s*x
    for i, v in enumerate(vectors):
        check(max(abs(dot(r, v)-a[i][i]*x) for r, x in zip(scatter, v)) < 1e-10,
              "principal axes")
    return vectors


def code(x, fmt):
    if fmt != "FP4":
        limit = (1 << (int(fmt[-1])-1))-1
        return round(x*limit)/limit
    u = abs(x)*6
    level = min(range(8), key=lambda j: (abs(u-LEVELS[j]), j % 2))
    return math.copysign(LEVELS[level]/6, x)


def quantise(head, fmt, global_scale):
    peaks = [max(map(abs, row)) for row in head]
    if global_scale:
        peaks = [max(peaks)]*len(head)
    return [[peak*code(v/peak, fmt) for v in row] if peak else row.copy()
            for row, peak in zip(head, peaks, strict=True)]


def distribution(z, tau):
    # Round cumulative probabilities, so the grid law sums exactly to one.
    top = max(z)
    weights = [math.exp((x-top)/tau) for x in z]
    total = math.fsum(weights)
    out = []
    partial = 0.0
    last = 0
    for w in weights[:-1]:
        partial += w
        edge = min(TICKS, round(TICKS*partial/total))
        out.append(edge-last)
        last = edge
    out.append(TICKS-last)
    check(min(out) >= 0 and sum(out) == TICKS, "probability grid")
    return out


def row_stats(targets, reference, draft):
    flips = ties = 0
    greedy = Q(0)
    sums = [0]*3
    for z, laws, y in zip(targets, reference, draft, strict=True):
        winner = z.index(max(z))
        peak = max(y)
        count = y.count(peak)
        flips += int(y.index(peak) != winner)
        ties += int(count > 1)
        greedy += Q(int(y[winner] == peak), count)
        span = [b-a for a, b in zip(z, y)]
        for j, tau in enumerate(TEMPS):
            p, q = laws[j], distribution(y, tau)
            mass = sum(map(min, p, q))
            check(2*(TICKS-mass) == sum(abs(a-b) for a, b in zip(p, q)), "overlap")
            bound = math.tanh((max(span)-min(span))/(4*tau))
            check(1-mass/TICKS <= bound+2*VOCAB/TICKS, "oscillation bound")
            sums[j] += mass
    return [flips, ties, str(greedy), *sums]


def observe(seed):
    heads, queries = inputs(seed)
    for case, head in zip(CASES, heads, strict=True):
        targets = [[dot(x, r) for r in head] for x in queries]
        check(all(z.count(max(z)) == 1 for z in targets), "target ties")
        reference = [[distribution(z, t) for t in TEMPS] for z in targets]
        axes = principal_axes(head)
        transforms = (list, list, walsh, lambda x: [dot(v, x) for v in axes])
        for arm, transform in zip(ARMS, transforms, strict=True):
            rows = list(map(transform, head))
            contexts = list(map(transform, queries))
            for x, z in zip(contexts, targets):
                check(max(abs(dot(x, r)-v) for r, v in zip(rows, z)) < 1e-10,
                      "change of basis")
            for fmt in COST:
                quant = quantise(rows, fmt, arm == "raw")
                draft = [[dot(x, r) for r in quant] for x in contexts]
                yield [seed, case, fmt, arm, *row_stats(targets, reference, draft)]


def optimum(a, cost, cap=None):
    check(0 <= a < 1 and cost > 0, "finite optimum")
    g, mass = 1, 1+a
    while (cap is None or g < cap) and a**(g+1)*(1+g*cost) > cost*mass:
        g += 1
        mass += a**g
    return [g, round(float(mass/(1+g*cost)), 9)]


def summarise(data):
    cells = {}
    paired = {}
    for case, fmt in product(CASES, COST):
        cost = COST[fmt]
        samples = {}
        for arm in ARMS:
            rows = [r[4:] for r in data if r[1:4] == [case, fmt, arm]]
            check(len(rows) == len(SEEDS), "seed count")
            rates = [(Q(r[2])/N, *(Q(v, N*TICKS) for v in r[3:])) for r in rows]
            samples[arm] = rates
            metrics = []
            for col in zip(*rates):
                a = sum(col)/len(col)
                # The common half-call tariff is a separate sensitivity check.
                half = Q(1, 2)
                metrics.append([round(float(a), 9), *optimum(a, cost, 8),
                                sum(v < cost for v in col), *optimum(a, cost),
                                *optimum(a, half, 8), sum(v < half for v in col), str(a)])
            cells["/".join([case, fmt, arm])] = [
                sum(r[0] for r in rows), sum(r[1] for r in rows), *metrics]
        paired[case+"/"+fmt] = []
        for left, right in zip(zip(*samples["row"]), zip(*samples["FWHT"])):
            wins = sum(a > b for a, b in zip(left, right))
            losses = sum(a < b for a, b in zip(left, right))
            paired[case+"/"+fmt].append([wins, len(left)-wins-losses, losses])
    return dict(temperatures=["0+", *TEMPS], ticks=TICKS, cases=cells, row_vs_FWHT=paired,
                fields=["first_flips", "draft_ties", "then one array per temperature"],
                per_temperature=["alpha", "g8", "speed8", "losing_seeds", "g_unbounded",
                                 "speed_unbounded", "g8_half", "speed8_half", "losing_seeds_half",
                                 "alpha_fraction"],
                cost={k: str(v) for k, v in COST.items()}, observations=N*len(SEEDS))


def main():
    check(code(0.5, "INT2") == 0 and code(-1, "INT3") == -1 and
          code(0.5, "INT4") == 4/7 and code(-0.25, "FP4") == -0.25 and
          code(5/6, "FP4") == 4/6, "rounding cells")
    rows = [row for seed in SEEDS for row in observe(seed)]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["seed", "case", "format", "arm", "flips", "ties", "greedy_sum",
                     "ticks_025", "ticks_070", "ticks_100"])
    writer.writerows(rows)
    # Keep each measured series on a separate line for review.
    summary = summarise(rows)
    result = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    for name in (*summary["cases"], *summary["row_vs_FWHT"]):
        result = result.replace('"'+name+'":', '\n    "'+name+'":')
    result = result.replace('},"', '\n  },\n  "')+"\n"
    check(sys.argv[1:] in ([], ["--emit"]), "arguments")
    for name, text in [("ablation.csv", buf.getvalue()), ("summary.json", result)]:
        if sys.argv[1:]:
            (HERE/name).write_bytes(text.encode())
        else:
            check((HERE/name).read_bytes() == text.encode(), name+" mismatch")
    print("PASS", len(rows), "paired rows")


if __name__ == "__main__":
    main()
