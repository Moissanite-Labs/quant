"""Independent binary64 attention replay. Write the full paired table to stdout."""
import csv
import math
from random import Random
import sys

D = 16
BITS = (2, 3, 4)
SEEDS = range(120001, 120025)
BLOCKS = 3
QUERIES = 12
CASES = ("axis", "dense", "stale", "shuffled", "isotropic")
METHODS = ("raw", "channel", "fwht", "pca")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dot(x, y):
    return math.sumprod(x, y)


def mse(a, b):
    return math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)) / len(a)


def walsh(row):
    x = list(row)
    h = 1
    while h < len(x):
        for i in range(0, len(x), 2 * h):
            for j in range(i, i + h):
                x[j], x[j+h] = x[j] + x[j+h], x[j] - x[j+h]
        h *= 2
    return [v / math.sqrt(len(x)) for v in x]


def principal_axes(rows):
    """Cyclic Jacobi diagonalisation of the centred scatter matrix."""
    cols = list(zip(*rows))
    means = [math.fsum(c) / len(c) for c in cols]
    centred = [[v - m for v in c] for c, m in zip(cols, means)]
    a = [[dot(c, t) for t in centred] for c in centred]
    original = [r[:] for r in a]
    frame = [[float(i == j) for j in range(D)] for i in range(D)]
    scale = sum(a[i][i] for i in range(D))
    for _ in range(40):
        changed = False
        for i in range(D):
            for j in range(i):
                off = a[i][j]
                if abs(off) <= scale * 1e-15:
                    continue
                changed = True
                u = (a[j][j] - a[i][i]) / (2 * off)
                t = math.copysign(1, u) / (abs(u) + math.hypot(1, u))
                c = 1 / math.hypot(1, t)
                s = c * t
                a[i][i] -= t * off
                a[j][j] += t * off
                a[i][j] = a[j][i] = 0.0
                for k in range(D):
                    if k != i and k != j:
                        x, y = a[i][k], a[j][k]
                        a[i][k] = a[k][i] = c*x - s*y
                        a[j][k] = a[k][j] = s*x + c*y
                    x, y = frame[i][k], frame[j][k]
                    frame[i][k], frame[j][k] = c*x - s*y, s*x + c*y
        if not changed:
            break
    for i, r in enumerate(frame):
        for j, v in enumerate(frame):
            require(abs(dot(r, v) - (i == j)) < 1e-11, "frame Gram")
        residual = [dot(c, r) - a[i][i] * x for c, x in zip(original, r)]
        require(max(map(abs, residual)) < scale * 1e-11, "eigenvector")
    return frame


def quantise(row, bits):
    peak = max(map(abs, row))
    if not peak:
        return list(row)
    limit = 2 ** (bits - 1) - 1
    return [round(x * limit / peak) * peak / limit for x in row]


def encode(rows, bits, channel=False):
    if channel:
        return list(zip(*(quantise(c, bits) for c in zip(*rows))))
    return [quantise(r, bits) for r in rows]


def probabilities(scores):
    peak = max(scores)
    w = [math.exp(s - peak) for s in scores]
    total = math.fsum(w)
    return [x / total for x in w]


def output(p, columns):
    return [dot(p, c) for c in columns]


def order(scores):
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:4]


def independent_checks():
    # Numerical exponentials, actual grid codes and central differences.
    for bits, numerator in zip(BITS, (49, 9, 1)):
        codes = [(math.floor((x+1)*2**(bits-1)) + .5)*2**(1-bits)-1
                 for x in (31/32, 15/32)]
        require(mse([sum(codes)/2], [23/32]) == numerator/1024, "grid")
    def midpoint(x, bits):
        return (math.floor(x * 2**(bits-1)) + .5) / 2**(bits-1)

    for tail, target_counts in ((15, [202, 87, 0]), (-1, [172, 73, 44])):
        counts = [0]*3
        for i in range(-8, 9):
            for j in range(-8, 9):
                q = 16 * math.log(2)
                values = [31/32, tail/32]
                keys = [i/16, j/16]
                truth = dot(probabilities([q*k for k in keys]), values)
                errors = []
                for bits in BITS:
                    prob = probabilities([q*midpoint(k, bits) for k in keys])
                    estimate = dot(prob, [midpoint(x, 6-bits) for x in values])
                    errors.append((estimate-truth)**2)
                require(sorted(errors)[1] - min(errors) > 1e-12, "ambiguous grid")
                counts[errors.index(min(errors))] += 1
        require(counts == target_counts, "grid winners")

    for norm2 in (0, 1, 2, 4):
        for b in BITS:
            t, u = 2**-b, 2**(b-6)
            errors = []
            for sign in (-1, 1):
                p = probabilities([math.log1p(sign*t), math.log1p(-sign*t)])
                for i in (-u, u):
                    for j in (-u, u):
                        errors.append(dot(p, [math.sqrt(norm2)+i, -math.sqrt(norm2)+j])**2)
            target = norm2*t*t + (1+t*t)*u*u/2
            require(abs(sum(errors)/8 - target) < 1e-14, "finite crossover")
    s, h, v = [1.5, -1., 0.], [2., .5, -2.], [1., 3., 8.]
    def f(t):
        return dot(probabilities([x+t*y for x, y in zip(s, h)]), v)
    p = probabilities(s)
    pred = sum(w * (x-f(0)) * y for w, x, y in zip(p, v, h))
    require(abs(pred - (f(1e-5)-f(-1e-5))/2e-5) < 1e-8, "Jacobian")
    require(order([1, 1, 0, 0, 0]) == [0, 1, 2, 3], "ties")
    require(quantise([1, .5, -.5, -1], 2) == [1, 0, 0, -1], "rounding")


def normal(rng):
    return math.sqrt(-2 * math.log(1-rng.random())) * math.cos(math.tau*rng.random())


def sample(rng, count, kind):
    rows = []
    for _ in range(count):
        row = []
        for j in range(D):
            x = normal(rng)
            if kind != "query":
                x /= math.sqrt(sum(normal(rng)**2 for _ in range(3)))
                if kind == "key":
                    x *= (8 if j == 0 else 4 if j == 1 else 1) / 2
            row.append(round(x * 4096) / 4096)
        rows.append(row)
    return rows


def permute(rng, row):
    p = list(row)
    for i in range(len(p)-1, 0, -1):
        j = int((i+1)*rng.random())
        p[i], p[j] = p[j], p[i]
    return p


def transform(rows, case, rng):
    if case in ("dense", "stale"):
        return [walsh(r) for r in rows]
    if case == "shuffled":
        return list(zip(*(permute(rng, c) for c in zip(*rows))))
    if case == "isotropic":
        return [[x if rng.random() < .5 else -x for x in permute(rng, r)] for r in rows]
    return rows


def scores(query, keys):
    return [dot(query, key) / math.sqrt(D) for key in keys]


def observe(case, keys, queries, values, axes, signs, acc, paired):
    def signed(row):
        return walsh([x*y for x, y in zip(row, signs)])

    def pca(row):
        return [dot(row, r) for r in axes]

    columns = list(zip(*values))
    stored = {v: list(zip(*encode(values, v))) for v in BITS}
    for method, change in zip(METHODS, (list, list, signed, pca)):
        rotated = [change(r) for r in keys]
        coded = {b: encode(rotated, b, method == "channel") for b in BITS}
        for index, q in enumerate(queries):
            s = scores(q, keys)
            p = probabilities(s)
            o = output(p, columns)
            top = order(s)
            rq = change(q)
            require(mse(s, scores(rq, rotated)) < 1e-20, "clean score drift")
            only_v = {v: mse(output(p, stored[v]), o) for v in BITS}
            for b in BITS:
                new = scores(rq, coded[b])
                prob = probabilities(new)
                rank = order(new)
                changed = 0
                if method == "pca":
                    if case == "dense":
                        paired[index, b] = rank[0]
                    elif case == "stale":
                        changed = int(rank[0] != paired[index, b])
                err = mse(output(prob, columns), o)
                delta = [x-y for x, y in zip(new, s)]
                mean = dot(p, delta)
                dp = [w*(d-mean) for w, d in zip(p, delta)]
                linear = mse(output(dp, columns), [0]*D)
                for v in BITS:
                    row = acc[case, method, b, v]
                    row[0] += mse(output(prob, stored[v]), o)
                    row[1] += top[0] != rank[0]
                    row[2] += set(top) != set(rank)
                    row[3] += err
                    row[4] += only_v[v]
                    row[5] += linear
                    row[6] += changed


def run(seed, cells):
    rng = Random(seed)
    signs = [1 if rng.random() < .5 else -1 for _ in range(D)]
    train = sample(rng, 128, "key")
    blocks = [(sample(rng, D, "key"), sample(rng, QUERIES, "query"),
               sample(rng, D, "value")) for _ in range(BLOCKS)]
    acc = {key: [0]*7 for key in cells}
    paired = [{} for _ in blocks]
    for case in CASES:
        cal = train if case == "stale" else transform(train, case, rng)
        axes = principal_axes(cal)
        for block, (k, q, v) in enumerate(blocks):
            test = transform(k, case, rng)
            qs = [walsh(r) for r in q] if case in ("dense", "stale") else q
            if case in ("dense", "stale"):
                for x, y in zip(q, qs):
                    require(scores(x, k) == scores(y, test), "pairing")
            observe(case, test, qs, v, axes, signs, acc, paired[block])
    for method in METHODS[:-1]:
        for b in BITS:
            for v in BITS:
                require(acc["dense", method, b, v] == acc["stale", method, b, v],
                        "stale control")
    for c, m, b, v in cells:
        row = acc[c, m, b, v]
        same_k = acc[c, m, b, 2]
        require(row[1:4] == same_k[1:4] and row[5:] == same_k[5:], "rank control")
        require(row[4] == acc[c, "raw", 2, v][4], "value control")
    return acc


def main():
    independent_checks()
    cells = [(c, m, b, v) for c in CASES for m in METHODS for b in BITS for v in BITS]
    records = [run(i, cells) for i in SEEDS]
    n = len(SEEDS) * QUERIES * BLOCKS
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("case", "method", "key", "value", "queries", "mse", "flip1", "flip4",
                     "key_mse", "value_mse", "jac_mse", "wins_raw", "wins_swap", "wins_33", "stale_vs_dense"))
    for key in cells:
        c, m, b, v = key
        totals = [math.fsum(col) for col in zip(*(a[key] for a in records))]
        require(all(math.isfinite(x) and x >= 0 for x in totals), "invalid metric")
        def metric(i):
            return format(totals[i] / n, ".8g")
        def wins(other):
            return sum(a[key][0] < a[other][0] for a in records)
        writer.writerow((*key, n, metric(0), int(totals[1]), int(totals[2]),
                         metric(3), metric(4), metric(5), wins((c, "raw", b, v)),
                         wins((c, m, v, b)), wins((c, m, 3, 3)),
                         int(totals[6]) if (c, m) == ("stale", "pca") else ""))


if __name__ == "__main__":
    main()
