"""Integer-only paired router replay. The two stored tables contain observations only."""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from random import Random

SEEDS = range(140001, 140025)
D, E, K, B, C = 16, 6, 2, 12, 4
N = 8 * B
WEIGHT_UNIT, INPUT_UNIT = 128, 256
AMPLITUDES = (64, 32, 24, 16, *range(12, 0, -1))
FORMATS = ("INT2", "INT3", "INT4", "FP4")
CASES = ("original", "shift", "shuffled", "isotropic")
SCORES = ("changed", "replaced", "drops", "displaced", "free_mse", "fifo_mse", "paired_mse")
WALSH = [[(-1)**((i & j).bit_count()) for j in range(D)] for i in range(D)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def apply(matrix, x):
    return [dot(row, x) for row in matrix]


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def orthogonal(frame):
    if any(dot(a, b) != D * (i == j) for i, a in enumerate(frame)
           for j, b in enumerate(frame)):
        raise RuntimeError("orthogonal frame")


def scramble(rng, row):
    return [v * rng.choice((-1, 1)) for v in rng.sample(row, len(row))]


def frame(rng):
    columns = scramble(rng, list(range(1, D+1)))
    basis = [[row[abs(j)-1] * (1 if j > 0 else -1) for j in columns]
             for row in rng.sample(WALSH, D)]
    orthogonal(basis)
    return basis


def inputs(basis, draws):
    axes = transpose(basis)
    return [apply(axes, [a*z for a, z in zip(AMPLITUDES, draw, strict=True)])
            for draw in draws]


def pca(calibration):
    """Exact spectral projectors. All eigenvalues are known by design."""
    columns = transpose(calibration)
    if any(map(sum, columns)) or len(calibration) != 2*D:
        raise RuntimeError("calibration centring")
    scatter = [apply(columns, col) for col in columns]
    roots = [len(calibration)*D*a*a for a in AMPLITUDES]
    basis = []
    for root in roots:
        v = [1] + [0]*(D-1)
        for other in roots:
            if other != root:
                v = [x - other*y for x, y in zip(apply(scatter, v), v, strict=True)]
        if not v[0] or any(abs(x) != abs(v[0]) for x in v):
            raise RuntimeError("spectral projector")
        axis = [x // v[0] for x in v]
        if apply(scatter, axis) != [root*x for x in axis]:
            raise RuntimeError("principal component")
        basis.append(axis)
    orthogonal(basis)
    return basis


def fwht(row):
    out = list(row)
    width = 1
    while width < D:
        for start in range(0, D, width*2):
            for j in range(start, start+width):
                x, y = out[j], out[j+width]
                out[j], out[j+width] = x+y, x-y
        width *= 2
    return out


def levels(fmt):
    if fmt == "FP4":
        return (0, 1, 2, 3, 4, 6, 8, 12)  # twice the positive grid including zero
    return range(1 << (int(fmt[3:])-1))


def encode(value, peak, grid):
    # The integer returned has implicit denominator grid[-1].
    x = abs(value)*grid[-1]
    if isinstance(grid, range):
        n, rem = divmod(x, peak or 1)
        n += 2*rem > peak
    else:
        n = min(grid, key=lambda t: abs(x - peak*t))
    return (-1 if value < 0 else 1) * n * peak


def quantize(bank, fmt, per_row=False):
    peak = max(max(map(abs, row)) for row in bank)
    grid = levels(fmt)
    stored = []
    for row in bank:
        scale = max(map(abs, row)) if per_row else peak
        stored.append([encode(x, scale, grid) for x in row])
    return stored, grid[-1]


def router(bank, fmt, method, mask, axes):
    if method in ("raw", "row"):
        return quantize(bank, fmt, method == "row")
    if method == "fwht":
        def sign(v):
            return [x*s for x, s in zip(v, mask, strict=True)]
        transformed = [fwht(sign(row)) for row in bank]
        stored, den = quantize(transformed, fmt)
        decoded = [sign(fwht(row)) for row in stored]
        if any(sign(fwht(t)) != [D*x for x in w]
               for t, w in zip(transformed, bank, strict=True)):
            raise RuntimeError("Walsh inverse")
    else:
        basis = axes[method]
        inverse = transpose(basis)
        transformed = [apply(basis, row) for row in bank]
        stored, den = quantize(transformed, fmt)
        decoded = [apply(inverse, row) for row in stored]
    # Apply the adjoint here instead of rotating every test input.
    if any(dot(a, b) != D*dot(c, d)
           for a, c in zip(transformed, bank, strict=True)
           for b, d in zip(transformed, bank, strict=True)):
        raise RuntimeError("rotation isometry")
    return decoded, den*D


def route(bank, xs):
    result = []
    for t, x in enumerate(xs):
        if t % B == 0:
            load = [0]*E
        scores = apply(bank, x)
        want = frozenset(sorted(range(E), key=lambda j: (-scores[j], j))[:K])
        got = frozenset(j for j in want if load[j] < C)
        for j in got:
            load[j] += 1
        result.append((want, got))
        if max(load) > C:
            raise RuntimeError("buffer capacity")
        if t % B == B-1:
            demand = [sum(j in s for s, _ in result[-B:]) for j in range(E)]
            if load != [min(C, v) for v in demand]:
                raise RuntimeError("FIFO counts")
    return result


def outputs(bank, xs):
    return [list(zip(apply(bank[::2], x), apply(bank[1::2], x), strict=True)) for x in xs]


def combine(values, group):
    a = b = 0
    for j in group:
        x, y = values[j]
        a += x
        b += y
    return a, b


def score(ref, trial, exact, stored, den):
    changed = replaced = drops = displaced = 0
    free = fifo = paired = 0
    for (s, h), (u, v), old, new in zip(ref, trial, exact, stored, strict=True):
        changed += s != u
        replaced += len(s-u)
        drops += K - len(v)
        if s == u:
            displaced += len(h-v)
        a, b = combine(old, s)
        c, d = combine(old, h)
        f, g = combine(new, u)
        p, q = combine(new, v)
        free += (f-den*a)**2 + (g-den*b)**2
        fifo += (p-den*a)**2 + (q-den*b)**2
        paired += (p-den*c)**2 + (q-den*d)**2
    scale = 2*N*(K*WEIGHT_UNIT*INPUT_UNIT*den)**2
    return (changed, replaced, drops, displaced,
            *(Fraction(z, scale) for z in (free, fifo, paired)))


def direct_check(fmt, arm, xs, weights, bank, mask, axes, observed):
    """First seed, explicit rotated inputs, level search and per-expert FIFO queues."""
    def round_bank(rows, kind, local=False):
        if kind == "exact":
            return rows, 1
        grid = ([0, 1, 2, 3, 4, 6, 8, 12] if kind == "FP4"
                else list(range(2**(int(kind[3:])-1))))
        magnitude = max(abs(x) for r in rows for x in r)
        rounded = []
        for row in rows:
            peak = max(map(abs, row)) if local else magnitude
            points = [s*v*peak for v in grid for s in (1, -1)]
            rounded.append([min(points, key=lambda q: (abs(q-grid[-1]*x), abs(q)))
                            for x in row])
        return rounded, grid[-1]

    def dispatch(rows, tokens):
        groups = [set() for _ in tokens]
        accepted = [set() for _ in tokens]
        for start in range(0, N, B):
            for t in range(start, start+B):
                values = [(dot(w, tokens[t]), -j) for j, w in enumerate(rows)]
                groups[t] = {-i for _, i in sorted(values, reverse=True)[:K]}
            for j in range(E):
                arrivals = [t for t in range(start, start+B) if j in groups[t]]
                for t in arrivals[:C]:
                    accepted[t].add(j)
        return groups, accepted

    def output(rows, den, support):
        return [Fraction(sum(dot(rows[2*j+h], x) for j in group),
                         K*den*INPUT_UNIT*WEIGHT_UNIT)
                for group, x in zip(support, xs, strict=True) for h in (0, 1)]

    def mse(y, z):
        return sum((a-b)**2 for a, b in zip(y, z, strict=True))/len(y)

    rfmt, efmt = (("INT"+arm[0], "INT"+arm[2]) if fmt == "joint" else (fmt, "exact"))
    basis = axes.get(arm)
    if arm == "fwht":
        basis = [[a*b for a, b in zip(r, mask, strict=True)] for r in WALSH]
    rw = weights if basis is None else [apply(basis, w) for w in weights]
    rx = xs if basis is None else [apply(basis, x) for x in xs]
    rounded, _ = round_bank(rw, rfmt, arm == "row")
    experts, den = round_bank(bank, efmt)
    s, h = dispatch(weights, xs)
    u, v = dispatch(rounded, rx)
    target, limited = output(bank, 1, s), output(bank, 1, h)
    trial, served = output(experts, den, u), output(experts, den, v)
    expected = (sum(a != b for a, b in zip(s, u, strict=True)),
                N*K - sum(len(a & b) for a, b in zip(s, u, strict=True)),
                N*K - sum(map(len, v)), sum(len(h[t]-v[t]) for t in range(N) if s[t] == u[t]),
                mse(trial, target), mse(served, target), mse(served, limited))
    if expected != observed:
        raise RuntimeError("direct ablation")


def experiment(seed):
    rng = Random(seed)
    first, second = frame(rng), frame(rng)
    training = WALSH + [[-v for v in row] for row in WALSH]
    old, new = [pca(inputs(basis, training)) for basis in (first, second)]
    mask = [rng.choice((-1, 1)) for _ in range(D)]
    draws = [[rng.randint(-4, 4) for _ in range(D)] for _ in range(N)]
    original, shift = inputs(first, draws), inputs(second, draws)
    isotropic = [scramble(rng, x) for x in original]
    if any(dot(x, x) != dot(y, y) or dot(x, x) != dot(z, z)
           for x, y, z in zip(original, shift, isotropic, strict=True)):
        raise RuntimeError("paired energy")

    def vector(gain):
        return apply(transpose(second), [gain*rng.randint(-12, 12) for _ in range(D)])

    weights = [vector(g) for g in (1, 1, 1, 2, 2, 3)]
    experts = [(w, vector(1)) for w in weights]
    perm = list(range(E))
    while any(i == j for i, j in enumerate(perm)):
        rng.shuffle(perm)
    base = {}
    for case, xs in zip(CASES, (original, shift, original, isotropic), strict=True):
        indices = perm if case == "shuffled" else range(E)
        bank = [row for j in indices for row in experts[j]]
        ref = route(weights, xs)
        exact = outputs(bank, xs)
        axes = {"pca": old} if case != "shift" else {"pca": new, "stale": old}

        def record(fmt, arm, trial, pred, den):
            row = score(ref, trial, exact, pred, den)
            if seed == SEEDS.start:
                direct_check(fmt, arm, xs, weights, bank, mask, axes, row)
            if case == "original":
                base[fmt, arm] = row[:4]
            if case == "shuffled" and row[:4] != base[fmt, arm]:
                raise RuntimeError("expert intervention")
            return case, fmt, arm, row

        yield record("exact", "base", ref, exact, 1)
        for fmt in FORMATS:
            for arm in ("raw", "row", "fwht", *axes):
                approx, _ = router(weights, fmt, arm, mask, axes)
                yield record(fmt, arm, route(approx, xs), exact, 1)
        for br, be in ((8, 2), (4, 4), (2, 5)):
            if E*D*(br + 2*be) != 144*8:
                raise RuntimeError("payload")
            approx, _ = quantize(weights, f"INT{br}")
            stored, den = quantize(bank, f"INT{be}")
            yield record("joint", f"{br}/{be}", route(approx, xs), outputs(stored, xs), den)


def decimal(x):
    n = round(x*10**6)
    return f"{n//10**6}.{n%10**6:06d}"


def run():
    data = {}
    csv = [",".join(("seed", "case", "format", "arm", *SCORES)) + "\n"]
    for seed in SEEDS:
        for case, fmt, arm, row in experiment(seed):
            data.setdefault((case, fmt, arm), []).append(row)
            csv.append(",".join(map(str, (seed, case, fmt, arm, *row))) + "\n")
    wire = "".join(csv).encode()
    if len(csv) != 2017:
        raise RuntimeError("design size")
    result = dict(seeds=[SEEDS.start, SEEDS.stop-1], tokens=N*len(SEEDS), edges=K*N*len(SEEDS),
                  rows=len(csv)-1, columns=[*SCORES, "fifo_wtl"], sha256=hashlib.sha256(wire).hexdigest())
    for (case, fmt, arm), rows in data.items():
        if len(rows) != len(SEEDS):
            raise RuntimeError("seed count")
        other = {"exact": "base", "joint": "4/4"}.get(fmt, "raw")
        if arm == "stale":
            other = "pca"
        diff = [r[5]-b[5] for r, b in zip(rows, data[case, fmt, other], strict=True)]
        wtl = [sum(v < 0 for v in diff), diff.count(0), sum(v > 0 for v in diff)]
        cols = [sum(col) for col in zip(*rows, strict=True)]
        result.setdefault(case, {}).setdefault(fmt, {})[arm] = [
            *cols[:4], *(decimal(v/len(rows)) for v in cols[4:]), wtl]
    summary = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    return {"ablation.csv": wire, "summary.json": summary.encode()}


if __name__ == "__main__":
    for name, content in run().items():
        path = Path(__file__).with_name(name)
        if sys.argv[1:] == ["--write"]:
            path.write_bytes(content)
        elif sys.argv[1:] or path.read_bytes() != content:
            raise RuntimeError("replay mismatch in " + name)
    print("PASS 24 paired seeds, 2016 scores")
