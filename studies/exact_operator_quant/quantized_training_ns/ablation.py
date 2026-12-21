"""Paired synthetic tests. Default mode checks both recorded files byte for byte."""

import argparse
import csv
import io
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(150001, 150025)
STEPS = (0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
FORMATS = {"full": None, "FP32": (24, -126), "BF16": (8, -126),
           "FP16": (11, -14), "FP8": (4, -6), "FP4": (2, 0)}
# a, b, c, guard radius, residual budget, stress input, escape root
MAPS = {
    "cubic": (1.5, -0.5, 0., 1.5, .5, 2.23606, math.sqrt(5)),
    "quintic": (3.4445, -4.775, 2.0315, 1.25, .04, 1.26372,
                math.sqrt((9550 + math.sqrt(11746472)) / 8126)),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def mean(values):
    return math.fsum(values) / len(values)


def wins(left, right):
    require(len(left) == len(right), "unpaired scores")
    return [sum(x < y for x, y in zip(left, right)),
            sum(x == y for x, y in zip(left, right)),
            sum(x > y for x, y in zip(left, right))]


def descent(rng, rows, result):
    sign = rng.choice((-1, 1))
    p = rng.randint(8, 24) / 64
    draws = [rng.random() for _ in range(256 + 4096)]
    for start in (1, 0):
        for h in STEPS:
            target = sign * p
            near = sr = sign * start
            det = noise = bias = 0.
            for i, u in enumerate(draws):
                near = round((1 - h) * near + h * target)
                x = (1 - h) * sr + h * target
                lo = math.floor(x)
                sr = lo + int(u < x - lo)
                if i >= 256:
                    det += (near - target)**2
                    noise += (sr - target)**2
                    bias += sr - target
            q = max(0., h - 1 - h*p)
            stationary = p * (1 + q) / (1 - q) - p*p
            values = det/4096, noise/4096, bias/4096, stationary
            key = f"start{start}/{h}"
            result.setdefault(key, []).append(values)
            rows.append(["descent", key, target, *values])


def rounded(x, fmt):
    if fmt == "full" or x == 0:
        return x
    precision, emin = FORMATS[fmt]
    step = math.ldexp(1., max(emin, math.frexp(x)[1] - 1) - precision + 1)
    y = round(x / step) * step
    if fmt == "FP4":
        return min(6., max(-6., y))
    if fmt == "FP8":
        return min(448., max(-448., y))
    return y


def rotation(rng):
    t = rng.randint(-1024, 1024) / 1024
    u, v = (1 - t*t) / (1 + t*t), 2*t / (1 + t*t)
    return u, -v, v, u


def product(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h


def gram(x):
    a, b, c, d = x
    return product(x, (a, c, b, d))


def norm(x):
    a, b, c, d = x
    return (math.hypot(a+d, b-c) + math.hypot(a-d, b+c)) / 2


def det(x):
    a, b, c, d = x
    return a*d - b*c


def scale(x, factor):
    return tuple(v * factor for v in x)


def apply(x, g, a, b, c):
    gx = product(g, x)
    return tuple(a*u + b*v + c*w for u, v, w in zip(x, gx, product(g, gx)))


def iterate(x, coeff, fmt, arm):
    a, b, c, radius, budget, _, root = coeff
    halves = crossing = 0
    for k in range(20):
        if arm == "guard" or (arm == "once" and k == 0):
            size = norm(x)
            if size > radius:
                x = scale(x, radius / size)
        while True:
            g = gram(x)
            h = tuple(rounded(t, fmt) for t in g)
            y = apply(x, h, a, b, c)
            if arm != "guard" or math.dist(y, apply(x, g, a, b, c)) <= budget:
                break
            x = scale(x, .5)
            halves += 1
            require(halves <= 200, "guard failed to terminate")
        if k == 0:
            non_pd = int(det(h) <= 0)
        x = y
        if norm(x) > root:
            crossing = k + 1
            break
    require(arm != "guard" or not crossing, "guard crossing")
    require(fmt != "full" or not crossing, "unrounded crossing")
    small = abs(det(x)) / norm(x) if norm(x) else 0.
    defect = math.dist(gram(x), (1., 0., 0., 1.))
    return crossing, halves, non_pd, small, defect


def matrices(rng, rows, result):
    left, right = rotation(rng), rotation(rng)
    for name, coeff in MAPS.items():
        for design, s in (("unit", 1.), ("edge", coeff[-2])):
            for kappa in (1, 10, 100, 1000):
                x = product(product(left, (s, 0., 0., s/kappa)), right)
                require(abs(norm(x) - s) < 1e-13 and
                        abs(det(x) - s*s/kappa) < 1e-13, "spectrum")
                for fmt in FORMATS:
                    key = f"{name}/{design}/{kappa}/{fmt}"
                    for arm in ("raw", "once", "guard"):
                        values = iterate(x, coeff, fmt, arm)
                        result.setdefault(key, {}).setdefault(arm, []).append(values)
                        rows.append(["matrix", key, arm, *values])


def store(v, mode):
    peak = max(v)
    if not peak or mode == "full":
        return v
    if mode == "FP8":
        return [peak * (rounded(256 * (x/peak), mode) / 256) for x in v]
    if mode == "log8":
        return [math.ldexp(peak, max(-254, round(math.log2(x/peak)))) if x else 0.
                for x in v]
    levels = {"INT4": 15, "INT8": 255}[mode]
    return [peak * (round(levels * (x/peak)) / levels) for x in v]


def trajectory(initial, spectrum, mode):
    w = initial.copy()
    m = v = [0.] * len(w)
    zeros = exit_step = 0
    gain = 1.
    for t in range(1, 129):
        g = [a*x for a, x in zip(spectrum, w)]
        m = [.9*x + .1*y for x, y in zip(m, g)]
        before = [.99*x + .01*y*y for x, y in zip(v, g)]
        v = store(before, mode)
        corr = 1 - .99**t
        for j, (x, y) in enumerate(zip(before, v)):
            zeros += int(x > 0 and y == 0)
            den = math.sqrt(y/corr) + 1e-8
            gain = max(gain, (math.sqrt(x/corr) + 1e-8) / den)
            w[j] = (1 - .01*.01)*w[j] - .01 * (m[j]/(1 - .9**t)) / den
        if max(map(abs, w)) > 1e6:
            exit_step = t
            break
    loss = math.fsum(a*x*x for a, x in zip(spectrum, w)) / 2
    return zeros, gain, exit_step, loss


def adam(rng, rows, result):
    initial = [rng.choice((-1, 1)) * rng.randint(512, 1536)/1024 for _ in range(16)]
    for name, spectrum in (("iso", [1.]*16), ("ill", [1., .1, .01, .001]*4)):
        for mode in ("full", "INT4", "INT8", "FP8", "log8"):
            values = trajectory(initial, spectrum, mode)
            key = f"{name}/{mode}"
            result.setdefault(key, []).append(values)
            rows.append(["adam", key, *values])


def aggregate(chains, runs, states):
    out = {"seeds": [SEEDS.start, SEEDS.stop - 1], "descent": {}, "matrix": {},
           "crossings": {}, "adam": {}}
    for key, group in chains.items():
        d, s, bias, theory = zip(*group)
        out["descent"][key] = dict(rtn=mean(d), sr=mean(s), theory=mean(theory),
                                   mean_error=mean(bias), sr_wtl=wins(s, d))
    for key, arms in runs.items():
        name, design, _, fmt = key.split("/")
        total = out["crossings"].setdefault(f"{name}/{design}/{fmt}", [0, 0, 0])
        summary = {}
        for index, (label, group) in enumerate(arms.items()):
            cross, halves, bad, small, defect = zip(*group)
            count = sum(t > 0 for t in cross)
            total[index] += count
            summary[label] = [count, sum(halves), sum(bad)]
            for data in (small, defect):
                values = [v for t, v in zip(cross, data) if t == 0]
                summary[label].append(mean(values) if values else None)
            if label != "raw":
                pairs = list(zip(group, arms["raw"]))
                both = [(x[-1], y[-1]) for x, y in pairs if not (x[0] or y[0])]
                summary[label] += [sum(y[0] > 0 and x[0] == 0 for x, y in pairs),
                                   sum(x[0] > 0 and y[0] == 0 for x, y in pairs),
                                   wins([x for x, y in both], [y for x, y in both])]
        out["matrix"][key] = summary
    for key, group in states.items():
        zeros, gains, exits, losses = zip(*group)
        final = [loss for t, loss in zip(exits, losses) if not t]
        summary = dict(zeros=sum(zeros), peak_gain=max(gains), exits=len(losses)-len(final),
                       loss=mean(final) if final else None)
        for ref in ("full", "log8"):
            other = states[key.split("/")[0] + "/" + ref]
            both = [(x[-1], y[-1]) for x, y in zip(group, other) if not (x[2] or y[2])]
            summary["vs_" + ref] = wins([x for x, y in both], [y for x, y in both])
        out["adam"][key] = summary
    return out


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return float(f"{value:.9g}") if isinstance(value, float) else value


def calculate():
    chains, runs, states = {}, {}, {}
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["seed", "experiment", "case", "a", "b", "c", "d", "e", "f"])
    for seed in SEEDS:
        rng = random.Random(seed)
        rows = []
        descent(rng, rows, chains)
        matrices(rng, rows, runs)
        adam(rng, rows, states)
        require(len(rows) == 312, "incomplete seed")
        for row in rows:
            writer.writerow([seed, *compact(row)] + [""]*(8 - len(row)))
    summary = compact(aggregate(chains, runs, states))
    return {"ablation.csv": stream.getvalue(),
            "summary.json": json.dumps(summary, sort_keys=True, allow_nan=False,
                                       separators=(",", ":")) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    require(rounded(1.125, "FP4") == 1 and rounded(1.25, "FP4") == 1
            and rounded(1.75, "FP4") == 2 and rounded(2**-10, "FP8") == 0,
            "rounding cells")
    for name, data in calculate().items():
        path = ROOT / name
        if args.write:
            path.write_bytes(data.encode())
        require(path.read_bytes() == data.encode(), name + " mismatch")
    print("PASS 24 paired seeds, 7488 rows")


if __name__ == "__main__":
    main()
