"""Independent integer oracle: consume a candidate transcript on stdin."""

import hashlib
import json
import sys
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def h(i, j):
    return (-1)**((i & j).bit_count() & 1)


def mask_counts():
    xor = cyclic = total = 0
    for six in combinations(range(16), 6):
        s = set(six)
        a = [1-2*(i in s) for i in range(16)]
        spectrum = [sum(h(k, i)*a[i] for i in range(16)) for k in range(16)]
        # Also check Wiener-Khinchin (not just flatness) for every support.
        corr = [sum(a[i]*a[i ^ j] for i in range(16)) for j in range(16)]
        require(all(v*v == sum(h(k, j)*corr[j] for j in range(16))
                    for k, v in enumerate(spectrum)), "correlation identity")
        xor += all(abs(v) == 4 for v in spectrum)
        cyclic += all(sum(v*w for v, w in zip(a, a[j:]+a[:j])) == 0 for j in range(1, 16))
        total += 1
    return [total, xor, cyclic]


MINUS = {0, 1, 2, 4, 8, 15}


def qr_oracle():
    """Row-major integer numerators; clear both denominators before checking."""
    eye = (1, 0, 0, 1)
    source = (3, 0, 4, 1)
    scaled = (2, 0, 0, 1)
    q_bad = (-5033164, -6710886, 2209086, 9022298)
    r_bad = (-41943032, -6710886, 4, -5033165)
    unit = 1 << 23
    cases = [(source, (-3, 4, -4, -3), 5, (-25, -4, 0, -3), 5),
             (source, q_bad, unit, r_bad, unit), (scaled, scaled, 1, eye, 1),
             (source, eye, 1, source, 1), (source, eye, 1, eye, 1)]
    verdicts = []
    for target, (a, b, c, d), u, (e, f, g, h_), v in cases:
        product = (a*e+b*g, a*f+b*h_, c*e+d*g, c*f+d*h_)
        if (a*a+c*c, a*b+c*d, b*b+d*d) != (u*u, 0, u*u) or g or (
                product != tuple(u*v*x for x in target)):
            verdicts.append("reject")
        else:
            i, j, k, l = target
            verdicts.append(["1", str(-(i*i+j*j+k*k+l*l)), str((i*l-j*k)**2)])
    a, _, c, d = q_bad
    e, _, g, _ = r_bad
    return verdicts, str(F(c*e+d*g, unit**2)), str(F(a*a+c*c, unit**2))


def frame(xs):
    # Four times the physical coefficient, no division.
    return [sum(h(i, j)*(-x if j in MINUS else x) for j, x in enumerate(xs))
            for i in range(16)]


def analysis(xs):
    w = frame(xs)
    a = max(map(abs, w))
    if not a:
        return ["0", 0, 0, [0]*16, ["0"]*5]
    # In units of 1/(16a), digit v = (15*w/a+15)/2.
    v = [120*(z+a) for z in w]
    period = 16*a
    counts = []
    for k in range(16):
        # Compare to half-integer bin edges by distance to the nearest copy.
        ds = [(x-(8+k)*a) % period for x in v]
        counts.append(sum(d <= a or d >= period-a for d in ds))
    require(sum(counts) <= 48 and min(counts) <= 3, "collision bound")
    k = min(range(16), key=counts.__getitem__)
    t = k - 16*(k >= 8)
    circ = 17*period
    eligible = {}
    for cut in range(17):
        ys = [(x - (16*cut+t)*a) % circ for x in v]
        if all(4*a < y < circ-4*a for y in ys):
            eligible[cut] = sum(y*y for y in ys)
    cut = min(eligible, key=eligible.__getitem__)
    pair = min(7, cut >> 1)

    # Each reconstruction level is in units of a/(4*15*64).
    book = [64*(2*i-15) + 8*t for i in range(16)]
    center = 64*(4*pair-14) + 8*t
    book[2*pair:2*pair+2] = sorted([center*7//8, center*9//8])
    codes = [min(range(16), key=lambda i: (960*z-a*book[i])**2) for z in w]
    mixed = F(sum((960*z-a*book[i])**2 for z, i in zip(w, codes)), 3840**2)
    # Independent exhaustive closest level, not the encoder's rounding formula.
    peak = max(map(abs, xs))
    errs = []
    for gain in range(64, 192):
        levels = [(2*i-15)*gain*peak for i in range(16)]
        errs.append(sum(min((1920*x-l)**2 for l in levels) for x in xs))
    zero = F(sum(min((7*x-j*peak)**2 for j in range(-7, 8)) for x in xs), 49)
    frame_only = F(sum(min((15*y-j*a)**2 for j in range(-15, 16, 2)) for y in w), 60**2)
    return [str(F(a, 4)), k, pair, codes, list(map(str, [
        F(errs[64], 1920**2), F(min(errs), 1920**2), mixed, zero, frame_only]))]


def pct(base, arm):
    ratio = arm/base
    # floor(10^4 sqrt(ratio)) gives a rigorous one-basis-point enclosure.
    lo = isqrt((ratio.numerator*10000**2)//ratio.denominator)
    return {"squared_ratio": str(ratio), "drop_pct": f"100*(1-sqrt({ratio}))",
            "drop_pct_bounds": [str(F(9999-lo, 100)), str(F(10000-lo, 100))],
            "pass": 400*arm <= 289*base}


def verify(report):
    require(report["census"] == mask_counts() == [8008, 448, 0], "support census")
    gap = sum(4*F(i, 24)**2 for i in range(-8, 8))
    require(report["cut_gap"] == list(map(str, (gap, 72*16**2*gap))), "affine energy")
    require(report["grid_counts"] == [9]*16, "sharp 3m")
    verdicts, bad_product, bad_gram = qr_oracle()
    require(report["qr"] == verdicts == [["1", "-26", "9"]] + ["reject"]*4, "QR guards")
    require(report["bad_qr10"] == bad_product == "-11581966087445/8796093022208" and
            report["bad_gram00"] == bad_gram == "7553200201573/17592186044416", "binary witness")
    raw = Path(__file__).with_name("blocks.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() ==
            "7a557e2259422d96773ae433900e04bb06ad31ba318f7aa38c5e69a609ba0c7e", "corpus")
    groups = {}
    for line, row in zip(raw.splitlines(), report["rows"], strict=True):
        family, seed, trial, x, perm = json.loads(line)
        require(row[:3] == [family, seed, trial] and sorted(perm) == list(range(16)), "pairing")
        for view, xs, result in zip(("ordered", "scrambled"), (x, [x[i] for i in perm]), row[3:], strict=True):
            expected = analysis(xs)
            require(result == expected, f"{family}:{seed}:{trial}:{view}")
            groups.setdefault(f"{family}/{view}", []).append(list(map(F, result[-1])))
    result = {}
    for label, errors in groups.items():
        summary = {}
        for name, op in (("worst", max), ("pooled", sum)):
            u, tuned, arm, zero, frame_only = map(op, zip(*errors))
            summary[name] = {"errors_squared": list(map(str, (u, tuned, arm, zero, frame_only))),
                             "fixed": pct(u, arm), "tuned": pct(tuned, arm),
                             "zero": pct(zero, arm), "frame_only": pct(frame_only, arm)}
        result[label] = summary
    rays = [analysis([1]+[0]*15), analysis([1-2*(j in MINUS) for j in range(16)])]
    require(rays == report["rays"], "ray anchors")
    # If p is the fraction of input squared energy on unit coordinate impulses,
    # normalize the second anchor by its input squared norm (16).
    margins = [(400*F(r[-1][2])-289*F(r[-1][0])) / norm for r, norm in zip(rays, (1, 16))]
    require(margins[0] < 0 < margins[1], "opposite regimes")
    return {"families": result, "ray_errors_squared": [r[-1] for r in rays],
            "impulse_energy_fraction_at_15pct": str(margins[1]/(margins[1]-margins[0]))}


if __name__ == "__main__":
    print(json.dumps(verify(json.load(sys.stdin)), sort_keys=True, indent=2))
