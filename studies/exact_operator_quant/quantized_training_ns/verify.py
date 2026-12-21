"""Rebuild the certificate from transition probabilities and direct products."""

import json
from fractions import Fraction as F
from math import floor, isqrt
from pathlib import Path

A, B, C = F("3.4445"), F("-4.7750"), F("2.0315")
FORMATS = {"BF16": (8, -126), "FP16": (11, -14), "FP32": (24, -126),
           "FP8": (4, -6), "FP4": (2, 0)}


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def transition(x):
    i = floor(x)
    u = x - i
    law = {j: p for j, p in ((i, 1-u), (i+1, u)) if p}
    check(sum(j*p for j, p in law.items()) == x, "unbiased")
    check(sum((j-x)**2*p for j, p in law.items()) == u*(1-u) <= F(1, 4),
          "conditional variance")
    return law


def stationary(h, p):
    # Balance the two outer states with mass one provisionally assigned to zero.
    kernel = [transition(i + h*(p-i)) for i in (-1, 0, 1)]
    back = kernel[2].get(-1, 0)
    right = kernel[1][1] / (1 - kernel[2].get(1, 0) - back*kernel[0].get(1, 0))
    left = back*right
    weights = [t/(left + 1 + right) for t in (left, 1, right)]
    for j in range(-1, 2):
        mass = sum(law.get(j, 0)*w for law, w in zip(kernel, weights))
        check(mass == weights[j+1] >= 0, "stationarity")
    check(weights[2] - weights[0] == p, "stationary mean")
    mse = sum((i-p)**2*w for i, w in enumerate(weights, -1))
    check(mse <= 1/(4*(1-(1-h)**2)), "variance ceiling")
    return weights, mse


def descent():
    for h in map(F, ("1/8", "1/4", "1/2", "3/4", "1", "5/4", "3/2")):
        for i in range(8, 25):
            p = F(i, 64)
            _, mse = stationary(h, p)
            q = max(0, h - 1 - h*p)
            check(mse == p*(1+q)/(1-q)-p*p, "test law")
    for i in range(-64, 65):
        for j in range(-4, 5):
            x = F(i, 8)
            d = abs(x-j)
            check((round(x) == j) == (d < F(1, 2) or d == F(1, 2) and j % 2 == 0),
                  "nearest cell")
            transition(x)
    rows = []
    p = F(1, 4)
    for h in map(F, ("1/4", "2/3", "1", "3/2")):
        weights, mse = stationary(h, p)
        bias2 = (F(1, 2)/h)**2
        ceiling = 1/(4*(1-(1-h)**2))
        check((ceiling-bias2)*(h-1) > 0 or ceiling == bias2 and h == 1, "crossover")
        for start in (0, 1):
            end = round(start + h*(p-start))
            check(round(end + h*(p-end)) == end, "RTN fixed point")
            rows.append([h, start, (end-p)**2, *weights, mse, bias2, ceiling])
    return rows


def fp(x, name):
    # Grow the spacing until the significand fits. Examples stay below overflow.
    precision, emin = FORMATS[name]
    step = F(2)**(emin - precision + 1)
    while abs(x) >= step * 2**precision:
        step *= 2
    return step * round(x/step)


def act(degree, h, x):
    def multiply(z):
        return [sum(i*j for i, j in zip(row, z)) for row in h]
    hx = multiply(x)
    if degree == 3:
        return [(3*u-v)/2 for u, v in zip(x, hx)]
    return [A*u+B*v+C*w for u, v, w in zip(x, hx, multiply(hx))]


def energy(x):
    return sum(u*u for u in x)


def crossings():
    examples = {
        3: {"BF16": (32, 10, 15), "FP16": (104, 41, 50),
            "FP8": (1, 11, 5), "FP4": (15, 9, 8)},
        5: {"BF16": (13, 12, 14), "FP16": (87, 16, 70),
            "FP8": (8, 8, 9), "FP4": (4, 3, 4)},
    }
    results = {}
    for degree, cases in examples.items():
        for fmt, (i, j, den) in cases.items():
            x = [F(i, den), F(j, den)]
            g = [[u*v for v in x] for u in x]
            h = [[fp(t, fmt) for t in row] for row in g]
            ref = act(degree, g, x)
            out = act(degree, h, x)
            low, high = (5, 5) if degree == 3 else (F("1.26372")**2, F("1.26373")**2)
            check(max(energy(x), energy(ref)) < low <= high < energy(out), "escape")
            diff = energy([v-u for u, v in zip(ref, out)])
            results[f"{degree}/{fmt}"] = [*x, *h[0], h[1][1], energy(x), energy(ref),
                                         energy(out), diff]
    return results


def bounds():
    def gain(y):
        return A+B*y+C*y*y

    def derivative(y):
        return A+3*B*y+5*C*y*y

    disc = 9550**2 - 4*4063*(6889-2000)
    check(isqrt(disc)**2 < disc and B*B < 4*A*C, "quintic discriminants")
    lo, hi = F("1.26372"), F("1.26373")
    check(gain(lo**2) < 1 < gain(hi**2) and derivative(lo**2) > 6,
          "outer repeller")
    check(gain(F(".86802")**2) > 1 > gain(F(".86803")**2)
          and derivative(F(".86803")**2) < -1, "inner repeller")
    boxes = [[F(".3075"), F(".3076")], [F("1.1027"), F("1.1028")]]
    radius = F(5, 4)
    for l, r in boxes:
        check(derivative(l)*derivative(r) < 0, "critical point")
        check(r*(A+B*l+C*r*r)**2 < F("1.21")**2, "critical value")
    check(radius*gain(radius**2) < F("1.21"), "endpoint")
    escape = {"cubic": 3+2}
    for name, c in (("hermite", F(3, 8)), ("variant", F(2, 5))):
        y = 1 + 1/(2*c)
        check(1 - (y-1)/2 + c*(y-1)**2 == 1, "variant fixed point")
        escape[name] = y
    costs = []
    for r, b, c, eps, limit in ((F(3, 2), F(-1, 2), 0, F(2, 3), F(1, 2)),
                                (radius, B, C, F(1, 400), F(1, 25))):
        bound = r * (abs(b)*eps + c*((r*r+eps)**2 - r**4))
        check(bound <= limit, "Gram perturbation")
        costs.append(bound)
    s = F("1.7320508")
    d = F(1, 4096)
    for fmt in FORMATS:
        det = fp(F(1), fmt)*fp(1+d*d, fmt) - fp(F(1), fmt)**2
        check(det == 0 and d > 0, "lost Gram direction")
        y = fp(s*s, fmt)
        out = act(3, [[y]], [s])[0]
        check(s*s < 3 == y and out == 0, "zero cubic")
    return dict(fixed_discriminant=disc, outer_interval=[lo, hi], critical_y=boxes,
                escape_squared=escape, gram_budget_used=costs,
                lost_gram_det=[d*d, int(det)], zero_cubic=[s, int(y), int(out)])


def denominators():
    rows = []
    eps = F(1, 100000000)
    for root in (F(1, 16), F(1, 64), F(1, 4096)):
        v = root*root
        codes = {}
        for bits in (4, 8):
            n = 2**bits - 1
            lattice = [F(i, n) for i in range(n+1)]
            codes[f"INT{bits}"] = min(lattice, key=lambda y: abs(y-v))
            check(round(F(1, 2*n)*n) == 0, "zero cell tie")
        codes["FP8"] = fp(256*v, "FP8")/256
        codes["log8"] = min((F(2)**(-j) for j in range(255)), key=lambda y: max(y/v, v/y))
        for name, stored in codes.items():
            # Leave the one irrational ratio unevaluated.
            a, b = isqrt(stored.numerator), isqrt(stored.denominator)
            gain = None
            if F(a, b)**2 == stored:
                ratio = (root + eps) / (F(a, b) + eps)
                gain = int(ratio) if ratio == 1 else ratio
            rows.append([v, name, stored or 0, gain])
    return rows


def main():
    computed = dict(descent=descent(), crossings=crossings(), bounds=bounds(),
                    denominators=denominators())
    encoded = json.dumps(computed, sort_keys=True, indent=2, default=str) + "\n"
    cert = Path(__file__).resolve().with_name("certificate.json")
    check(encoded.encode() == cert.read_bytes(), "certificate mismatch")
    print("PASS direct rational checks, 119 stationary test laws and 8 escape witnesses")


if __name__ == "__main__":
    main()
