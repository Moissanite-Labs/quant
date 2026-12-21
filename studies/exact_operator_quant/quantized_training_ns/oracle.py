"""Generate the rational certificate by closed forms and explicit storage cells."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

CERT = Path(__file__).resolve().with_name("certificate.json")
MAPS = {3: (Q(3, 2), Q(-1, 2), Q(0)),
        5: (Q(6889, 2000), Q(-191, 40), Q(4063, 2000))}
# Degree, format, two numerators and common denominator, stored upper triangle.
CELLS = (
    (3, "BF16", 32, 10, 15, (Q(73, 16), Q(91, 64), Q(57, 128))),
    (3, "FP16", 104, 41, 50, (Q(277, 64), Q(1747, 1024), Q(1377, 2048))),
    (3, "FP8", 1, 11, 5, (Q(5, 128), Q(7, 16), Q(5))),
    (3, "FP4", 15, 9, 8, (Q(4), Q(2), Q(3, 2))),
    (5, "BF16", 13, 12, 14, (Q(221, 256), Q(51, 64), Q(47, 64))),
    (5, "FP16", 87, 16, 70, (Q(791, 512), Q(291, 1024), Q(107, 2048))),
    (5, "FP8", 8, 8, 9, (Q(13, 16),)*3),
    (5, "FP4", 4, 3, 4, (Q(1), Q(1), Q(1, 2))),
)


def descent():
    rows = []
    p = Q(1, 4)
    for h in (Q(1, 4), Q(2, 3), Q(1), Q(3, 2)):
        q = max(Q(0), h - 1 - h*p)
        right = p / (1 - q)
        left = q * right
        for start in (0, 1):
            end = int(h < Q(2, 3) and start == 1)
            rows.append([h, start, (end - p)**2, left, 1-left-right, right,
                         left + right - p*p, 1/(4*h*h), 1/(4*h*(2-h))])
    return rows


def crossings():
    records = {}
    for degree, fmt, i, j, den, (u, v, w) in CELLS:
        x, y = Q(i, den), Q(j, den)
        a, b, c = MAPS[degree]
        energy = x*x + y*y
        # Cayley-Hamilton reduces the rounded quadratic to a linear function.
        offset = a - c*(u*w - v*v)
        slope = b + c*(u+w)
        first = offset*x + slope*(u*x + v*y)
        second = offset*y + slope*(v*x + w*y)
        exact = a + b*energy + c*energy**2
        records[f"{degree}/{fmt}"] = [x, y, u, v, w, energy, energy*exact**2,
                                     first**2 + second**2,
                                     (first-x*exact)**2 + (second-y*exact)**2]
    return records


def denominators():
    rows = []
    for j in (4, 6, 12):
        v = Q(1, 4**j)
        # At 2^-8 the eight-bit linear lattice picks 1/255.
        for name, stored in (("INT4", 0), ("INT8", Q(1, 255) if j == 4 else 0),
                             ("FP8", v if j <= 6 else 0), ("log8", v)):
            gain = 1 if v == stored else (1 + Q(10**8, 2**j) if not stored else None)
            rows.append([v, name, stored, gain])
    return rows


def bounds():
    return {
        "fixed_discriminant": 11746472,
        "outer_interval": [Q(126372, 100000), Q(126373, 100000)],
        "critical_y": [[Q(3075, 10000), Q(3076, 10000)],
                       [Q(11027, 10000), Q(11028, 10000)]],
        "escape_squared": {"cubic": 5, "hermite": Q(7, 3), "variant": Q(9, 4)},
        "gram_budget_used": [Q(1, 2), Q(5, 4)*Q(1, 400) *
                             (Q(191, 40) + Q(4063, 2000)*(Q(25, 8)+Q(1, 400)))],
        "lost_gram_det": [Q(1, 2**24), 0],
        "zero_cubic": [Q(17320508, 10**7), 3, 0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    data = dict(descent=descent(), crossings=crossings(), bounds=bounds(),
                denominators=denominators())
    content = json.dumps(data, sort_keys=True, default=str, indent=2) + "\n"
    if parser.parse_args().emit:
        print(content, end="")
    elif content.encode() != CERT.read_bytes():
        raise RuntimeError("closed forms disagree with certificate")
    else:
        print("PASS rational closed forms")


if __name__ == "__main__":
    main()
