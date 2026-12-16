"""Rational oracles for the rotation, spherical lookup and RoPE centring."""

from fractions import Fraction as Q
from functools import cache
from math import lcm
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import book, rays, transform_matrix
from model import rotate


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def determinant(matrix):
    """Bareiss elimination in arbitrary precision, with checked exact divisions."""
    a = matrix.tolist()
    sign = previous = 1
    for i in range(len(a) - 1):
        if not a[i][i]:
            pivot = next((j for j in range(i + 1, len(a)) if a[j][i]), None)
            if pivot is None:
                return 0
            a[i], a[pivot] = a[pivot], a[i]
            sign = -sign
        for row in a[i+1:]:
            for j in range(i + 1, len(a)):
                numerator = row[j] * a[i][i] - row[i] * a[i][j]
                row[j], rem = divmod(numerator, previous)
                check(rem == 0, "inexact Bareiss step")
        previous = a[i][i]
    return sign * a[-1][-1]


def verify_transform():
    m = transform_matrix()
    # Products and partial sums are bounded by 192 * 2**2.
    check(m.dtype == np.int64 and m.min() >= -2 and m.max() <= 2, "GT range")
    check(np.array_equal(m @ m.T, 24**2 * np.eye(192, dtype=np.int64)), "GT Gram")
    cross = np.array([[1, -2, -2], [-2, 1, -2], [-2, -2, 1]], dtype=np.int64)
    sweep = m[:64, :64]
    check(np.array_equal(m, np.kron(cross, sweep)), "GT factorisation")
    det = Q(determinant(cross), 3**3)**64 * Q(determinant(sweep), 8**64)**3
    check(det == 1, "GT orientation")


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


@cache
def squared_norms(name):
    return tuple(dot(r, r) for r in rays(name))


def nearest(name, x):
    """Exact nearest unit direction, first index on ties.

    Rank by sign(dot) * dot² / norm², a strictly increasing function of
    cosine at fixed nonzero x. Clear input denominators and cross multiply
    using Python integers, even when the normalized rays are irrational.
    """
    x = tuple(map(Q, x))
    scale = lcm(*(a.denominator for a in x))
    x = tuple(int(scale * a) for a in x)
    best = None
    for i, (r, n) in enumerate(zip(rays(name), squared_norms(name), strict=True)):
        d = dot(x, r)
        score = d * abs(d)
        if best is None or score * denominator > numerator * n:
            best, numerator, denominator = i, score, n
    return best


def verify_rounding(ray, unit):
    """Check the binary32 decoder against exact midpoint intervals."""
    n = dot(ray, ray)
    for a, f in zip(ray, unit, strict=True):
        if a == 0:
            check(f == 0, "zero coordinate")
            continue
        check((a < 0) == (f < 0), "direction sign")
        f = abs(f)
        low = Q(float(np.nextafter(f, np.float32(0))))
        high = Q(float(np.nextafter(f, np.float32(1))))
        centre = Q(float(f))
        # The exact positive coordinate |a| / sqrt(n) lies strictly
        # between these midpoints. None of these tables has midpoint ties.
        check(n*(low+centre)**2 < 4*a*a < n*(high+centre)**2, "direction rounding")


def verify_book(name, size):
    table = rays(name)
    check(len(set(table)) == len(table) == size, "ray count")
    check({tuple(-v for v in r) for r in table} == set(table), "missing antipode")
    unit = book(name)
    check(unit.dtype == np.float32 and unit.shape == (size, len(table[0])), "table layout")
    for i, r in enumerate(table):
        check(nearest(name, r) == i, "exact self-decode")
        verify_rounding(r, unit[i])

    # Independent minimisation over nonnegative radial scales. Antipodality
    # guarantees that a maximum directional dot product is nonnegative.
    def error(r):
        a = max(Q(0), dot(x, r)) / dot(r, r)
        return sum((v-a*w)**2 for v, w in zip(x, r, strict=True))

    n = len(table[0])
    for probe in ([0]*n, [1]*n, [-1]+[0]*(n-1), [1, -1, 1+Q(1, 2**60)]+[0]*(n-3),
                  [Q((-1)**i, 2*i+1) for i in range(n)]):
        x = tuple(map(Q, probe))
        expected = min(range(size), key=lambda i: error(table[i]))
        check(nearest(name, x) == expected, "exact projection mismatch")


def verify_rope():
    # Exercise the live split-half routine with rational object arrays.
    # R is linear in c and s separately from its input. The first two
    # phases cover both coefficients, so the identity needs no trig rounding.
    k = np.array([Q(i-73, 23) for i in range(192)]).reshape(3, 64)
    b = np.array([Q(i-47, 128) for i in range(192)]).reshape(3, 64)
    for phase in ((Q(1), Q(0)), (Q(0), Q(1)), (Q(3, 5), Q(4, 5))):
        centred = rotate(k-b, phase)
        original = rotate(k, phase)
        check(np.array_equal(centred + rotate(b, phase), original), "RoPE correction")
        if phase[1]:
            check(not np.array_equal(centred + b, original), "unrotated bias null")


def main():
    verify_transform()
    for name, size in (("d4", 24), ("cube", 16), ("six", 1024)):
        verify_book(name, size)
    verify_rope()
    print("GT Gram = I, det = +1, 1064 ray round trips, RoPE correction passed")


if __name__ == "__main__":
    main()
