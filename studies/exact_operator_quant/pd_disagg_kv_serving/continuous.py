"""Minimise max(A/x + C*x + A+C+Y) over x > 0, using integer arithmetic."""

from math import gcd, isqrt
from typing import NamedTuple


def sign(a):
    return (a > 0) - (a < 0)


def radical_sign(a, b, d):
    """Sign of a + b sqrt(d). Square only opposite-signed terms."""
    if not b or not d:
        return sign(a)
    if a*b >= 0:
        return sign(b)
    return sign(a)*sign(a*a - b*b*d)


class Real(NamedTuple):
    """(a + b sqrt(d))/c with c positive."""
    a: int
    b: int
    d: int
    c: int

    def compare(self, other):
        # Sign of (u + v sqrt(d)) - w sqrt(e).
        u = self.a*other.c - other.a*self.c
        v, w = self.b*other.c, other.b*self.c
        t = radical_sign(u, v, self.d)
        if t != sign(w):
            return sign(t - sign(w))
        return t*radical_sign(u*u + v*v*self.d - w*w*other.d, 2*u*v, self.d)

    def reciprocal(self):
        a, b, d, c = self
        return real(c*a, -c*b, d, a*a-b*b*d)

    def over(self, scale):
        return real(self.a, self.b, self.d, self.c*scale)


def real(a, b, d, c):
    root = isqrt(d)
    if root*root == d or b == 0:
        a, b, d = a+b*root, 0, 0
    if c == 0:
        raise ArithmeticError("zero denominator")
    g = gcd(a, b, c)*sign(c)
    return Real(a//g, b//g, d, c//g)


def weights(x):
    inv = x.reciprocal()
    return (inv.a*x.c, inv.b*x.c, x.a*inv.c, x.b*inv.c, inv.c*x.c, x.d)


def value(path, w):
    p, q, y = path
    i, j, k, l, den, d = w
    return real(p*i + q*k + (p+q+y)*den, p*j + q*l, d, den)


def stationary(path):
    p, q, _ = path
    return real(0, 1, p*q, q)


def pair(left, right):
    """Return a minimiser of the two-path maximum and its lower-bound witness."""
    if left[0]*right[1] > right[0]*left[1]:
        left, right = right, left
    for path, other in ((left, right), (right, left)):
        r = stationary(path)
        w = weights(r)
        if value(path, w).compare(value(other, w)) >= 0:
            return r, (path,)
    # Left is increasing and right decreasing between the two stationary points.
    a = left[1] - right[1]
    b = sum(left) - sum(right)
    c = left[0] - right[0]
    r = real(-b, 1, b*b - 4*a*c, 2*a) if a else real(-c, 0, 0, b)
    return r, (left, right)


def minimum(paths):
    """Constraint generation. Every strict violation adds one path."""
    active = [max(paths, key=lambda p: 2*(p[0]+p[1])+p[2])]
    witness = tuple(active)
    r = stationary(active[0])
    while True:
        w = weights(r)
        best = value(witness[0], w)
        i, j, k, l, den, d = w
        top = witness[0]
        for p, q, y in paths:
            u, v, z = p-top[0], q-top[1], y-top[2]
            if radical_sign(u*i+v*k+(u+v+z)*den, u*j+v*l, d) > 0:
                top = (p, q, y)
        if top == witness[0]:
            theta = real(r.a+r.c, r.b, r.d, r.c).reciprocal()
            theta = real(theta.c-theta.a, -theta.b, theta.d, theta.c)
            return best, theta, witness
        if top in active:
            raise ArithmeticError("infeasible pair minimum")
        # By the interval intersection property the new optimum is attained
        # by one of the pairs containing the newly violated constraint.
        bound = None
        for old in active:
            candidate, support = pair(old, top)
            level = value(support[0], weights(candidate))
            if bound is None or level.compare(bound) > 0:
                bound, r, witness = level, candidate, support
        active.append(top)
