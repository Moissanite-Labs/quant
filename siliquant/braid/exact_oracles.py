"""Small rational checks independent of the numerical kernels and NumPy."""

from fractions import Fraction as Q


def z2_extrema():
    """Evaluate the degree-two alternant at the endpoints and critical point."""
    nodes = (Q(1, 4), Q(1, 2), Q(1))
    values = tuple(Q(10, 9) * x / (x * x + Q(1, 4)) for x in nodes)
    if values != (Q(8, 9), Q(10, 9), Q(8, 9)):
        raise ArithmeticError("unexpected rational extrema")
    return values


def _multiply(a, b):
    columns = tuple(zip(*b, strict=True))
    return tuple(tuple(sum(x * y for x, y in zip(row, col, strict=True))
                       for col in columns) for row in a)


def householder3():
    """Return the exact cross-head factor after checking the involution."""
    h = tuple(tuple(Q(1 if i == j else -2, 3) for j in range(3)) for i in range(3))
    square = _multiply(h, h)
    if any(x != (i == j) for i, row in enumerate(square) for j, x in enumerate(row)):
        raise ArithmeticError("nonzero Householder residual")
    return h


def _spd(matrix):
    """Check symmetry and all positive pivots via exact Schur complements."""
    a = tuple(tuple(map(Q, row)) for row in matrix)
    if not a or any(len(row) != len(a) for row in a) or a != tuple(zip(*a)):
        raise ValueError("expected a nonempty square symmetric matrix")
    tail = a
    while tail:
        pivot, *u = tail[0]
        if pivot <= 0:
            raise ValueError("expected positive definite matrix")
        tail = tuple(tuple(x - row[0] * y / pivot for x, y in zip(row[1:], u))
                     for row in tail[1:])
    return a


def whitening_error_squared(h, z):
    """Check H, Z and Z H Z are SPD and return exact ||Z H Z - I||_F² / n.

    Intended for small fixtures. Passing binary64 entries checks those actual
    stored rationals, without rounding the intermediate products.
    """
    h, z = _spd(h), _spd(z)
    if len(h) != len(z):
        raise ValueError("dimension mismatch")
    w = _spd(_multiply(_multiply(z, h), z))
    return sum((x - (i == j))**2 for i, row in enumerate(w)
               for j, x in enumerate(row)) / len(w)
