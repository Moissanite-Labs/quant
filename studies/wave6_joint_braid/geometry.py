"""Deterministic direction tables and integer numerator of GT-Thorp-192."""

from functools import cache
from itertools import combinations, product
from math import prod

import numpy as np


def _six():
    """Double-bridge edge rays at t = 217/1250, with denominators cleared.

    The wire order is W, both bridges per directed edge, then shared P
    once per undirected edge. The fan's lower-dimensional face generators
    are not part of this spherical code.
    """
    eta = (1, 1, 1, -1, -1, -1)
    bridges = {
        1: ((815425, 1383297), (275288, 1161001)),
        -1: ((414446, 824142), (-58232, 1062269)),
    }
    corners, middle, ends = [], [], []
    for s in product((1, -1), repeat=6):
        parity = prod(s)
        corners.append(tuple(a * (1250 + 217 * parity * b) for a, b in zip(s, eta)))
        for k in range(6):
            branch = parity * eta[k]

            def edge(h, z):
                return tuple(a * (h if j == k else z if j // 3 == k // 3 else 1000000)
                             for j, a in enumerate(s))

            middle.extend(edge(h, z) for h, z in bridges[branch])
            if s[k] == 1:  # Flipping s[k] leaves P unchanged.
                ends.append(edge(branch * 227966, 1139822))
    return tuple(corners + middle + ends)


@cache
def rays(name):
    """Exact integer representatives, in direction-index order."""
    if name == "d4":
        return tuple(tuple(a if k == i else b if k == j else 0 for k in range(4))
                     for i, j in combinations(range(4), 2)
                     for a, b in product((1, -1), repeat=2))
    if name == "cube":
        return tuple(product((1, -1), repeat=4))
    if name == "six":
        return _six()
    raise ValueError("unknown direction table")


@cache
def book(name):
    """Return the same precomputed unit directions for encode and decode."""
    x = np.asarray(rays(name), dtype=np.float64)
    x /= np.sqrt((x * x).sum(axis=1, keepdims=True))
    table = x.astype(np.float32, order="C")
    table.setflags(write=False)
    return table


def _word(i):
    """Indexed SplitMix64 with seed 71."""
    mask = (1 << 64) - 1
    z = (71 + 0x9E3779B97F4A7C15 * (i + 1)) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def transform_matrix():
    """For an input column x the GT-Thorp output is M @ x / 24."""
    h = np.eye(64, dtype=np.int64)
    for layer in range(6):
        signs, swaps = _word(2 * layer), _word(2 * layer + 1)
        gap = 1 << layer
        low = (i for i in range(64) if not i & gap)
        for p, a in enumerate(low):
            b = a + gap
            f = h[a] * (1 if signs & (1 << a) else -1)
            g = h[b] * (1 if signs & (1 << b) else -1)
            u, v = (b, a) if swaps & (1 << p) else (a, b)
            h[u], h[v] = f + g, f - g
    # Unnormalised head reflection and six butterflies cost factors 3 and 8.
    return np.kron(3 * np.eye(3, dtype=np.int64) - 2, h)
