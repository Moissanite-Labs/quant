"""Exact 16-coordinate study codec. No fitted parameters or library transforms."""

from fractions import Fraction as F
from itertools import combinations
from math import lcm
from typing import NamedTuple


def exact(x):
    if type(x) not in (int, F):
        raise TypeError("expected an integer or Fraction")
    return F(x)


def block(values):
    values = tuple(map(exact, values))
    if len(values) != 16:
        raise ValueError("expected 16 coordinates")
    return values


def energy(values):
    return sum(x * x for x in map(exact, values))


def shift_counts(xs, n, length):
    """Distance to kL/(4n) + (L/4)Z, in units of L/(4n)."""
    length = exact(length)
    if type(n) is not int or n <= 0 or length <= 0:
        raise ValueError("expected a positive grid count and scale")
    digits = [4 * n * exact(x) / length for x in xs]
    return tuple(sum(min((v-k) % n, (k-v) % n) <= 1 for v in digits)
                 for k in range(n))


def safe_cut(xs, length):
    """Least minimum-energy safe lift; omit the common positive energy factor."""
    length = exact(length)
    xs = tuple(map(exact, xs))
    if not xs or length <= 0:
        raise ValueError("expected a nonempty block and positive scale")
    period = 8 * (len(xs) + 1) * length
    safe = []
    for j in range(len(xs) + 1):
        lifted = tuple((x - 8*j*length) % period for x in xs)
        if all(min(y, period-y) > 2*length for y in lifted):
            safe.append((energy(lifted), j, lifted))
    return min(safe)[1:]


def cut_gap(xs, steps, length):
    """Fixed safe cut at the first endpoint, not four independent minimisers."""
    xs, steps = tuple(map(exact, xs)), tuple(map(exact, steps))
    n = len(xs)
    length = exact(length)
    if len(steps) != n or length <= 0 or any(abs(3*u) > length for u in steps):
        raise ValueError("outside the no-wrap segment bound")
    cut, _ = safe_cut(xs, length)
    period = 8*(n+1)*length
    energies = [energy([(x+i*u-8*cut*length) % period for x, u in zip(xs, steps)])
                for i in range(4)]
    gap = energies[0]+energies[3]-energies[1]-energies[2]
    return gap, 72*n*n*gap/length**2


SUPPORT = (0, 1, 2, 4, 8, 15)


def walsh(xs):
    a = list(block(xs))
    for width in (1, 2, 4, 8):
        for start in range(0, 16, 2*width):
            for i in range(start, start+width):
                j = i + width
                a[i], a[j] = a[i] + a[j], a[i] - a[j]
    return tuple(x / 4 for x in a)


def signed(xs):
    return tuple(-v if i in SUPPORT else v for i, v in enumerate(block(xs)))


def census():
    counts = [0, 0, 0]
    for support in combinations(range(16), 6):
        s = set(support)
        counts[0] += 1
        # Intersection size 2 gives autocorrelation 16 - 4*(6-2) = 0.
        counts[1] += all(sum((i ^ k) in s for i in s) == 2 for k in range(1, 16))
        counts[2] += all(sum((i+k) % 16 in s for i in s) == 2 for k in range(1, 16))
    return counts


def levels(k, pair):
    if type(k) is not int or not 0 <= k < 16 or type(pair) is not int or not 0 <= pair < 8:
        raise ValueError("invalid codebook indices")
    offset = F(k if k < 8 else k-16, 16)
    values = [2*i - 15 + 2*offset for i in range(16)]
    center = (values[2*pair] + values[2*pair+1]) / 2
    # Split only this parent. The other seven pairs keep their unit half-gap.
    gap = abs(center) / 8
    values[2*pair:2*pair+2] = [center-gap, center+gap]
    return values


class Packet(NamedTuple):
    peak: F
    shift: int
    pair: int
    codes: tuple


def encode(xs):
    z = walsh(signed(block(xs)))
    peak = max(map(abs, z))
    if not peak:
        return Packet(peak, 0, 0, (0,)*16)
    digits = [(15*v/peak + 15)/2 for v in z]
    counts = shift_counts([v-F(1, 2) for v in digits], 16, 4)
    k = counts.index(min(counts))
    s = F(k if k < 8 else k-16, 16)
    cut, _ = safe_cut([v-s for v in digits], F(1, 8))
    pair = min(cut//2, 7)
    book = levels(k, pair)
    codes = tuple(min(range(16), key=lambda i: abs(15*v - peak*book[i])) for v in z)
    return Packet(peak, k, pair, codes)


def decode(packet):
    peak, k, pair, codes = packet
    peak = exact(peak)
    if (peak < 0 or type(k) is not int or not 0 <= k < 16
            or type(pair) is not int or not 0 <= pair < 8 or len(codes) != 16
            or any(type(i) is not int or not 0 <= i < 16 for i in codes)):
        raise ValueError("invalid packet")
    book = levels(k, pair)
    return signed(walsh([peak*book[i]/15 for i in codes]))


def uniform_error(xs, tuned=False):
    """Squared error. Spend the same seven index bits on scale if tuned."""
    xs = block(xs)
    denom = lcm(*(x.denominator for x in xs))
    ticks = [int(x*denom) for x in xs]
    peak = max(map(abs, ticks))
    if not peak:
        return F(0)
    best = None
    for code in (range(64, 192) if tuned else (128,)):
        m = peak*code
        err = 0
        for x in ticks:
            # Nearest index in [0,15]; either choice at a tie has equal error.
            i = min(15, max(0, (1920*x + 16*m)//(2*m)))
            err += (1920*x - (2*i-15)*m)**2
        best = err if best is None else min(best, err)
    return F(best, (1920*denom)**2)


def control_errors(xs):
    xs = block(xs)
    m = max(map(abs, xs))
    zero_grid = sum(min((x-m*j/7)**2 for j in range(-7, 8)) for x in xs)
    return zero_grid, uniform_error(walsh(signed(xs)))


def qr_polynomial(b, q, r):
    """Accept only real 2-by-2 QR witnesses for the Gram polynomial."""
    def square(rows):
        if len(rows) != 2 or any(len(row) != 2 for row in rows):
            raise ValueError("expected a square of order two")
        return tuple(tuple(map(exact, row)) for row in rows)

    b, q, r = map(square, (b, q, r))
    gram = [[sum(q[t][i]*q[t][j] for t in range(2)) for j in range(2)] for i in range(2)]
    product = tuple(tuple(sum(q[i][t]*r[t][j] for t in range(2))
                          for j in range(2)) for i in range(2))
    if gram != [[1, 0], [0, 1]]:
        raise ValueError("frame")
    if r[1][0] != 0:
        raise ValueError("triangle")
    if product != b:
        raise ValueError("reconstruction")
    det = b[0][0]*b[1][1] - b[0][1]*b[1][0]
    return (1, -sum(energy(row) for row in b), det**2)
