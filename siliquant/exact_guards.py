"""Exact rational guards for quantised linear algebra certificates.

Every computation is exact over ``fractions.Fraction`` and each public
certificate covers only the narrow object stated in its docstring. This
module is strictly opt-in: importing :mod:`siliquant` never imports it.
"""

from __future__ import annotations

from fractions import Fraction
import math
from types import MappingProxyType
from typing import NamedTuple, Sequence, TypeVar

Scalar = int | Fraction | float

T = TypeVar("T")

__all__ = [
    "Allocation",
    "FORMATS",
    "FormatProfile",
    "Scalar",
    "ShiftBoundary",
    "WilkinsonCliff",
    "aligned_accumulator_width",
    "allocate_mixed_precision_dp",
    "block_anisotropic_beats_isotropic",
    "format_profile",
    "grid_level",
    "grid_quantise",
    "logit_margin_uncertainty_box",
    "margin_sign_safe",
    "optimal_pcwsc_damping",
    "pcwsc_excess_risk",
    "snf_input_precision_bits",
    "wilkinson_cliff",
    "wilkinson_psd_guard",
    "woodbury_tikhonov_bound",
]


def _scalar(value: Scalar, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction, float)):
        raise TypeError(f"{name} must be an int, Fraction or float, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _sequence(value: Sequence[T], name: str) -> list[T]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence, got {type(value).__name__}")
    return list(value)


def _positive(value: Scalar, name: str) -> Fraction:
    out = _scalar(value, name)
    if out <= 0:
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def _nonnegative(value: Scalar, name: str) -> Fraction:
    out = _scalar(value, name)
    if out < 0:
        raise ValueError(f"{name} must be nonnegative, got {out}")
    return out


def optimal_pcwsc_damping(a_max: Scalar, bits: int, scale_s: Scalar) -> Fraction:
    """Optimal ridge for isotropic replay noise.

    Minimise expected prediction loss for isotropic replay noise. For signal
    second moment ``s I`` and uncorrelated observation noise of variance
    ``A^2 / (3 * 4^bits)``, the optimal ridge is the noise variance divided
    by ``s``. A nonzero Gram matrix makes it unique. This is not an optimum
    for independent weight rounding or clipped replay.
    """
    a = _positive(a_max, "a_max")
    b = _integer(bits, "bits")
    if b < 0:
        raise ValueError(f"bits must be nonnegative, got {b}")
    s = _positive(scale_s, "scale_s")
    return a * a / (3 * 4 ** b * s)


def pcwsc_excess_risk(eigs: Sequence[Scalar], a: Scalar, a_star: Scalar, scale_s: Scalar) -> Fraction:
    """Exact excess risk ``R(a) - R(a_star)`` in the replay-noise model.

    Under the model of :func:`optimal_pcwsc_damping`, sums
    ``s x^2 (a - a_star)^2 / ((x + a)^2 (x + a_star))`` over the nonzero
    eigenvalues ``x``. Null modes vanish identically using the range
    inverse, including at ``a = 0``; when the Hessian is zero all dampings
    tie. The certificate assumes the diagonalisable quadratic model and
    breaks for non-normal operators.
    """
    xs = [_scalar(v, "eigs entry") for v in _sequence(eigs, "eigs")]
    for v in xs:
        if v < 0:
            raise ValueError(f"eigs entries must be nonnegative, got {v}")
    aa = _nonnegative(a, "a")
    star = _positive(a_star, "a_star")
    s = _positive(scale_s, "scale_s")
    total = Fraction(0)
    diff = aa - star
    for x in xs:
        if x:
            total += s * x * x * diff * diff / ((x + aa) ** 2 * (x + star))
    return total


def block_anisotropic_beats_isotropic(
    l_min: Scalar, u_max: Scalar, m_min: Scalar, L_max: Scalar, t: Scalar
) -> bool:
    """Return whether ``H + D`` has smaller condition number than ``H + tI``.

    ``(l_min, u_max)`` are the extremal curvatures of ``H + D`` and
    ``(m_min, L_max)`` those of ``H``; the strict comparison is
    ``u_max (m_min + t) < l_min (L_max + t)``. Equality is a tie for a
    positive-definite candidate; a singular candidate cannot win. A
    conditioning win need not reduce loss.
    """
    ell = _nonnegative(l_min, "l_min")
    u = _nonnegative(u_max, "u_max")
    if ell > u:
        raise ValueError(f"l_min must not exceed u_max, got {ell} > {u}")
    m = _nonnegative(m_min, "m_min")
    big_l = _nonnegative(L_max, "L_max")
    if m > big_l:
        raise ValueError(f"m_min must not exceed L_max, got {m} > {big_l}")
    tt = _positive(t, "t")
    return u * (m + tt) < ell * (big_l + tt)


def woodbury_tikhonov_bound(a: Scalar, gamma: Scalar) -> Fraction:
    """Exact peak bound ``a (1 - gamma)^2 / 4`` on ``lambda (1 - F)^2``.

    Bound ``lambda (1 - F)^2`` for ``F = (lambda + gamma a) / (lambda + a)``
    with ``lambda >= 0``. The bound is attained at ``lambda = a``, and for
    all modes if ``gamma = 1``. It is a deterministic bound at fixed ``a``,
    not a choice of ``a``.
    """
    aa = _positive(a, "a")
    g = _scalar(gamma, "gamma")
    if g < 0 or g > 1:
        raise ValueError(f"gamma must lie in [0, 1], got {g}")
    return (1 - g) ** 2 * aa / 4


def logit_margin_uncertainty_box(
    x: Sequence[Scalar], delta_i: Sequence[Scalar], delta_j: Sequence[Scalar]
) -> Fraction:
    """Sharp radius of the winner-minus-rival logit at fixed input ``x``.

    Return the sharp radius for the winner-minus-rival logit at fixed input
    ``x``. ``delta_i`` and ``delta_j`` bound absolute errors in the
    corresponding weight rows. Independent coordinate endpoints attain the
    radius; correlations may make it conservative.
    """
    xs = [_scalar(v, "x entry") for v in _sequence(x, "x")]
    di = [_nonnegative(v, "delta_i entry") for v in _sequence(delta_i, "delta_i")]
    dj = [_nonnegative(v, "delta_j entry") for v in _sequence(delta_j, "delta_j")]
    if not (len(xs) == len(di) == len(dj)):
        raise ValueError(
            f"x, delta_i and delta_j must have matching lengths, got {len(xs)}, {len(di)}, {len(dj)}"
        )
    total = Fraction(0)
    for k in range(len(xs)):
        total += abs(xs[k]) * (di[k] + dj[k])
    return total


def margin_sign_safe(
    margin: Scalar, x: Sequence[Scalar], delta_i: Sequence[Scalar], delta_j: Sequence[Scalar]
) -> bool:
    """Certify a signed winner-minus-rival margin exceeds its sharp radius.

    ``margin`` is the reference winner logit minus the rival logit, signed,
    never an absolute value, and the certificate must hold for every rival.
    Strict inequality certifies robustness of the sign; equality merely
    admits a tie within the box and returns False.
    """
    m = _scalar(margin, "margin")
    return m > logit_margin_uncertainty_box(x, delta_i, delta_j)


def aligned_accumulator_width(mantissa_bits: int, exponents: Sequence[int]) -> int:
    """Exact unsigned width of an exponent-aligned fixed-point accumulator.

    With ``low`` the least exponent, certifies the width of the unsigned
    integer ``(2^b - 1) * sum 2^(e - low)``, the exact worst-case magnitude
    of the aligned sum of ``k`` unsigned ``b``-bit mantissas. Always
    ``b + f <= B <= b + f + ceil(log2 k)`` where ``f`` is the alignment span.
    Signed accumulation is out of scope: no sign bit is added and two's
    complement cancellation is not modelled.
    """
    b = _integer(mantissa_bits, "mantissa_bits")
    if b <= 0:
        raise ValueError(f"mantissa_bits must be positive, got {b}")
    exps = [_integer(v, "exponents entry") for v in _sequence(exponents, "exponents")]
    if not exps:
        raise ValueError("exponents must be nonempty")
    low = min(exps)
    total = ((1 << b) - 1) * sum(1 << (e - low) for e in exps)
    return total.bit_length()


def snf_input_precision_bits(diag_2vals: Sequence[int], target_bits: int) -> tuple[tuple[int, ...], int]:
    """Exact per-coordinate input precision for Smith normal form witnesses.

    For Smith diagonal 2-valuations ``f`` and target bits ``L``, returns the
    per-coordinate bits ``max(0, L - f)`` determined by the modular
    observation in Smith coordinates, paired with the guaranteed common bit
    count in the original coordinates for a full-column-rank lattice with
    observations consistent modulo ``2^L``. This is a coordinatewise
    precision accounting, not a range or forward error bound, and breaks
    when the lattice is rank deficient.
    """
    fs = [_integer(v, "diag_2vals entry") for v in _sequence(diag_2vals, "diag_2vals")]
    if not fs:
        raise ValueError("diag_2vals must be nonempty")
    for f in fs:
        if f < 0:
            raise ValueError(f"diag_2vals entries must be nonnegative, got {f}")
    big_l = _integer(target_bits, "target_bits")
    if big_l < 1:
        raise ValueError(f"target_bits must be at least 1, got {big_l}")
    vals = tuple(max(0, big_l - f) for f in fs)
    return vals, min(vals)


class Allocation(NamedTuple):
    """Result of :func:`allocate_mixed_precision_dp`.

    ``bits`` is the cost-minimal bit vector, ``cost`` the exact loss
    ``sum c_i / 4^b_i``, ``slack`` the unspent budget. Relaxing each menu
    to its interval gives ``1 <= F_d / F_c < ratio_upper``, where
    ``ratio_upper = 4^g`` for the largest adjacent gap ``g``. Rounding each
    continuous optimum coordinate down preserves feasibility. If there are
    no gaps both costs coincide and ``ratio_upper`` is 1.
    """

    bits: tuple[int, ...]
    cost: Fraction
    slack: int
    ratio_upper: int


def _normalise_menu(menu: Sequence[int], name: str) -> tuple[int, ...]:
    levels = sorted({_integer(v, f"{name} entry") for v in _sequence(menu, name)})
    if not levels:
        raise ValueError(f"{name} must be nonempty")
    for v in levels:
        if v < 0:
            raise ValueError(f"{name} entries must be nonnegative, got {v}")
    return tuple(levels)


def allocate_mixed_precision_dp(
    weights: Sequence[int],
    sensitivities: Sequence[Scalar],
    budget: int,
    bit_menu: Sequence[int] | Sequence[Sequence[int]],
) -> Allocation:
    """Exact minimum-loss bit allocation under an exact integer budget.

    Certifies the global minimum of ``sum c_i 4^-b_i`` subject to
    ``sum w_i b_i <= budget`` with positive weights and positive
    sensitivities, by sparse exact dynamic programming over spend-encoded
    states using mixed-radix encoded path ranks rather than one vector per
    state. ``bit_menu`` is either one shared sequence of levels applied to
    every coordinate or one sequence of levels per coordinate; each menu is
    normalised to sorted unique nonnegative levels, which need not be
    contiguous. Ties are deterministic: minimum cost, then greater exact
    spend, then the lexicographically least bit vector. Infeasible budgets
    raise ValueError. The certificate is only as good as the separable
    ``4^-b`` loss model and breaks for coupled reconstruction error.
    """
    ws = [_integer(v, "weights entry") for v in _sequence(weights, "weights")]
    if not ws:
        raise ValueError("weights must be nonempty")
    for v in ws:
        if v <= 0:
            raise ValueError(f"weights entries must be positive, got {v}")
    cs = [_positive(v, "sensitivities entry") for v in _sequence(sensitivities, "sensitivities")]
    if len(cs) != len(ws):
        raise ValueError(f"weights and sensitivities must match in length, got {len(ws)} and {len(cs)}")
    bud = _integer(budget, "budget")
    if bud < 0:
        raise ValueError(f"budget must be nonnegative, got {bud}")
    raw_menu = _sequence(bit_menu, "bit_menu")
    if not raw_menu:
        raise ValueError("bit_menu must be nonempty")
    n = len(ws)
    if isinstance(raw_menu[0], Sequence) and not isinstance(raw_menu[0], (str, bytes)):
        if len(raw_menu) != n:
            raise ValueError(f"per-coordinate bit_menu must have one menu per coordinate, got {len(raw_menu)} for {n}")
        menus = [_normalise_menu(m, f"bit_menu[{k}]") for k, m in enumerate(raw_menu)]
    else:
        shared = _normalise_menu(raw_menu, "bit_menu")
        menus = [shared] * n

    min_price = [ws[i] * menus[i][0] for i in range(n)]
    suffix_min = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_min[i] = suffix_min[i + 1] + min_price[i]
    if suffix_min[0] > bud:
        raise ValueError(f"budget {bud} infeasible: minimum spend {suffix_min[0]}")

    option_costs = [[(ws[i] * b, cs[i] / 4 ** b) for b in menus[i]] for i in range(n)]

    states: dict[int, tuple[Fraction, int]] = {0: (Fraction(0), 0)}
    for i in range(n):
        remaining_minimum = suffix_min[i + 1]
        radix = len(menus[i])
        nxt: dict[int, tuple[Fraction, int]] = {}
        for idx, (price, loss) in enumerate(option_costs[i]):
            for used, (prev, code) in states.items():
                spend = used + price
                if spend + remaining_minimum <= bud:
                    cand = (prev + loss, code * radix + idx)
                    if spend not in nxt or cand < nxt[spend]:
                        nxt[spend] = cand
        states = nxt
        if not states:
            raise ValueError(f"budget {bud} infeasible")

    cost, neg_used, code = min((v, -used, k) for used, (v, k) in states.items())
    used = -neg_used
    bits = [0] * n
    for i in range(n - 1, -1, -1):
        code, idx = divmod(code, len(menus[i]))
        bits[i] = menus[i][idx]
    gap = max((hi - lo for menu in menus for lo, hi in zip(menu, menu[1:])), default=0)
    return Allocation(tuple(bits), cost, bud - used, 4 ** gap)


class FormatProfile(NamedTuple):
    """Immutable quantiser format profile.

    ``p`` is the significand precision (0 for uniform integer formats),
    ``emin`` the least normal exponent, ``last`` the final finite rank of
    the nonnegative half-grid.
    """

    p: int
    emin: int
    last: int


def _binary_profile(p: int, emin: int, emax: int, reserved_high: int) -> FormatProfile:
    last = ((emax - emin + 2) << (p - 1)) - 1 - reserved_high
    return FormatProfile(p=p, emin=emin, last=last)


def _int_profile(bits: int) -> FormatProfile:
    return FormatProfile(p=0, emin=0, last=(1 << (bits - 1)) - 1)


#: Immutable format profile table keyed symbolically by format name; the
#: profiles cover the finite nonnegative ranks of symmetric nearest-even
#: saturated finite storage with gradual underflow. They model storage only,
#: never arithmetic rounding or NaN propagation.
FORMATS = MappingProxyType({
    "FP4_E2M1": _binary_profile(2, 0, 2, 0),
    "FP8_E5M2": _binary_profile(3, -14, 15, 0),
    "FP8_E4M3": _binary_profile(4, -6, 8, 1),
    "BF16": _binary_profile(8, -126, 127, 0),
    "FP16": _binary_profile(11, -14, 15, 0),
    "FP32": _binary_profile(24, -126, 127, 0),
    "FP64": _binary_profile(53, -1022, 1023, 0),
    "INT2": _int_profile(2),
    "INT3": _int_profile(3),
    "INT4": _int_profile(4),
})


def format_profile(format_name: str) -> FormatProfile:
    """Return the immutable profile for ``format_name``; unknown names raise ValueError."""
    if not isinstance(format_name, str):
        raise TypeError(f"format_name must be a str, got {type(format_name).__name__}")
    try:
        return FORMATS[format_name]
    except KeyError:
        raise ValueError(f"unknown format name {format_name!r}") from None


def _level_unit(rank: int, fmt: FormatProfile) -> Fraction:
    """Exact nonnegative grid value of ``rank`` in units of ``scale``."""
    if rank < 0 or rank > fmt.last:
        raise ValueError(f"rank {rank} outside [0, {fmt.last}]")
    if fmt.p == 0:
        return Fraction(rank)
    m = 1 << (fmt.p - 1)
    block, tail = divmod(rank, m)
    significand = tail + (m if block else 0)
    exponent = fmt.emin + max(0, block - 1) - fmt.p + 1
    return significand * Fraction(2) ** exponent


def grid_level(format_name: str, rank: int, *, scale: Scalar = 1) -> Fraction:
    """Exact stored nonnegative magnitude of ``rank`` in the named format.

    Certifies the storage grid value only: symmetric nearest-even saturated
    finite storage with gradual underflow. It is not an arithmetic rounding
    model and NaN propagation is out of scope.
    """
    fmt = format_profile(format_name)
    r = _integer(rank, "rank")
    sc = _positive(scale, "scale")
    return sc * _level_unit(r, fmt)


def _floor_rank_pos(z: Fraction, fmt: FormatProfile) -> int:
    """Greatest rank whose unit value does not exceed positive ``z``."""
    if fmt.p == 0:
        return min(fmt.last, int(z))
    e = z.numerator.bit_length() - z.denominator.bit_length()
    if z < Fraction(2) ** e:
        e -= 1
    e = max(fmt.emin, e)
    m = 1 << (fmt.p - 1)
    step = Fraction(2) ** (e - fmt.p + 1)
    return min(fmt.last, int(z // step) + (e - fmt.emin) * m)


def _quantise_pos(z: Fraction, fmt: FormatProfile, right: bool) -> int:
    """Nearest rank for nonnegative ``z`` in units of scale.

    Ties at the exact midpoint of adjacent ranks go to the even rank in the
    ordinary mode; the ``right`` mode is internal and applies only to
    nonnegative diagonal shifts taken as right limits, where ties resolve
    upward. Saturation clamps to the final finite rank rather than
    overflowing.
    """
    if z <= 0:
        return 0
    floor_rank = _floor_rank_pos(z, fmt)
    if floor_rank >= fmt.last:
        return fmt.last
    low = _level_unit(floor_rank, fmt)
    high = _level_unit(floor_rank + 1, fmt)
    midpoint = (low + high) / 2
    if z < midpoint:
        return floor_rank
    if z > midpoint:
        return floor_rank + 1
    if right:
        return floor_rank + 1
    return floor_rank if floor_rank % 2 == 0 else floor_rank + 1


def grid_quantise(format_name: str, value: Scalar, *, scale: Scalar = 1) -> Fraction:
    """Exact nearest stored value of ``value`` in the named format.

    Symmetric nearest-even storage: negative inputs use odd symmetry with
    ordinary tie parity. Certifies the stored representation, never any
    arithmetic performed in the format.
    """
    fmt = format_profile(format_name)
    v = _scalar(value, "value")
    sc = _positive(scale, "scale")
    z = v / sc
    rank = _quantise_pos(abs(z), fmt, False)
    magnitude = sc * _level_unit(rank, fmt)
    return magnitude if z >= 0 else -magnitude


class WilkinsonCliff(NamedTuple):
    """Exact rounding cliff data for the equal-diagonal Wilkinson family.

    ``d_star`` is half the gap from ``centre`` to its predecessor level,
    ``kappa_star`` the ratio ``centre / d_star``, and
    ``collapse_at_equality`` whether the rank loss persists at exactly
    ``d == d_star`` under nearest-even storage.
    """

    d_star: Fraction
    kappa_star: Fraction
    collapse_at_equality: bool


def wilkinson_cliff(format_name: str, centre: Scalar, *, scale: Scalar = 1) -> WilkinsonCliff:
    """Exact rounding cliff for the equal-diagonal Wilkinson family.

    For ``H_d = [[a + d, a - d], [a - d, a + d]]`` with ``0 < d <= a`` and a
    positive ``centre`` exactly representable in the format, certifies the
    critical damping ``d_star``: rank is lost if ``d < d_star`` or at a tie
    on an even centre rank, and the stored block is then positive
    semidefinite, not indefinite. This is a storage certificate for the
    equal-diagonal family, not a general matrix spectral error bound.
    """
    fmt = format_profile(format_name)
    sc = _positive(scale, "scale")
    c = _positive(centre, "centre")
    z = c / sc
    floor_rank = _floor_rank_pos(z, fmt)
    if floor_rank == 0 or sc * _level_unit(floor_rank, fmt) != c:
        raise ValueError(f"centre {c} is not exactly representable in the format grid")
    predecessor = sc * _level_unit(floor_rank - 1, fmt)
    d_star = (c - predecessor) / 2
    return WilkinsonCliff(d_star=d_star, kappa_star=c / d_star, collapse_at_equality=floor_rank % 2 == 0)


def _strictly_pd(matrix: list[list[Fraction]]) -> bool:
    """Exact strict positive-definiteness test by fraction Schur pivots.

    Takes ownership of ``matrix`` and destroys it in place; callers must
    pass a fresh copy.
    """
    n = len(matrix)
    a = matrix
    for k in range(n):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, n):
            factor = a[i][k]
            if factor:
                ratio = factor / pivot
                for j in range(k + 1, n):
                    a[i][j] -= ratio * a[k][j]
    return True


class ShiftBoundary(NamedTuple):
    """Exact diagonal-shift boundary for strict positive-definiteness.

    ``infimum`` is the least right-limit shift certifying strict PD of the
    stored matrix, or None when even saturation cannot certify it;
    ``attained`` states whether ordinary nearest-even storage at exactly the
    infimum is already safe (an open boundary otherwise).
    """

    infimum: Fraction | None
    attained: bool

    def least_tick(self, tick: Scalar) -> Fraction | None:
        """Least multiple of positive ``tick`` that certifies strict PD.

        Returns None when the boundary is saturated; for an open boundary
        the strict multiple above the infimum is returned.
        """
        q = _positive(tick, "tick")
        if self.infimum is None:
            return None
        k, r = divmod(self.infimum, q)
        return (k + int(bool(r) or not self.attained)) * q


def wilkinson_psd_guard(
    matrix: Sequence[Sequence[Scalar]], format_name: str, *, scale: Scalar = 1, epsilon: Scalar = 0
) -> ShiftBoundary:
    """Exact diagonal-shift boundary for strict PD of the stored matrix.

    Certifies the predicate ``Q(H + sI) - epsilon I`` is strictly
    positive-definite, where ``Q`` is symmetric nearest-even saturated
    finite storage with gradual underflow applied entrywise, off-diagonals
    fixed once at their ordinary rounding, diagonal ties on the right limit
    resolved upward. Returns a boundary for a nonempty matrix with
    nonnegative diagonal, not necessarily the least real shift. It is a
    storage certificate for symmetric input, never an arithmetic or NaN
    model, makes no assumption that a minimum shift is attained, and
    guarantees nothing about the inertia of the original unquantised
    matrix.
    """
    fmt = format_profile(format_name)
    sc = _positive(scale, "scale")
    eps = _nonnegative(epsilon, "epsilon")
    rows = _sequence(matrix, "matrix")
    if not rows:
        raise ValueError("matrix must be nonempty")
    n = len(rows)
    h: list[list[Fraction]] = []
    for row in rows:
        cells = [_scalar(v, "matrix entry") for v in _sequence(row, "matrix row")]
        if len(cells) != n:
            raise ValueError(f"matrix must be square, got row of length {len(cells)} for n={n}")
        h.append(cells)
    for i in range(n):
        if h[i][i] < 0:
            raise ValueError(f"diagonal entries must be nonnegative, got {h[i][i]}")
        for j in range(i + 1, n):
            if h[i][j] != h[j][i]:
                raise ValueError(f"matrix must be symmetric, entries ({i},{j}) and ({j},{i}) differ")

    offdiag = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            q = grid_quantise(format_name, h[i][j], scale=scale)
            offdiag[i][j] = q
            offdiag[j][i] = q

    def stored(t: Fraction, right: bool) -> list[list[Fraction]]:
        out = [row[:] for row in offdiag]
        for j in range(n):
            z = (h[j][j] + t) / sc
            rank = _quantise_pos(z, fmt, right)
            out[j][j] = sc * _level_unit(rank, fmt) - eps
        return out

    def safe(t: Fraction, right: bool) -> bool:
        return _strictly_pd(stored(t, right))

    if safe(Fraction(0), False):
        return ShiftBoundary(infimum=Fraction(0), attained=True)

    last = fmt.last

    def event(rank: int, offset: Fraction) -> Fraction:
        midpoint = (_level_unit(rank - 1, fmt) + _level_unit(rank, fmt)) / 2
        return sc * midpoint - offset

    candidates: list[Fraction] = []
    distinct_diagonals = sorted({h[j][j] for j in range(n)})
    for offset in distinct_diagonals:
        lo, hi = 0, last + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            t = event(mid, offset)
            if t >= 0 and safe(t, True):
                hi = mid
            else:
                lo = mid
        if hi <= last:
            candidates.append(event(hi, offset))
    if not candidates:
        return ShiftBoundary(infimum=None, attained=False)
    infimum = min(candidates)
    return ShiftBoundary(infimum=infimum, attained=safe(infimum, False))
