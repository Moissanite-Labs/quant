"""Exact rational guard calculations for paged KV serving.

The helpers in this module deliberately use exact rational arithmetic for
integer, fractional, and binary floating-point inputs.  Floating-point values
are interpreted as stored, rather than through decimal reconstruction or
denominator approximation.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Sequence


Scalar = int | Fraction | float

_FP4_LEVELS = (
    Fraction(0),
    Fraction(1, 2),
    Fraction(1),
    Fraction(3, 2),
    Fraction(2),
    Fraction(3),
    Fraction(4),
    Fraction(6),
)


def _q(x: Scalar) -> Fraction:
    """Coerce an exact scalar to a fraction, rejecting booleans and nonfinite values."""
    if isinstance(x, bool) or not isinstance(x, (int, Fraction, float)):
        raise TypeError("expected an int, Fraction, or finite float")
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError("floating-point input must be finite")
    return Fraction(x)


def _integer(x: int, name: str, lower: int | None = None) -> int:
    """Validate an integer argument and its optional inclusive lower bound."""
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"{name} must be an integer")
    if lower is not None and x < lower:
        raise ValueError(f"{name} must be at least {lower}")
    return x


@dataclass(frozen=True)
class PDProgressResult:
    """Progress check for a prefill/decode batch.

    ``can_progress`` is true exactly when every request fits independently in
    the page capacity.  ``required_pages`` is the maximum request size, or zero
    for an empty batch.  ``blocking_index`` is the first request whose size
    exceeds capacity; for a singleton it is therefore a minimal failing batch,
    without any claim that it must have the maximum size in a larger batch.
    """

    can_progress: bool
    required_pages: int
    blocking_index: int | None


def check_pd_progress(capacity_pages: int, request_pages: Sequence[int]) -> PDProgressResult:
    """Check whether all positive page requests fit a nonnegative page capacity."""
    capacity = _integer(capacity_pages, "capacity_pages", 0)
    required, blocker = 0, None
    for i, raw in enumerate(request_pages):
        w = _integer(raw, "request page count", 1)
        required = max(required, w)
        if w > capacity and blocker is None:
            blocker = i
    return PDProgressResult(blocker is None, required, blocker)


@dataclass(frozen=True)
class PDTBTResult:
    """Time-between-tokens boundary result.

    ``boundary`` is exactly ``1 - 1/gamma`` and a point wins only when
    ``theta < boundary``.  This is a panel boundary win only against the
    common mixed-FIFO slowdown gamma for TBT, not a general serving optimum.
    When coefficient paths are supplied, each path is
    ``(A, C, Y)`` for the envelope ``H(t) = A/t + C/(1-t) + Y``.  The active
    bracket is the minimum and maximum of ``C*t**2 - A*(1-t)**2`` over only
    those paths tied at the maximum envelope value.  ``split_optimal`` is true
    exactly when that interval contains zero; it is ``None`` when no paths were
    supplied, in which case no makespan or splitting claim is made.
    """

    boundary: Fraction
    wins: bool
    active_bracket: tuple[Fraction, Fraction] | None

    @property
    def split_optimal(self) -> bool | None:
        """Whether the tied active-path bracket contains zero, if paths exist."""
        if self.active_bracket is None:
            return None
        lo, hi = self.active_bracket
        return lo <= 0 <= hi


def pd_tbt_win_boundary(
    theta: Scalar,
    gamma: Scalar,
    *,
    paths: Sequence[tuple[Scalar, Scalar, Scalar]] | None = None,
) -> PDTBTResult:
    """Compute the strict TBT win boundary and optional tied-path bracket.

    Theta must lie strictly in ``(0, 1)`` and gamma must be positive.  If
    supplied, paths must be nonempty and all coefficients must be nonnegative.
    """
    t = _q(theta)
    g = _q(gamma)
    if not 0 < t < 1:
        raise ValueError("theta must lie strictly between 0 and 1")
    if g <= 0:
        raise ValueError("gamma must be positive")
    boundary = 1 - 1 / g
    wins = t < boundary
    bracket = None
    if paths is not None:
        top = None
        for row in paths:
            if len(row) != 3:
                raise ValueError("each path must be an (A, C, Y) triple")
            a, c, y = (_q(v) for v in row)
            if a < 0 or c < 0 or y < 0:
                raise ValueError("path coefficients must be nonnegative")
            h = a / t + c / (1 - t) + y
            v = c * t * t - a * (1 - t) * (1 - t)
            if top is None or h > top:
                top, bracket = h, (v, v)
            elif h == top and bracket is not None:
                bracket = (min(bracket[0], v), max(bracket[1], v))
        if top is None:
            raise ValueError("paths must be nonempty when supplied")
    return PDTBTResult(boundary, wins, bracket)


@dataclass(frozen=True)
class AdmissionPlan:
    """One exact admission plan.

    ``selected`` contains input indices in increasing input order, ``benefit``
    is the exact integer benefit sum, ``charged_pages`` is the cost used by the
    rounding proxy, and ``used_pages`` is always recomputed with true ceiling
    semantics.  ``overflow`` is ``max(0, used_pages-capacity)`` and
    ``utilization`` is exact, or zero when an empty plan meets zero capacity.
    """

    selected: tuple[int, ...]
    benefit: int
    charged_pages: int
    used_pages: int
    overflow: int
    utilization: Fraction


@dataclass(frozen=True)
class PagedKVAdmissionResult:
    """Admission plans under true-ceiling, nearest-half-up, and floor charging."""

    optimal: AdmissionPlan
    nearest: AdmissionPlan
    floor: AdmissionPlan


def _solve_admission(
    capacity: int,
    benefits: tuple[int, ...],
    costs: tuple[int, ...],
    raw: tuple[Fraction, ...],
) -> AdmissionPlan:
    states: dict[int, tuple[int, int]] = {0: (0, 0)}
    for index, cost in enumerate(costs):
        if benefits[index] == 0 or cost > capacity:
            continue
        bit = 1 << index
        for spend, (benefit, mask) in tuple(states.items()):
            new_spend = spend + cost
            if new_spend > capacity:
                continue
            candidate = (benefit + benefits[index], mask | bit)
            old = states.get(new_spend)
            if (
                old is None
                or candidate[0] > old[0]
                or (candidate[0] == old[0] and candidate[1] < old[1])
            ):
                states[new_spend] = candidate
    winning_spend = min(states, key=lambda used: (-states[used][0], used, states[used][1]))
    benefit, mask = states[winning_spend]
    selected = tuple(i for i in range(len(costs)) if mask & (1 << i))
    used = sum(math.ceil(raw[i]) for i in selected)
    overflow = max(0, used - capacity)
    utilization = Fraction(used, capacity) if capacity else Fraction(0)
    return AdmissionPlan(selected, benefit, winning_spend, used, overflow, utilization)


def dp_paged_kv_admission(
    capacity: int,
    requests: Sequence[tuple[int, Scalar]],
) -> PagedKVAdmissionResult:
    """Solve independent paged-KV admission exactly with a sparse integer DP.

    **Tuple contract:** each request is ``(integer benefit, unrounded demand in
    pages)``.  Benefit must be a nonnegative integer and demand must be
    positive.  Every demand is an independent reservation; demands are never
    summed before rounding.  The exact proxy charges ``ceil(raw)``, nearest
    charges ``max(1, floor(raw + 1/2))`` (half-up), and floor charges
    ``max(1, floor(raw))``.

    Each proxy independently runs the same zero-one integer dynamic program;
    no greedy approximation is used.  Benefit is maximized, ties first minimize
    charged pages, and remaining ties choose the smallest subset bit mask in
    input order.  The sparse state table is keyed by charged spend rather than
    allocated as a dense array of length capacity.
    """
    cap = _integer(capacity, "capacity", 0)
    rows = [tuple(row) for row in requests]
    benefits = []
    raw = []
    for row in rows:
        if len(row) != 2:
            raise ValueError("each request must be a (benefit, demand) pair")
        benefit, demand = row
        benefits.append(_integer(benefit, "benefit", 0))
        exact_demand = _q(demand)
        if exact_demand <= 0:
            raise ValueError("demand must be positive")
        raw.append(exact_demand)
    exact_benefits = tuple(benefits)
    exact_raw = tuple(raw)

    def solve_with(costs: tuple[int, ...]) -> AdmissionPlan:
        return _solve_admission(cap, exact_benefits, costs, exact_raw)

    cost_sets = {
        "optimal": tuple(math.ceil(v) for v in exact_raw),
        "nearest": tuple(max(1, math.floor(v + Fraction(1, 2))) for v in exact_raw),
        "floor": tuple(max(1, math.floor(v)) for v in exact_raw),
    }
    cache: dict[tuple[int, ...], AdmissionPlan] = {}
    plans = {}
    for name, costs in cost_sets.items():
        if costs not in cache:
            cache[costs] = solve_with(costs)
        plans[name] = cache[costs]
    return PagedKVAdmissionResult(plans["optimal"], plans["nearest"], plans["floor"])


@dataclass(frozen=True)
class LoopDropoutGuardResult:
    """Second-moment guard for a tied loop operator with dropout.

    Eigenvalues are residual eigenvalues ``z`` rather than eigenvalues of
    ``I + X``.  Dropout masks are independent inverted masks.  ``rho2`` is the
    maximum exact second-moment factor.  ``p_max`` is the exact upper threshold
    when all real parts are negative, preserving a zero or negative threshold
    so an empty admissible range is explicit; it is ``None`` when any real part
    is nonnegative.  ``stable`` uses the strict inequality ``rho2 < 1``.
    """

    rho2: Fraction
    p_max: Fraction | None
    stable: bool


def loop_dropout_second_moment_guard(
    eigenvalues: Sequence[complex | Scalar],
    dropout_p: Scalar,
) -> LoopDropoutGuardResult:
    """Evaluate the exact dropout second-moment spectral guard.

    The sequence must be nonempty.  Complex inputs coerce their real and
    imaginary parts independently; scalar inputs never pass through a complex
    representation.  The dropout probability must satisfy ``0 <= p < 1``.
    """
    p = _q(dropout_p)
    if not 0 <= p < 1:
        raise ValueError("dropout probability must satisfy 0 <= p < 1")
    rho2 = None
    p_max = Fraction(1)
    for z in eigenvalues:
        if isinstance(z, complex):
            x = _q(z.real)
            y = _q(z.imag)
        else:
            x = _q(z)
            y = Fraction(0)
        n = x * x + y * y
        factor = 1 + 2 * x + n / (1 - p)
        rho2 = factor if rho2 is None else max(rho2, factor)
        if x >= 0:
            p_max = None
        elif p_max is not None:
            p_max = min(p_max, 1 - n / (-2 * x))
    if rho2 is None:
        raise ValueError("eigenvalues must be nonempty")
    return LoopDropoutGuardResult(rho2, p_max, rho2 < 1)


def damped_dropout_scale_clamp_exact(p: Fraction, eta: Fraction) -> Fraction:
    """Return the exact damped-dropout scale clamp.

    The proof domain is ``0 <= p < 1`` and strictly ``0 < eta < 1``.  It
    explicitly requires ``||I+X||_2 <= 1-eta`` and targets an executed norm of
    at most ``1-eta/2``.  The result is
    ``min(1/(1-p), (2-eta/2)/(2-eta))``.  This is a conditional norm margin,
    not an unconditional variance claim.
    """
    pp = _q(p)
    ee = _q(eta)
    if not 0 <= pp < 1:
        raise ValueError("p must satisfy 0 <= p < 1")
    if not 0 < ee < 1:
        raise ValueError("eta must satisfy 0 < eta < 1")
    return min(1 / (1 - pp), (2 - ee / 2) / (2 - ee))


def damped_dropout_scale_clamp(dropout_p: Scalar, eta: Scalar) -> Fraction | float:
    """Evaluate the scale clamp, rounding any floating-point result toward zero.

    Integer and fractional inputs produce an exact Fraction.  If either input is
    a float, the exact result is converted once to float and stepped toward zero
    whenever that conversion lies above the sharp ceiling, so the returned float
    never breaches it.
    """
    exact = damped_dropout_scale_clamp_exact(_q(dropout_p), _q(eta))
    if not isinstance(dropout_p, float) and not isinstance(eta, float):
        return exact
    rounded = float(exact)
    return math.nextafter(rounded, 0.0) if Fraction(rounded) > exact else rounded


def _positive_scale(scale: Scalar) -> Fraction:
    value = _q(scale)
    if value <= 0:
        raise ValueError("scale must be positive")
    return value


def _uniform_quantize(x: Scalar, bits: int, scale: Scalar = 1) -> Fraction:
    xv = _q(x)
    unit = _positive_scale(scale)
    m = (1 << (bits - 1)) - 1
    code = min(m, round(abs(xv) / unit))
    magnitude = code * unit
    return -magnitude if xv < 0 else magnitude


def quantize_int2(x: Scalar, scale: Scalar = 1) -> Fraction:
    """Symmetric two-bit uniform quantization with ties-to-even and endpoint saturation."""
    return _uniform_quantize(x, 2, scale)


def quantize_int3(x: Scalar, scale: Scalar = 1) -> Fraction:
    """Symmetric three-bit uniform quantization with ties-to-even and endpoint saturation."""
    return _uniform_quantize(x, 3, scale)


def quantize_int4(x: Scalar, scale: Scalar = 1) -> Fraction:
    """Symmetric four-bit uniform quantization with ties-to-even and endpoint saturation."""
    return _uniform_quantize(x, 4, scale)


def quantize_fp4_e2m1(x: Scalar, scale: Scalar = 1) -> Fraction:
    """Quantize to signed E2M1 magnitudes using a positive common unit step.

    The scale is a unit step, not a peak.  Magnitude levels are
    ``(0, 1/2, 1, 3/2, 2, 3, 4, 6)`` after normalization, and the signed
    dequantized result is scaled back by ``scale``.
    """
    xv = _q(x)
    unit = _positive_scale(scale)
    mag = abs(xv) / unit
    index = min(range(8), key=lambda i: (abs(mag - _FP4_LEVELS[i]), i % 2))
    value = _FP4_LEVELS[index] * unit
    return -value if xv < 0 else value


@dataclass(frozen=True)
class RotatedPSDResult:
    """Exact source and stored entries for a rotated symmetric two-by-two matrix.

    ``source`` is ``(a, b, d)`` before quantization and ``stored`` is the triple
    after applying the supplied quantizer exactly once per entry.  The
    determinant and definiteness predicates refer to the stored matrix.  No
    positive-definiteness assumption is made about the original matrix.
    """

    source: tuple[Fraction, Fraction, Fraction]
    stored: tuple[Fraction, Fraction, Fraction]
    determinant: Fraction
    is_pd: bool
    is_psd: bool

    @property
    def non_pd(self) -> bool:
        """Whether the stored matrix is not positive definite."""
        return not self.is_pd


def rotated_2x2_psd_cliff_check(
    a: Scalar,
    b: Scalar,
    d: Scalar,
    quantizer: Callable[[Fraction], Scalar],
) -> RotatedPSDResult:
    """Quantize the three independent entries of a symmetric matrix exactly once.

    Inputs and quantizer outputs are coerced as exact scalars.  The matrix is
    positive definite exactly when ``qa > 0``, ``qd > 0``, and the determinant
    are positive; positive semidefinite uses the corresponding non-strict signs.
    """
    source = (_q(a), _q(b), _q(d))
    stored = tuple(_q(quantizer(v)) for v in source)
    qa, qb, qd = stored
    det = qa * qd - qb * qb
    return RotatedPSDResult(
        source,
        stored,
        det,
        qa > 0 and qd > 0 and det > 0,
        qa >= 0 and qd >= 0 and det >= 0,
    )


def int2_rotation_witness(tangent: Scalar) -> RotatedPSDResult:
    """Construct the exact rational INT2 rotation witness at tangent ``t``.

    The domain is ``0 <= t <= 3/5``.  With ``den = 16*(1+t*t)``, the source
    entries are ``a=(16+t*t)/den``, ``b=15*t/den``, and
    ``d=(1+16*t*t)/den``; all are quantized with the common scale ``a``.
    Thus ``D/A < 1/2``.  Also ``2B > A`` exactly when
    ``t*t - 30*t + 16 < 0``; the small root is ``15 - sqrt(209)``.  At the
    quantizer midpoint, ties-to-even yields zero.  This is a local witness, not a
    global claim or a claim of positive definiteness at aligned storage.
    """
    t = _q(tangent)
    if not 0 <= t <= Fraction(3, 5):
        raise ValueError("tangent must satisfy 0 <= t <= 3/5")
    den = 16 * (1 + t * t)
    a = (16 + t * t) / den
    b = 15 * t / den
    d = (1 + 16 * t * t) / den
    return rotated_2x2_psd_cliff_check(a, b, d, lambda v: quantize_int2(v, scale=a))


def aligned_carry_bit_width(b: int, f: int, g: int) -> int:
    """Return ``b+f+g`` for nonnegative alignment parameters with ``b >= 1``."""
    bb = _integer(b, "b", 1)
    ff = _integer(f, "f", 0)
    gg = _integer(g, "g", 0)
    return bb + ff + gg


@dataclass(frozen=True)
class CarryWinnerResult:
    """Winner comparison for aligned shifted unsigned code rows.

    ``exact`` winners use unmasked integer scores, ``safe`` winners use storage
    masked to ``width``, and ``naive`` winners use storage masked to ``b+f``.
    Winner tuples include every tied index.  The guarantee concerns comparison
    after storage at the computed width, not preservation during encoding.
    """

    width: int
    carry_bits: int
    exact: tuple[int, ...]
    safe: tuple[int, ...]
    naive: tuple[int, ...]

    @property
    def preserved(self) -> bool:
        """Whether width-masked storage preserves all exact winners."""
        return self.safe == self.exact

    @property
    def naive_preserved(self) -> bool:
        """Whether naive-width storage preserves all exact winners."""
        return self.naive == self.exact


def verify_carry_winner_invariance(
    codes: Sequence[Sequence[int]],
    shifts: Sequence[int],
    b: int,
) -> CarryWinnerResult:
    """Verify winner invariance at the exact aligned carry width.

    Rows must form a nonempty rectangle.  The common per-column shifts must be
    nonempty, nonnegative, and already aligned (minimum zero).  Every code must
    be an unsigned integer in ``[0, 2**b)``.  The carry width is derived from
    the maximal possible score; arbitrary externally supplied carry widths are
    not supported by this verifier.
    """
    width_bits = _integer(b, "b", 1)
    rows = [tuple(row) for row in codes]
    if not rows or not rows[0]:
        raise ValueError("codes must contain nonempty rows")
    row_len = len(rows[0])
    if any(len(row) != row_len for row in rows):
        raise ValueError("code rows must be rectangular")
    shift_values = tuple(_integer(s, "shift", 0) for s in shifts)
    if not shift_values:
        raise ValueError("shifts must be nonempty")
    if len(shift_values) != row_len:
        raise ValueError("shifts must match the common row length")
    if min(shift_values) != 0:
        raise ValueError("shifts must already be aligned with minimum zero")
    limit = 1 << width_bits
    for row in rows:
        for v in row:
            value = _integer(v, "code", 0)
            if value >= limit:
                raise ValueError("codes must fit in b unsigned bits")
    f = max(shift_values)
    max_total = ((1 << width_bits) - 1) * sum(1 << d for d in shift_values)
    g = max_total.bit_length() - width_bits - f
    width = aligned_carry_bit_width(width_bits, f, g)
    scores = [sum(v << d for v, d in zip(row, shift_values)) for row in rows]

    def winners(mask_bits: int | None) -> tuple[int, ...]:
        if mask_bits is None:
            stored = scores
        else:
            modulus = 1 << mask_bits
            stored = [score % modulus for score in scores]
        top = max(stored)
        return tuple(i for i, score in enumerate(stored) if score == top)

    exact = winners(None)
    safe = winners(width)
    naive = winners(width_bits + f)
    return CarryWinnerResult(width, g, exact, safe, naive)


def self_test() -> int:
    """Run deterministic exact checks and return the number of executed predicates."""
    count = 0

    def check(condition: bool) -> None:
        nonlocal count
        count += 1
        if not condition:
            raise RuntimeError(f"self-test predicate {count} failed")

    progress = check_pd_progress(2, [2, 2])
    check(progress.can_progress)
    check(progress.required_pages == 2 and progress.blocking_index is None)
    blocked = check_pd_progress(1, [2])
    check(not blocked.can_progress and blocked.blocking_index == 0)

    boundary = pd_tbt_win_boundary(Fraction(2, 3), 3)
    check(boundary.boundary == Fraction(2, 3) and not boundary.wins)
    split = pd_tbt_win_boundary(
        Fraction(1, 2),
        3,
        paths=[(1, 3, 0), (3, 1, 0), (4, 0, 0)],
    )
    check(split.active_bracket == (Fraction(-1), Fraction(1, 2)))
    check(split.split_optimal is True)

    admission = dp_paged_kv_admission(3, [(1, Fraction(17, 16)), (1, Fraction(17, 16))])
    check(admission.optimal.selected == (0,) and admission.optimal.used_pages == 2)
    check(admission.nearest.selected == (0, 1) and admission.nearest.used_pages == 4)
    check(admission.floor.selected == (0, 1) and admission.floor.overflow == 1)

    loop1 = loop_dropout_second_moment_guard([Fraction(-3, 2)], Fraction(1, 4))
    check(loop1.rho2 == 1 and loop1.p_max == Fraction(1, 4) and not loop1.stable)
    loop2 = loop_dropout_second_moment_guard([Fraction(-3, 2)], Fraction(1, 2))
    check(loop2.rho2 == Fraction(5, 2))
    loop3 = loop_dropout_second_moment_guard([0], Fraction(1, 4))
    check(loop3.p_max is None and not loop3.stable)
    check(damped_dropout_scale_clamp_exact(Fraction(1, 2), Fraction(1, 2)) == Fraction(7, 6))

    witness_midpoint = int2_rotation_witness(Fraction(1, 2))
    check(witness_midpoint.determinant == 0)
    witness = int2_rotation_witness(Fraction(3, 5))
    scale = Fraction(409, 544)
    check(witness.source == (scale, Fraction(225, 544), Fraction(169, 544)))
    check(witness.stored == (scale, scale, Fraction(0)))
    check(witness.determinant == -scale * scale)

    fp4 = rotated_2x2_psd_cliff_check(
        Fraction(112, 26),
        Fraction(66, 26),
        Fraction(57, 26),
        quantize_fp4_e2m1,
    )
    check(fp4.stored == (Fraction(4), Fraction(3), Fraction(2)))
    check(fp4.determinant == -1)

    carry = verify_carry_winner_invariance(((3, 1), (2, 2), (3, 0)), (0, 0), 2)
    check(carry.width == 3 and carry.carry_bits == 1)
    check(carry.exact == (0, 1) and carry.safe == (0, 1) and carry.naive == (2,))
    check(carry.preserved and not carry.naive_preserved)
    return count


if __name__ == "__main__":
    print(f"kv_serving_guards self-test PASS predicates={self_test()}")
