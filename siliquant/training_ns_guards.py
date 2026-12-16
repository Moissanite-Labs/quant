# SPDX-License-Identifier: Apache-2.0
"""Exact checks for quantized descent, Newton–Schulz steps and AdamW writes.

Finite float inputs are interpreted as their stored binary values. Use Fraction
for decimal constants and for iterates where exact output matters.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt
from typing import Sequence

Number = int | Fraction | float
Matrix = Sequence[Sequence[Number]]
_QMatrix = tuple[tuple[Fraction, ...], ...]


def _q(value: Number) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction, float)):
        raise TypeError("expected an int, Fraction or finite float")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("non-finite input")
    return Fraction(value)


def _floor_log2(x: Fraction) -> int:
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    return exponent - (x < Fraction(2) ** exponent)


def _sqrt_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    """Collapse rational roots, otherwise enclose to 80 relative bits."""
    n, d = isqrt(x.numerator), isqrt(x.denominator)
    if n * n == x.numerator and d * d == x.denominator:
        return Fraction(n, d), Fraction(n, d)
    unit = Fraction(2) ** (_floor_log2(x) // 2 - 80)
    k = isqrt(x // (unit * unit))
    return k * unit, (k + 1) * unit


@dataclass(frozen=True)
class RTNSRBoundsResult:
    rtn_bias_ceiling: Fraction
    sr_mse_ceiling: Fraction
    crossover_ratio: Fraction
    crossover_h: Fraction = Fraction(1)


def rtn_vs_sr_bounds(h: Number, delta: Number) -> RTNSRBoundsResult:
    """Compare stationary SR MSE and squared RTN fixed-point bias ceilings.

    Their ratio crosses one at h=1. A particular start need not follow it.
    """
    h, delta = _q(h), _q(delta)
    if not 0 < h < 2 or delta <= 0:
        raise ValueError("require 0 < h < 2 and delta > 0")
    return RTNSRBoundsResult(delta / (2 * h), delta**2 / (4 * h * (2 - h)), h / (2 - h))


@dataclass(frozen=True)
class RTNSRWitness:
    """RTN limiting cycle and the stationary SR law in physical units."""

    rtn_cycle: tuple[Fraction, ...]
    sr_masses: tuple[tuple[Fraction, Fraction], ...]
    rtn_mse: Fraction
    sr_mse: Fraction


def rtn_vs_sr_witness(
    h: Number, w0: Number = 1, *, w_star: Number = Fraction(1, 4), delta: Number = 1
) -> RTNSRWitness:
    """Solve one grid cell exactly for 0 < h <= 3/2, starting at either end.

    In tick units SR proposes (1-h)j + hp. A move from 1 to -1 has
    probability q = h(1-p)-1 when positive. Then -1 proposes at most 1,
    so its stationary mass is q times the mass at 1. The stationary mean
    p determines both. Reflect for an overshoot from 0 to 2. Larger h
    can require more states. RTN uses even ties, including at h=2/3 for
    the default target and start.
    """
    h, w0, w_star, delta = map(_q, (h, w0, w_star, delta))
    if not 0 < h <= Fraction(3, 2) or delta <= 0:
        raise ValueError("the one-cell witness requires 0 < h <= 3/2 and delta > 0")
    if not 0 <= w_star <= delta or w0 not in (0, delta):
        raise ValueError("target must lie in [0, delta] and start at an endpoint")

    p = w_star / delta
    tick = int(w0 / delta)
    seen: list[int] = []
    while tick not in seen:
        seen.append(tick)
        tick = round((1 - h) * tick + h * p)
    cycle = tuple(j * delta for j in seen[seen.index(tick) :])
    rtn_mse = sum((w - w_star) ** 2 for w in cycle) / len(cycle)

    reflected = p > Fraction(1, 2)
    target = 1 - p if reflected else p
    q = max(Fraction(0), h * (1 - target) - 1)
    right = target / (1 - q)
    left = q * right
    law = ((-1, left), (0, 1 - left - right), (1, right))
    masses = tuple(sorted(((1 - j if reflected else j) * delta, mass) for j, mass in law if mass))
    sr_mse = sum(mass * (w - w_star) ** 2 for w, mass in masses)
    return RTNSRWitness(cycle, masses, rtn_mse, sr_mse)


@dataclass(frozen=True)
class QuadraticSurd:
    """The exact number (offset + sqrt(radicand)) / denominator."""

    offset: int
    radicand: int
    denominator: int

    def compare(self, x: Fraction) -> int:
        """Return the sign of x minus this root using integer comparisons."""
        diff = self.denominator * x.numerator - self.offset * x.denominator
        if diff < 0:
            return -1
        remainder = diff * diff - self.radicand * x.denominator**2
        return (remainder > 0) - (remainder < 0)


@dataclass(frozen=True)
class NSEscapeCert:
    """For f(s) = s P(s²), coefficients are in ascending powers of s²."""

    variant: str
    coefficients: tuple[Fraction, Fraction, Fraction]
    escape_sq: Fraction | QuadraticSurd
    zero_sq: Fraction | None
    cap: Fraction
    residual_budget: Fraction

    @property
    def f_at_one(self) -> Fraction:
        return sum(self.coefficients, Fraction(0))

    @property
    def escape_interval(self) -> tuple[Fraction, Fraction]:
        """Enclose the positive escape radius, with strict ends for irrational roots."""
        if isinstance(self.escape_sq, Fraction):
            return _sqrt_bounds(self.escape_sq)
        lo, hi = Fraction(126372, 100000), Fraction(126373, 100000)
        if not self.escape_sq.compare(lo**2) < 0 < self.escape_sq.compare(hi**2):
            raise ArithmeticError("escape root outside its isolating interval")
        return lo, hi

    def exceeds_escape(self, sigma_sq: Number) -> bool:
        """Strict magnitude test. Equality at the repeller is not a crossing."""
        y = _q(sigma_sq)
        if y < 0:
            raise ValueError("squared magnitude must be nonnegative")
        if isinstance(self.escape_sq, Fraction):
            return y > self.escape_sq
        return self.escape_sq.compare(y) > 0


# The cubic escapes at P(y) = -1. The quintics escape at the larger
# root of P(y) = 1. For Muon this means 4063 y² - 9550 y + 4889 = 0.
_CERTS = {
    cert.variant: cert
    for cert in (
        NSEscapeCert(
            "cubic",
            (Fraction(3, 2), Fraction(-1, 2), Fraction(0)),
            escape_sq=Fraction(5),
            zero_sq=Fraction(3),
            cap=Fraction(3, 2),
            residual_budget=Fraction(1, 2),
        ),
        NSEscapeCert(
            "muon_quintic",
            (Fraction(6889, 2000), Fraction(-191, 40), Fraction(4063, 2000)),
            escape_sq=QuadraticSurd(9550, 9550**2 - 4 * 4063 * 4889, 8126),
            zero_sq=None,
            cap=Fraction(5, 4),
            residual_budget=Fraction(1, 25),
        ),
        NSEscapeCert(
            "hermite_quintic",
            (Fraction(15, 8), Fraction(-5, 4), Fraction(3, 8)),
            escape_sq=Fraction(7, 3),
            zero_sq=None,
            cap=Fraction(5, 4),
            residual_budget=Fraction(1, 25),
        ),
        NSEscapeCert(
            "rational_variant",
            (Fraction(19, 10), Fraction(-13, 10), Fraction(2, 5)),
            escape_sq=Fraction(9, 4),
            zero_sq=None,
            cap=Fraction(5, 4),
            residual_budget=Fraction(1, 25),
        ),
    )
}


def newton_schulz_escape_cert(variant: str) -> NSEscapeCert:
    """Return a certificate for cubic, muon_quintic, hermite_quintic or rational_variant."""
    if variant not in _CERTS:
        raise ValueError(f"unknown Newton–Schulz variant {variant!r}")
    return _CERTS[variant]


def _round_binary(x: Fraction, fmt: str) -> Fraction:
    """Nearest even with gradual underflow and finite saturation."""
    if not x:
        return x
    precision, emin, limit = (4, -6, 448) if fmt == "fp8" else (2, 0, 6)
    step = Fraction(2) ** (max(emin, _floor_log2(abs(x))) - precision + 1)
    rounded = round(x / step) * step
    return max(Fraction(-limit), min(Fraction(limit), rounded))


def _scale(x: _QMatrix, factor: Fraction) -> _QMatrix:
    return tuple(tuple(t * factor for t in row) for row in x)


def _norm_bounds(x: _QMatrix) -> tuple[Fraction, Fraction]:
    """Use the 2x2 spectral norm identity, otherwise the Frobenius bound."""
    if len(x) == len(x[0]) == 2:
        (a, b), (c, d) = x
        plus = _sqrt_bounds((a + d) ** 2 + (b - c) ** 2)
        minus = _sqrt_bounds((a - d) ** 2 + (b + c) ** 2)
        return (plus[0] + minus[0]) / 2, (plus[1] + minus[1]) / 2
    return _sqrt_bounds(sum(t * t for row in x for t in row))


def _cap(x: _QMatrix, radius: Fraction) -> _QMatrix:
    size = _norm_bounds(x)[1]
    return _scale(x, radius / size) if size > radius else x


def _product(x: _QMatrix, y: _QMatrix) -> _QMatrix:
    columns = tuple(zip(*y))
    return tuple(
        tuple(sum((a * b for a, b in zip(row, col, strict=True)), Fraction(0)) for col in columns)
        for row in x
    )


def _apply(x: _QMatrix, gram: _QMatrix, cert: NSEscapeCert) -> _QMatrix:
    a, b, c = cert.coefficients
    gx = _product(gram, x)
    ggx = _product(gram, gx) if c else gx
    return tuple(
        tuple(a * u + b * v + c * w for u, v, w in zip(row, first, second))
        for row, first, second in zip(x, gx, ggx)
    )


def _step(x: _QMatrix, cert: NSEscapeCert, guard: bool, fmt: str | None) -> _QMatrix:
    if guard:
        x = _cap(x, cert.cap)
    if fmt is None:
        # P(XXᵀ)X = X P(XᵀX) only before rounding the Gram entries.
        transpose = tuple(zip(*x))
        if len(x) > len(transpose):
            return tuple(zip(*_apply(transpose, _product(transpose, x), cert)))
        return _apply(x, _product(x, transpose), cert)
    while True:
        gram = _product(x, tuple(zip(*x)))
        stored = tuple(tuple(_round_binary(t, fmt) for t in row) for row in gram)
        candidate = _apply(x, stored, cert)
        if not guard:
            return candidate
        reference = _apply(x, gram, cert)
        error_sq = sum(
            (u - v) ** 2 for row, ref in zip(candidate, reference) for u, v in zip(row, ref)
        )
        if error_sq <= cert.residual_budget**2:
            return candidate
        # As x shrinks the Gram eventually rounds to zero and the error vanishes.
        x = _scale(x, Fraction(1, 2))


def guarded_newton_schulz_step(
    X: Matrix, variant: str, per_step_cap: bool = True, *, gram_format: str | None = None
) -> tuple[tuple[Fraction | float, ...], ...]:
    """Apply P(XXᵀ)X once. Keep the guard enabled on every iteration.

    The cap uses a spectral norm enclosure for 2x2 matrices and a
    Frobenius norm enclosure otherwise. Its radius is 3/2 for the
    cubic and 5/4 for each quintic.

    With optional FP8 (E4M3) or FP4 (E2M1) Gram storage the guard also
    halves the capped input until the Frobenius error against the exact
    product fits the radius margin. Disabling it skips both checks.
    Only Gram entries are quantized. All arithmetic up to the return is
    rational. Any float input selects float output, rounded once per entry.
    For long runs float iterates avoid rapid growth of the denominators.
    The guard bounds growth and can increase orthogonality error.
    """
    cert = newton_schulz_escape_cert(variant)
    if not isinstance(per_step_cap, bool):
        raise TypeError("per_step_cap must be a bool")
    if gram_format is not None:
        if not isinstance(gram_format, str) or gram_format.lower() not in ("fp8", "fp4"):
            raise ValueError("gram_format must be None, FP8 or FP4")
        gram_format = gram_format.lower()
    rows = tuple(tuple(row) for row in X)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected a nonempty rectangular matrix")
    x = tuple(tuple(_q(t) for t in row) for row in rows)
    result = _step(x, cert, per_step_cap, gram_format)
    if any(isinstance(t, float) for row in rows for t in row):
        return tuple(tuple(float(t) for t in row) for row in result)
    return result


@dataclass(frozen=True)
class AdamWCliffResult:
    """One adaptive step with the same numerator and bias correction."""

    fmt: str
    v_hat: Fraction
    zero_threshold: Fraction
    underflow: bool
    below_log_range: bool
    gain_lower: Fraction
    gain_upper: Fraction

    @property
    def gain(self) -> Fraction | None:
        """Return the exact gain when rational, else use the two bounds."""
        return self.gain_lower if self.gain_lower == self.gain_upper else None


def _store_moment(v: Fraction, peak: Fraction, fmt: str) -> tuple[Fraction, Fraction]:
    """Return the stored value and inclusive upper endpoint of the zero cell."""
    ratio = v / peak
    if fmt in ("int4", "int8"):
        levels = 15 if fmt == "int4" else 255
        return peak * round(levels * ratio) / levels, peak / (2 * levels)
    if fmt == "fp8":
        return peak * _round_binary(256 * ratio, fmt) / 256, peak / 2**18
    if fmt != "log8":
        raise ValueError("expected INT4, INT8, FP8 or log8")
    if not ratio:
        return Fraction(0), Fraction(0)
    # Compare to the geometric midpoint without taking a logarithm.
    lower = Fraction(2) ** max(-254, _floor_log2(ratio))
    level = 2 * lower if ratio**2 > 2 * lower**2 else lower
    return peak * level, Fraction(0)


def adamw_denominator_cliff_audit(
    v: Number, peak_v: Number, eps: Number, fmt: str
) -> AdamWCliffResult:
    """Enclose (sqrt(v)+eps)/(sqrt(v_hat)+eps) for a single block write.

    Linear levels include both endpoints. FP8 scales the peak to 256.
    Log8 reserves zero and uses peak * 2**(-j) for j=0..254. Its gain
    lies between 2**(-1/4) and 2**(1/4) within the positive range.
    Below it the minimum level stays positive but the lower guarantee
    expires. Decoupled weight decay is outside this comparison.
    """
    v, peak_v, eps = map(_q, (v, peak_v, eps))
    if not 0 <= v <= peak_v or peak_v <= 0 or eps <= 0:
        raise ValueError("require 0 <= v <= peak_v with peak_v and eps positive")
    if not isinstance(fmt, str):
        raise TypeError("fmt must be a string")
    fmt = fmt.lower()
    stored, threshold = _store_moment(v, peak_v, fmt)
    if stored == v:
        lo = hi = Fraction(1)
    else:
        v_lo, v_hi = _sqrt_bounds(v)
        s_lo, s_hi = _sqrt_bounds(stored)
        lo = (v_lo + eps) / (s_hi + eps)
        hi = (v_hi + eps) / (s_lo + eps)
    return AdamWCliffResult(
        fmt=fmt if fmt == "log8" else fmt.upper(),
        v_hat=stored,
        zero_threshold=threshold,
        underflow=0 < v and stored == 0,
        below_log_range=fmt == "log8" and 0 < v < peak_v / 2**254,
        gain_lower=lo,
        gain_upper=hi,
    )


def recommend_second_moment_format(v_min: Number, v_max: Number, eps: Number) -> str:
    """Select the tightest conservative upper gain guarantee for a positive range.

    INT8 can beat log8 on narrow, isotropic spectra. With R = max/min,
    the relative half spacings are R/510 and max(1/16, R/2**18) for
    INT8 and FP8. Compare their better bound d with log8 by testing
    (1-d)**2 >= 1/2 for d < 1. This excludes both inclusive zero cells.
    Positive eps only pulls gains toward one. This rule makes no loss
    prediction, particularly when log8 clips below its minimum level.
    """
    v_min, v_max, eps = map(_q, (v_min, v_max, eps))
    if not 0 < v_min <= v_max or eps <= 0:
        raise ValueError("require 0 < v_min <= v_max and eps > 0")
    ratio = v_max / v_min
    linear = ratio / 510
    floating = max(Fraction(1, 16), ratio / 2**18)
    if linear <= floating:
        return "INT8"
    if floating < 1 and 2 * (1 - floating) ** 2 >= 1:
        return "FP8"
    return "log8"


def _edge_trials(fmt: str) -> tuple[int, int]:
    """First crossings in 20 steps with one initial cap and repeated checks."""
    # Half-angle tangents in units of 1/1024 for 24 pairs of rotations.
    # fmt: off
    frames = (
        (37, 524), (-335, 286), (-324, -811), (-479, 442), (383, -258), (-535, 781),
        (877, -848), (17, 393), (524, -979), (807, -866), (-438, 788), (926, -629),
        (546, -898), (-990, -126), (-873, -960), (-454, 511), (-93, 6), (-598, -417),
        (259, -990), (506, 876), (754, 895), (270, -393), (-211, -686), (434, 664),
    )
    # fmt: on

    def rotation(n: int) -> _QMatrix:
        t = Fraction(n, 1024)
        c, s = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
        return ((c, -s), (s, c))

    cert = newton_schulz_escape_cert("muon_quintic")
    edge = cert.escape_interval[0]
    counts = [0, 0]
    for left, right in frames:
        for condition in (1, 10, 100, 1000):
            diagonal = ((edge, Fraction(0)), (Fraction(0), edge / condition))
            initial = _product(_product(rotation(left), diagonal), rotation(right))
            for repeated in (False, True):
                start = initial if repeated else _cap(initial, cert.cap)
                x = tuple(tuple(float(t) for t in row) for row in start)
                for _ in range(20):
                    x = guarded_newton_schulz_step(x, cert.variant, repeated, gram_format=fmt)
                    lo, hi = _norm_bounds(tuple(tuple(Fraction(t) for t in row) for row in x))
                    if cert.exceeds_escape(lo**2) != cert.exceeds_escape(hi**2):
                        raise ArithmeticError("ambiguous crossing in edge trial")
                    if cert.exceeds_escape(lo**2):
                        counts[int(repeated)] += 1
                        break
    return counts[0], counts[1]


def _self_test() -> int:
    checks = 0

    def check(actual: object, expected: object) -> None:
        nonlocal checks
        if actual != expected:
            raise AssertionError(f"got {actual!r}, expected {expected!r}")
        checks += 1

    for h in (Fraction(1, 4), Fraction(1), Fraction(3, 2)):
        bounds = rtn_vs_sr_bounds(h, 1)
        check(bounds.rtn_bias_ceiling, 1 / (2 * h))
        check(bounds.sr_mse_ceiling, 1 / (4 * h * (2 - h)))
        check(bounds.crossover_ratio, bounds.sr_mse_ceiling / bounds.rtn_bias_ceiling**2)
    check(rtn_vs_sr_bounds(1, 1).crossover_ratio, 1)
    for h, start, near, stochastic in (
        (Fraction(1, 4), 1, Fraction(9, 16), Fraction(3, 16)),
        (Fraction(1, 4), 0, Fraction(1, 16), Fraction(3, 16)),
        (Fraction(2, 3) - Fraction(1, 10**30), 1, Fraction(9, 16), Fraction(3, 16)),
        (Fraction(2, 3), 1, Fraction(1, 16), Fraction(3, 16)),
        (Fraction(3, 2), 1, Fraction(1, 16), Fraction(29, 112)),
    ):
        witness = rtn_vs_sr_witness(h, start)
        check(witness.rtn_mse, near)
        check(witness.sr_mse, stochastic)
        check(sum(w * p for w, p in witness.sr_masses), Fraction(1, 4))

    cubic = newton_schulz_escape_cert("cubic")
    check(cubic.zero_sq, 3)
    check(cubic.escape_sq, 5)
    check(guarded_newton_schulz_step([[2]], "cubic", False), ((-1,),))
    muon = newton_schulz_escape_cert("muon_quintic")
    check(muon.f_at_one, Fraction(701, 1000))
    check(muon.escape_sq, QuadraticSurd(9550, 11746472, 8126))
    lo, hi = muon.escape_interval
    check(muon.exceeds_escape(lo**2), False)
    check(muon.exceeds_escape(hi**2), True)
    check(newton_schulz_escape_cert("hermite_quintic").escape_sq, Fraction(7, 3))
    check(newton_schulz_escape_cert("rational_variant").escape_interval, (Fraction(3, 2),) * 2)
    for variant, cert in _CERTS.items():
        check(guarded_newton_schulz_step([[1]], variant), ((cert.f_at_one,),))
    for fmt, once in (("FP8", 17), ("FP4", 66)):
        single, repeated = _edge_trials(fmt)
        check(single, once)
        check(repeated, 0)

    eps = Fraction(1, 10**8)
    for power, fmt, gain in (
        (12, "INT4", 1562501),
        (12, "INT8", 1562501),
        (12, "FP8", 1),
        (12, "log8", 1),
        (24, "FP8", Fraction(390641, 16)),
        (24, "log8", 1),
    ):
        v = Fraction(1, 2**power)
        audit = adamw_denominator_cliff_audit(v, 1, eps, fmt)
        check(audit.v_hat, v if gain == 1 else 0)
        check(audit.gain, gain)
    for power, fmt in ((1, "INT8"), (12, "FP8"), (24, "log8")):
        check(recommend_second_moment_format(Fraction(1, 2**power), 1, eps), fmt)
    return checks


if __name__ == "__main__":
    print(f"PASS {_self_test()} checks")
