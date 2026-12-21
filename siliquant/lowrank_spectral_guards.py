"""Exact spectral checks for low-rank factor products and centred residuals."""

from dataclasses import dataclass
from fractions import Fraction
from math import exp, fsum, isfinite, log
from typing import Iterable, Sequence

Rational = int | Fraction
Scalar = Rational | float
Rows = Sequence[Sequence[Rational]]
Matrix = tuple[tuple[Fraction, ...], ...]


def _q(value: Scalar, *, allow_float: bool = False) -> Fraction:
    if type(value) in (int, Fraction):
        return Fraction(value)
    if allow_float and type(value) is float and isfinite(value):
        return Fraction.from_float(value)
    raise ValueError("Expected a finite real scalar" if allow_float else "Expected an integer or Fraction")


def _nonnegative(values: Iterable[Scalar], *, allow_float: bool = False) -> tuple[Fraction, ...]:
    exact = tuple(_q(value, allow_float=allow_float) for value in values)
    if any(value < 0 for value in exact):
        raise ValueError("Spectral values must be nonnegative")
    return exact


def _top_share(shares: tuple[Fraction, ...], k: int) -> Fraction:
    if type(k) is not int or k < 0:
        raise ValueError("Expected a nonnegative integer component count")
    return sum(shares[:k], Fraction(0))


@dataclass(frozen=True)
class SpectralEnergy:
    """Normalised energy shares in descending order and their entropy rank."""

    shares: tuple[Fraction, ...]
    effective_rank: float
    is_zero: bool

    def top_k_share(self, k: int) -> Fraction:
        return _top_share(self.shares, k)


def spectral_energy(
    singular_values: Iterable[Scalar], *, min_relative_energy: Scalar = 0
) -> SpectralEnergy:
    """Normalise by the peak before squaring and applying a relative cutoff.

    Keep each squared ratio strictly above min_relative_energy in [0, 1).
    Shares are exact even for finite binary floats at extreme scales. Only
    the entropy of unequal shares is evaluated in floating point.
    """
    values = _nonnegative(singular_values, allow_float=True)
    cutoff = _q(min_relative_energy, allow_float=True)
    if not 0 <= cutoff < 1:
        raise ValueError("Relative energy cutoff must lie in [0, 1)")
    peak = max(values, default=Fraction(0))
    if peak == 0:
        return SpectralEnergy((), 0.0, True)
    energies = sorted(((value / peak) ** 2 for value in values), reverse=True)
    retained = tuple(energy for energy in energies if energy > cutoff)
    total = sum(retained)
    shares = tuple(energy / total for energy in retained)
    if shares[0] == shares[-1]:
        rank = float(len(shares))
    else:
        rank = exp(-fsum(p * log(p) for share in shares if (p := float(share)) > 0))
        rank = min(rank, float(len(shares)))
    return SpectralEnergy(shares, rank, False)


def _matrix(rows: Rows) -> Matrix:
    matrix = tuple(tuple(_q(value) for value in row) for row in rows)
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("Expected a nonempty rectangular matrix")
    return matrix


def _transpose(matrix: Matrix) -> Matrix:
    return tuple(zip(*matrix))


def _multiply(left: Matrix, right: Matrix) -> Matrix:
    if len(left[0]) != len(right):
        raise ValueError("Incompatible matrix product dimensions")
    columns = _transpose(right)
    return tuple(
        tuple(sum(a * b for a, b in zip(row, column)) for column in columns)
        for row in left
    )


def _add(left: Matrix, right: Matrix) -> Matrix:
    if (len(left), len(left[0])) != (len(right), len(right[0])):
        raise ValueError("Incompatible matrix sum dimensions")
    return tuple(tuple(a + b for a, b in zip(x, y)) for x, y in zip(left, right))


def _column_gram(matrix: Matrix) -> Matrix:
    return _multiply(_transpose(matrix), matrix)


def _check_frame(frame: Matrix, name: str) -> None:
    gram = _column_gram(frame)
    if any(value != (i == j) for i, row in enumerate(gram) for j, value in enumerate(row)):
        raise ValueError(f"{name} must have orthonormal columns")


def _check_upper_trapezoid(matrix: Matrix) -> None:
    if any(value for i, row in enumerate(matrix) for value in row[:i]):
        raise ValueError("QR factors must be upper trapezoidal")


def _power_sums(matrix: Matrix, count: int) -> tuple[Fraction, ...]:
    moments = []
    power = matrix
    for order in range(count):
        moments.append(sum(row[i] for i, row in enumerate(power)))
        if order + 1 < count:
            power = _multiply(power, matrix)
    return tuple(moments)


def _newton_polynomial(moments: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    # Coefficients of det(xI - G), in descending powers.
    coefficients = [Fraction(1)]
    for degree in range(1, len(moments) + 1):
        coefficient = -sum(c * p for c, p in zip(coefficients, reversed(moments[:degree])))
        coefficients.append(coefficient / degree)
    return tuple(coefficients)


@dataclass(frozen=True)
class LowRankSpectrum:
    """Exact squared-spectrum certificate, with zeros padded to the core order."""

    gram_power_sums: tuple[Fraction, ...]
    gram_polynomial: tuple[Fraction, ...]

    @property
    def energy(self) -> Fraction:
        return self.gram_power_sums[0]

    def verify_top_k_share(
        self,
        squared_singular_values: Iterable[Rational],
        k: int,
        claimed_share: Rational,
    ) -> Fraction:
        """Check a rational spectrum with multiplicities and its energy share.

        The Gram certificate works for irrational eigenvalues as well. This
        method checks candidates whose squared singular values are rational.
        Extra ambient zero eigenvalues may be omitted or included.
        """
        positive = sorted(
            (value for value in _nonnegative(squared_singular_values) if value),
            reverse=True,
        )
        order = len(self.gram_power_sums)
        if len(positive) > order:
            raise ValueError("Candidate spectrum exceeds the core order")
        moments = tuple(
            sum((value**degree for value in positive), Fraction(0))
            for degree in range(1, order + 1)
        )
        if _newton_polynomial(moments) != self.gram_polynomial:
            raise ValueError("Candidate spectrum differs from the verified Gram spectrum")
        shares = tuple(value / self.energy for value in positive)
        share = _top_share(shares, k)
        if share != _q(claimed_share):
            raise ValueError("Claimed top-k share differs from the exact energy share")
        return share


def verify_two_qr(
    b: Rows, a: Rows, q: Rows, r: Rows, v: Rows, s: Rows
) -> LowRankSpectrum:
    """Verify B=QR, A.T=VS and the Gram spectrum of BA and R S.T.

    The supplied frames must have rational orthonormal columns. Cyclic trace
    computes product moments through (B.T B)(A A.T) without allocating BA.
    The frame checks bound the rank by the smaller frame width, so Newton
    identities determine the squared spectrum up to extra ambient zeros.
    """
    b, a, q, r, v, s = map(_matrix, (b, a, q, r, v, s))
    _check_frame(q, "Q")
    _check_frame(v, "V")
    _check_upper_trapezoid(r)
    _check_upper_trapezoid(s)
    if _multiply(q, r) != b or _multiply(v, s) != _transpose(a):
        raise ValueError("QR witnesses do not reconstruct the input factors")
    core = _multiply(r, _transpose(s))
    order = min(len(core), len(core[0]))
    gram = _column_gram(core if len(core[0]) <= len(core) else _transpose(core))
    core_moments = _power_sums(gram, order)
    trace_product = _multiply(_column_gram(b), _column_gram(_transpose(a)))
    if _power_sums(trace_product, order) != core_moments:
        raise ValueError("Factor product and core Gram power sums differ")
    return LowRankSpectrum(core_moments, _newton_polynomial(core_moments))


def centered_residual_factors(
    b0: Rows, a0: Rows, delta_b: Rows, delta_a: Rows, *, scale: Rational = 1
) -> tuple[Matrix, Matrix]:
    """Construct width-2r factors for scale*((B0+dB)(A0+dA) - B0 A0)."""
    base_b, base_a, db, da = map(_matrix, (b0, a0, delta_b, delta_a))
    updated_a = _add(base_a, da)
    if (len(base_b), len(base_b[0])) != (len(db), len(db[0])) or len(base_b[0]) != len(base_a):
        raise ValueError("Incompatible centred factor dimensions")
    multiplier = _q(scale)
    left = tuple(tuple(multiplier * value for value in d + b) for d, b in zip(db, base_b))
    return left, updated_a + da


def require_precision(
    observed: Scalar, reference: Scalar, *, max_absolute_error: Scalar
) -> Fraction:
    """Return the unrounded absolute error or raise when it exceeds tolerance.

    Finite float inputs retain their precise binary values through comparison.
    Pass measurements before display rounding and use a Fraction for an exact
    decimal threshold.
    """
    measured, expected, limit = (
        _q(value, allow_float=True) for value in (observed, reference, max_absolute_error)
    )
    if limit < 0:
        raise ValueError("Absolute error tolerance must be nonnegative")
    error = abs(measured - expected)
    if error > limit:
        raise ValueError(f"Absolute error {error} exceeds tolerance {limit}")
    return error


def _self_test() -> None:
    tiny = Fraction(1, 10**16)
    spectrum = spectral_energy((tiny, tiny))
    if spectrum.effective_rank != 2 or spectrum.top_k_share(1) != Fraction(1, 2):
        raise ValueError("Scale invariance check failed")
    identity = ((1, 0), (0, 1))
    deficient = ((3, 0), (0, 0))
    certificate = verify_two_qr(deficient, identity, identity, deficient, identity, identity)
    if certificate.gram_power_sums != (9, 81):
        raise ValueError("Rank-deficient Gram power sums differ")
    certificate.verify_top_k_share((9, 0), 1, 1)


if __name__ == "__main__":
    _self_test()
    print("low-rank spectral guards: PASS")
